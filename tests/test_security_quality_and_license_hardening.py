"""Tests for Issues #1-#6 hardening and UniProject Renovate / CodeRabbit configuration."""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
from typer.testing import CliRunner

from crowdlora.cli import app
from crowdlora.config import load_config
from crowdlora.consent import render_consent_disclosure
from crowdlora.evaluate import resolve_eval_path
from crowdlora.merge import (
    check_domain_regression,
    compute_adapter_weights,
    merge_submissions,
)
from crowdlora.rounds import (
    build_replay_dataset,
    generate_attribution_markdown,
    publish_round_release,
)
from crowdlora.schema import DatasetRecord, DataSourceSummary, SubmissionMetadata
from crowdlora.train import run_training
from crowdlora.verify import VerifiedSubmission, verify_submission_dir

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_config_licenses_match_hf_cards_and_licensing_doc_exists() -> None:
    cfg = load_config(REPO_ROOT / "config.yaml")
    by_name = {s.name: s for s in cfg.sources}
    assert by_name["cpp_codeforces_cots"].license == "CC-BY-4.0"
    assert by_name["python_codeforces_cots"].license == "CC-BY-4.0"
    assert by_name["python_opencodeinstruct"].license == "CC-BY-4.0"
    assert by_name["ja_wikipedia"].license == "CC-BY-SA-3.0"
    assert by_name["ja_instructions"].license == "CC-BY-4.0"
    assert "CC-BY-SA-3.0" in cfg.cleaning.allowed_licenses
    assert cfg.evaluation.max_sample_count_cap == 200
    assert cfg.evaluation.private_eval_env_var == "CROWDLORA_PRIVATE_EVAL_FILE"
    assert (REPO_ROOT / "docs" / "licensing.md").is_file()


def test_private_eval_env_var_resolution_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(REPO_ROOT / "config.yaml")
    priv_eval = tmp_path / "private_holdout.jsonl"
    priv_eval.write_text("{}\n", encoding="utf-8")

    # 1. Env var overrides default public eval_set.jsonl
    monkeypatch.setenv("CROWDLORA_PRIVATE_EVAL_FILE", str(priv_eval))
    assert resolve_eval_path(cfg) == priv_eval

    # 2. Explicit --eval-file overrides env var
    explicit = tmp_path / "explicit.jsonl"
    explicit.write_text("{}\n", encoding="utf-8")
    assert resolve_eval_path(cfg, eval_path=explicit) == explicit

    # 3. Misconfigured non-existent private eval path fails closed (never silently falls back)
    monkeypatch.setenv("CROWDLORA_PRIVATE_EVAL_FILE", str(tmp_path / "missing_private.jsonl"))
    with pytest.raises(FileNotFoundError, match="CROWDLORA_PRIVATE_EVAL_FILE"):
        resolve_eval_path(cfg)


def test_sample_count_inflation_cap_prevents_weight_dominance(tmp_path: Path) -> None:
    def _mk(name: str, samples: int, score: float) -> VerifiedSubmission:
        meta = SubmissionMetadata(
            config_hash="sha256:test",
            base_model="test-model",
            sample_count=samples,
            eval_score=score,
            eval_details={"base_eval_score": 20.0},
            library_versions={"python": "3.12"},
            sources=[DataSourceSummary(source_name="s", license="CC-BY-4.0", count=samples)],
            licenses=["CC-BY-4.0"],
        )
        p = tmp_path / name
        p.mkdir(exist_ok=True)
        return VerifiedSubmission(path=p, metadata=meta, tensor_count=2)

    honest_200 = _mk("honest_200", samples=200, score=25.0)
    inflated_10m = _mk("inflated_10m", samples=10_000_000, score=25.0)
    smaller_50 = _mk("smaller_50", samples=50, score=25.0)

    _, weights, gated = compute_adapter_weights(
        [honest_200, inflated_10m, smaller_50],
        quality_gate=True,
        max_sample_count_cap=200,
    )
    assert gated == []
    # Inflating sample_count to 10,000,000 yields ZERO extra weight above cap=200!
    assert pytest.approx(weights[0], rel=1e-9) == weights[1]
    assert weights[0] > weights[2]


def test_bootstrap_domain_regression_guard_distinguishes_noise_from_real_regression() -> None:
    ref_domains = {"cpp": 25.0, "python": 25.0, "ja": 25.0}
    # Point estimate drops >1% in 'cpp' (25.0 -> 24.4, -2.4%),
    # Case 1: 5 of 6 samples IMPROVED slightly, 1 noisy outlier caused the mean drop -> CI straddles 0 -> OK
    noisy_cand_losses = {"cpp": [1.38, 1.38, 1.39, 1.38, 1.39, 1.70]}
    ref_losses = {"cpp": [1.40, 1.40, 1.40, 1.40, 1.40, 1.40]}
    ok_noisy, regs_noisy = check_domain_regression(
        {"cpp": 24.4, "python": 25.5, "ja": 25.5},
        ref_domains,
        max_regression_pct=1.0,
        candidate_sample_losses=noisy_cand_losses,
        reference_sample_losses=ref_losses,
    )
    assert ok_noisy is True
    assert regs_noisy == []

    # Case 2: All 6 samples consistently got worse -> 95% lower bound > 0 -> REJECTED
    bad_cand_losses = {"cpp": [1.44, 1.45, 1.43, 1.44, 1.46, 1.44]}
    ok_real, regs_real = check_domain_regression(
        {"cpp": 24.4, "python": 25.5, "ja": 25.5},
        ref_domains,
        max_regression_pct=1.0,
        candidate_sample_losses=bad_cand_losses,
        reference_sample_losses=ref_losses,
    )
    assert ok_real is False
    assert len(regs_real) == 1 and regs_real[0].startswith("cpp(")


def test_merge_defaults_to_live_reeval_and_catches_spoofed_score(tmp_path: Path) -> None:
    """Calling merge_submissions(..., quality_gate=True) WITHOUT re_evaluate=True must still run live eval."""
    torch.manual_seed(99)
    model_dir = tmp_path / "tiny_qwen_default_reeval"
    model_dir.mkdir()
    vocab_tokens = [
        "<pad>", "<eos>", "<unk>", "<|im_start|>", "<|im_end|>",
        "user", "assistant", "cpp", "python", "日本語", "ok", "good", "bad",
    ]
    vocab = {t: i for i, t in enumerate(vocab_tokens)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        chat_template=(
            "{% for message in messages %}"
            "<|im_start|> {{ message['role'] }} {{ message['content'] }} <|im_end|> "
            "{% endfor %}"
        ),
    ).save_pretrained(str(model_dir))
    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            pad_token_id=0,
            eos_token_id=1,
        )
    ).save_pretrained(str(model_dir), safe_serialization=True)

    eval_file = tmp_path / "eval.jsonl"
    eval_item = {
        "id": "e-1",
        "lang": "cpp",
        "messages": [
            {"role": "user", "content": "cpp"},
            {"role": "assistant", "content": ("cpp ok good " * 12).strip()},
        ],
        "source_url": "https://example.com/eval",
        "source_name": "eval",
        "license": "CC0-1.0",
    }
    eval_file.write_text(json.dumps(eval_item) + "\n", encoding="utf-8")

    base_cfg = load_config(REPO_ROOT / "config.yaml")
    cfg = base_cfg.model_copy(
        update={
            "base_model": str(model_dir),
            "lora": base_cfg.lora.model_copy(update={"r": 4, "lora_alpha": 8, "lora_dropout": 0.0}),
            "training": base_cfg.training.model_copy(
                update={
                    "quantization_4bit": False,
                    "max_seq_length": 128,
                    "per_device_train_batch_size": 1,
                    "gradient_accumulation_steps": 1,
                    "learning_rate": 5e-3,
                    "max_steps": 8,
                    "save_steps": 20,
                    "logging_steps": 4,
                }
            ),
            "evaluation": base_cfg.evaluation.model_copy(
                update={"eval_file": str(eval_file), "batch_size": 1, "max_seq_length": 128}
            ),
        }
    )

    good_dir = tmp_path / "subs" / "good"
    run_training(cfg, eval_file, good_dir, checkpoint_dir=tmp_path / "ck_good", allow_cpu=True)

    # Create a zero-gain spoofed adapter (lora_B == 0 -> exact base score) that LIES with eval_score = 99.9
    spoof_dir = tmp_path / "subs" / "spoof"
    spoof_dir.mkdir(parents=True)
    good_tensors = load_file(str(good_dir / "adapter_model.safetensors"))
    save_file(
        {k: (torch.zeros_like(v) if "lora_B" in k else v.clone()) for k, v in good_tensors.items()},
        str(spoof_dir / "adapter_model.safetensors"),
    )
    (spoof_dir / "adapter_config.json").write_text(
        (good_dir / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    spoof_meta = json.loads((good_dir / "metadata.json").read_text(encoding="utf-8"))
    spoof_meta["eval_score"] = 99.9
    (spoof_dir / "metadata.json").write_text(json.dumps(spoof_meta, indent=2), encoding="utf-8")

    # Note: re_evaluate is NOT passed (defaults to False), yet live eval MUST run!
    report = merge_submissions(
        config=cfg,
        candidate_dirs=[good_dir, spoof_dir],
        output_dir=tmp_path / "merged_live",
        allow_cpu=True,
    )
    assert report.eval_file_used == str(eval_file)
    assert [p.name for p, _, _ in report.accepted] == ["good"]
    assert [p.name for p, _ in report.rejected] == ["spoof"]

    # Explicit opt-out via trust_reported_scores=True skips live eval
    report_trusted = merge_submissions(
        config=cfg,
        candidate_dirs=[good_dir, spoof_dir],
        output_dir=tmp_path / "merged_trusted",
        trust_reported_scores=True,
        allow_cpu=False,
    )
    assert report_trusted.eval_file_used is None
    assert len(report_trusted.accepted) == 2


def test_attribution_generation_and_release_zip_bundling(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "config.yaml")
    adapter_dir = tmp_path / "merged_adapter"
    adapter_dir.mkdir()
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros((cfg.lora.r, 16)),
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones((16, cfg.lora.r)),
        },
        str(adapter_dir / "adapter_model.safetensors"),
    )
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "base_model_name_or_path": cfg.base_model,
                "r": cfg.lora.r,
                "lora_alpha": cfg.lora.r,
                "target_modules": list(cfg.lora.target_modules),
            }
        ),
        encoding="utf-8",
    )
    meta = SubmissionMetadata(
        config_hash=cfg.compute_hash(),
        base_model=cfg.base_model,
        sample_count=120,
        eval_score=24.5,
        library_versions={"crowdlora": "0.1.0"},
        sources=[
            DataSourceSummary(
                source_name="cpp_codeforces_cots",
                license="CC-BY-4.0",
                count=80,
                example_urls=["https://huggingface.co/datasets/open-r1/codeforces-cots"],
            ),
            DataSourceSummary(
                source_name="ja_wikipedia",
                license="CC-BY-SA-3.0",
                count=40,
                example_urls=["https://ja.wikipedia.org/wiki/Python"],
            ),
        ],
        licenses=["CC-BY-4.0", "CC-BY-SA-3.0"],
    )
    (adapter_dir / "metadata.json").write_text(
        json.dumps(meta.model_dump(mode="json"), indent=2), encoding="utf-8"
    )

    md = generate_attribution_markdown(meta, round_id=1, release_tag="round-001")
    assert "ShareAlike (CC-BY-SA)" in md
    assert "cpp_codeforces_cots" in md
    assert "ja_wikipedia" in md
    assert cfg.base_model in md

    res = publish_round_release(
        config=cfg,
        merged_adapter_dir=adapter_dir,
        rounds_dir=tmp_path / "rounds",
        bundle_dir=tmp_path / "releases",
        publish=False,
    )
    assert res.attribution_path is not None and res.attribution_path.is_file()
    with zipfile.ZipFile(res.bundle_zip) as zf:
        assert "ATTRIBUTION.md" in zf.namelist()
        extract_dir = tmp_path / "unpacked"
        zf.extractall(extract_dir)
    # Extracted release ZIP containing ATTRIBUTION.md must pass strict verification
    verify_submission_dir(extract_dir, cfg, allow_merged_alpha=True)


def test_build_replay_dataset_deduplicates_across_participants_and_rejects_bad(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "config.yaml")
    subs_root = tmp_path / "pr_subs" / "datasets"

    def _write_ds_sub(name: str, recs: list[DatasetRecord], cfg_hash: str | None = None) -> None:
        d = subs_root / name
        d.mkdir(parents=True)
        (d / "dataset.jsonl").write_text(
            "\n".join(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) for r in recs) + "\n",
            encoding="utf-8",
        )
        meta = SubmissionMetadata(
            config_hash=cfg_hash or cfg.compute_hash(),
            base_model=cfg.base_model,
            sample_count=len(recs),
            library_versions={"crowdlora": "0.1.0"},
            sources=[DataSourceSummary(source_name="cpp_codeforces_cots", license="CC-BY-4.0", count=len(recs))],
            licenses=["CC-BY-4.0"],
        )
        (d / "data_metadata.json").write_text(
            json.dumps(meta.model_dump(mode="json"), indent=2), encoding="utf-8"
        )

    rec_shared = DatasetRecord(
        id="r-shared",
        lang="cpp",
        messages=[
            {"role": "user", "content": "Explain RAII in C++"},
            {"role": "assistant", "content": "RAII binds resource lifetime to object scope in C++ cleanly. " * 3},
        ],
        source_url="https://huggingface.co/datasets/open-r1/codeforces-cots",
        source_name="cpp_codeforces_cots",
        license="CC-BY-4.0",
    )
    rec_unique = DatasetRecord(
        id="r-py",
        lang="python",
        messages=[
            {"role": "user", "content": "Explain Python generators"},
            {"role": "assistant", "content": "Generators use yield to produce items lazily in Python. " * 3},
        ],
        source_url="https://huggingface.co/datasets/nvidia/OpenCodeInstruct",
        source_name="python_opencodeinstruct",
        license="CC-BY-4.0",
    )
    rec_pii = DatasetRecord(
        id="r-pii",
        lang="ja",
        messages=[
            {"role": "user", "content": "連絡先"},
            {"role": "assistant", "content": "秘密のメール secret@example.com です。" * 5},
        ],
        source_url="https://huggingface.co/datasets/llm-jp/llm-jp-instructions",
        source_name="ja_instructions",
        license="CC-BY-4.0",
    )

    _write_ds_sub("ds_alice", [rec_shared])
    _write_ds_sub("ds_bob", [rec_shared, rec_unique])
    _write_ds_sub("ds_evil_pii", [rec_pii])

    out_jsonl = tmp_path / "replay.jsonl"
    report = build_replay_dataset(cfg, tmp_path / "pr_subs", out_jsonl)
    assert len(report.accepted_dirs) == 2
    assert len(report.rejected) == 1
    assert report.total_records == 3
    assert report.duplicates_removed == 1
    assert report.unique_records == 2
    assert report.counts_by_lang == {"cpp": 1, "python": 1}
    assert len(out_jsonl.read_text(encoding="utf-8").splitlines()) == 2


def test_consent_discloses_download_size_and_cli_accept_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rich.console import Console

    cfg = load_config(REPO_ROOT / "config.yaml")
    c_train = Console(record=True, width=120)
    render_consent_disclosure(cfg, mode="train", console=c_train)
    train_text = c_train.export_text()
    assert "3〜4 GB" in train_text
    assert "3.5 GB" in train_text

    c_cpu = Console(record=True, width=120)
    render_consent_disclosure(cfg, mode="collect_only", console=c_cpu)
    cpu_text = c_cpu.export_text()
    assert "ダウンロードしません" in cpu_text

    consent_file = tmp_path / "cli_consent.json"
    monkeypatch.setenv("CROWDLORA_CONSENT_FILE", str(consent_file))
    runner = CliRunner()

    # Non-interactive decline must exit with code 2 and NOT save consent
    res_decline = runner.invoke(
        app,
        ["consent", "--config", str(REPO_ROOT / "config.yaml"), "--accept", "--mode", "train"],
    )
    assert res_decline.exit_code == 2
    assert not consent_file.exists()

    # Explicit --yes saves consent cleanly
    res_yes = runner.invoke(
        app,
        ["consent", "--config", str(REPO_ROOT / "config.yaml"), "--accept", "--mode", "collect_only", "--yes"],
    )
    assert res_yes.exit_code == 0
    assert consent_file.is_file()


def test_launchers_pin_tag_verify_gh_checksums_and_consent_before_cuda() -> None:
    run_sh = (REPO_ROOT / "scripts" / "run.sh").read_text(encoding="utf-8")
    run_ps1 = (REPO_ROOT / "scripts" / "run.ps1").read_text(encoding="utf-8")
    colab_src = "".join(
        json.loads((REPO_ROOT / "notebooks" / "crowdlora_colab.ipynb").read_text(encoding="utf-8"))["cells"][1]["source"]
    )

    # POSIX sh syntax check
    sh_check = subprocess.run(
        ["sh", "-n", str(REPO_ROOT / "scripts" / "run.sh")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert sh_check.returncode == 0, sh_check.stderr

    # Issue #1: Pinned tag ref & gh SHA-256 verification
    assert "v0.1.2" in run_sh
    assert "checksums.txt" in run_sh and "sha256sum" in run_sh
    assert "v0.1.2" in run_ps1
    assert "checksums.txt" in run_ps1 and "Get-FileHash" in run_ps1 and "SHA256" in run_ps1
    assert 'REPO_REF = "v0.1.2"' in colab_src

    # Issue #6: Consent MUST appear strictly before `--extra cuda` in all 3 launchers!
    assert run_sh.index("crowdlora consent --accept") < run_sh.index("--extra cuda")
    assert run_sh.index("crowdlora consent --accept") < run_sh.index("cli/cli/releases")
    assert run_ps1.index("crowdlora @ConsentArgs") < run_ps1.index("--extra cuda")
    assert run_ps1.index("crowdlora @ConsentArgs") < run_ps1.index("cli/cli/releases")
    assert colab_src.index("input(") < colab_src.index("--extra")


def test_governance_ci_scope_renovate_and_coderabbit_configs_valid() -> None:
    codeowners = (REPO_ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    assert "/scripts/" in codeowners and "/src/" in codeowners and "/.github/" in codeowners

    workflow = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "verify-pr.yml").read_text(encoding="utf-8"))
    assert workflow["permissions"] == {"contents": "read"}
    step_names = [s["name"] for s in workflow["jobs"]["verify"]["steps"]]
    assert any("Restrict submission PR scope" in n for n in step_names)

    renovate = json.loads((REPO_ROOT / "renovate.json").read_text(encoding="utf-8"))
    assert renovate["lockFileMaintenance"]["enabled"] is True
    assert "submissions/**" in renovate["ignorePaths"]

    coderabbit = yaml.safe_load((REPO_ROOT / ".coderabbit.yaml").read_text(encoding="utf-8"))
    assert coderabbit["language"] == "ja-JP"
    assert "!submissions/**" in coderabbit["reviews"]["path_filters"]
