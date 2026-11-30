"""Tests for zero-bloat Release pointer verification, SSRF/SHA-256 defense, PR fetching, and Round 1 -> Round 2 delta merging."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import httpx
import pytest
import torch
import yaml
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from crowdlora.config import AppConfig, load_config
from crowdlora.merge import check_domain_regression, merge_submissions
from crowdlora.remote import (
    compute_file_sha256,
    download_verified_release_asset,
    validate_github_release_url,
)
from crowdlora.rounds import fetch_open_submission_prs, publish_round_release
from crowdlora.schema import ReleaseAssetManifest
from crowdlora.train import run_training
from crowdlora.verify import SubmissionVerificationError, verify_submission_dir

REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_cfg() -> AppConfig:
    return load_config(REPO_ROOT / "config.yaml")


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://github.com/alice/crowdlora/releases/download/v1/adapter_model.safetensors",
        "https://evil.example.com/alice/crowdlora/releases/download/v1/adapter_model.safetensors",
        "https://github.com/alice/crowdlora/raw/main/adapter_model.safetensors",
        "https://github.com/alice/crowdlora/releases/download/v1/adapter_model.safetensors?token=123",
        "https://github.com/alice/crowdlora/releases/download/../evil/adapter_model.safetensors",
    ],
)
def test_rejects_non_github_release_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_github_release_url(bad_url)


def test_blocks_unsafe_redirect_and_sha256_tampering(tmp_path: Path) -> None:
    url = "https://github.com/alice/crowdlora/releases/download/sub-1/adapter_model.safetensors"

    # Owner mismatch must be blocked before any network call
    with pytest.raises(ValueError, match="does not match expected owner"):
        validate_github_release_url(url, expected_owner="bob")

    # Redirect to non-GitHub host must be blocked (SSRF protection)
    def _evil_redirect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://169.254.169.254/latest/meta-data"})

    with pytest.raises(ValueError, match="Disallowed redirect target"):
        download_verified_release_asset(
            url=url,
            expected_sha256="sha256:" + "0" * 64,
            dest_path=tmp_path / "out.safetensors",
            max_bytes=1024 * 1024,
            transport=httpx.MockTransport(_evil_redirect),
        )

    # Valid redirect to GitHub CDN with mismatched SHA-256 must fail & clean temp file
    def _tampered_cdn(request: httpx.Request) -> httpx.Response:
        if request.url.host == "github.com":
            return httpx.Response(
                302,
                headers={"Location": "https://objects.githubusercontent.com/bucket/blob123"},
            )
        return httpx.Response(200, content=b"tampered payload bytes")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_verified_release_asset(
            url=url,
            expected_sha256="sha256:" + "a" * 64,
            dest_path=tmp_path / "tampered.safetensors",
            max_bytes=1024 * 1024,
            transport=httpx.MockTransport(_tampered_cdn),
        )
    assert not (tmp_path / "tampered.safetensors").exists()


def test_pointer_submission_materializes_and_rejects_disguised_pickle_release(tmp_path: Path) -> None:
    cfg = _default_cfg()
    st_file = tmp_path / "source.safetensors"
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros((cfg.lora.r, 16), dtype=torch.bfloat16),
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones((16, cfg.lora.r), dtype=torch.bfloat16),
        },
        str(st_file),
    )
    st_bytes = st_file.read_bytes()
    st_sha = compute_file_sha256(st_file)

    ptr_dir = tmp_path / "ptr_sub"
    ptr_dir.mkdir()
    manifest = ReleaseAssetManifest(
        kind="adapter",
        submission_id="adp_test_001",
        asset_filename="adapter_model.safetensors",
        asset_url="https://github.com/alice/crowdlora/releases/download/sub-adp_test_001/adapter_model.safetensors",
        asset_sha256=st_sha,
        asset_size_bytes=len(st_bytes),
        release_tag="sub-adp_test_001",
        config_hash=cfg.compute_hash(),
    )
    (ptr_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2), encoding="utf-8"
    )
    (ptr_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "base_model_name_or_path": cfg.base_model,
                "r": cfg.lora.r,
                "lora_alpha": cfg.lora.lora_alpha,
                "target_modules": list(cfg.lora.target_modules),
            }
        ),
        encoding="utf-8",
    )
    (ptr_dir / "metadata.json").write_text(
        json.dumps(
            {
                "config_hash": cfg.compute_hash(),
                "base_model": cfg.base_model,
                "sample_count": 30,
                "eval_score": 21.5,
                "library_versions": {"crowdlora": "0.1.0"},
                "sources": [{"source_name": "cpp_codeforces_cots", "license": "ODC-BY-4.0", "count": 30}],
                "licenses": ["ODC-BY-4.0"],
            }
        ),
        encoding="utf-8",
    )

    def _serve_good(request: httpx.Request) -> httpx.Response:
        if request.url.host == "github.com":
            return httpx.Response(
                302,
                headers={"Location": "https://release-assets.githubusercontent.com/ok"},
            )
        return httpx.Response(200, content=st_bytes)

    verified = verify_submission_dir(
        ptr_dir,
        config=cfg,
        cache_dir=tmp_path / "cache",
        expected_owner="alice",
        http_transport=httpx.MockTransport(_serve_good),
    )
    assert verified.tensor_count == 2
    assert verified.manifest is not None
    assert (verified.adapter_dir / "adapter_model.safetensors").is_file()

    # Now host a disguised pickle with a matching SHA-256 -> MUST STILL BE REJECTED!
    pkl_bytes = pickle.dumps({"evil": "code"})
    pkl_file = tmp_path / "evil.bin"
    pkl_file.write_bytes(pkl_bytes)
    bad_manifest = manifest.model_copy(
        update={
            "submission_id": "adp_evil_002",
            "asset_sha256": compute_file_sha256(pkl_file),
            "asset_size_bytes": len(pkl_bytes),
        }
    )
    (ptr_dir / "manifest.json").write_text(
        json.dumps(bad_manifest.model_dump(mode="json")), encoding="utf-8"
    )

    def _serve_evil(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=pkl_bytes)

    with pytest.raises(SubmissionVerificationError, match="Disguised pickle"):
        verify_submission_dir(
            ptr_dir,
            config=cfg,
            cache_dir=tmp_path / "cache",
            expected_owner="alice",
            http_transport=httpx.MockTransport(_serve_evil),
        )


def test_fetch_open_submission_prs_downloads_only_lightweight_pointers(tmp_path: Path) -> None:
    cfg = _default_cfg()

    def _mock_prs(request: httpx.Request) -> httpx.Response:
        p = request.url.path
        if p == "/repos/stu2230085-maker/crowdlora/pulls":
            return httpx.Response(
                200,
                json=[{"number": 11, "user": {"login": "alice"}}],
            )
        if p == "/repos/stu2230085-maker/crowdlora/pulls/11/files":
            return httpx.Response(
                200,
                json=[
                    {
                        "filename": "submissions/adapters/adp_01/manifest.json",
                        "raw_url": "https://raw.githubusercontent.com/alice/crowdlora/br/manifest.json",
                    },
                    {
                        "filename": "submissions/adapters/adp_01/metadata.json",
                        "raw_url": "https://raw.githubusercontent.com/alice/crowdlora/br/metadata.json",
                    },
                    {
                        # Ignored arbitrary file outside allowed JSON set
                        "filename": "submissions/adapters/adp_01/evil.pkl",
                        "raw_url": "https://raw.githubusercontent.com/alice/crowdlora/br/evil.pkl",
                    },
                ],
            )
        if request.url.host == "raw.githubusercontent.com":
            return httpx.Response(200, content=b'{"ok": true}')
        return httpx.Response(404)

    items = fetch_open_submission_prs(
        config=cfg,
        output_dir=tmp_path / "pr_out",
        category="adapters",
        http_transport=httpx.MockTransport(_mock_prs),
    )
    assert len(items) == 1
    assert items[0].pr_number == 11
    assert items[0].pr_author == "alice"
    assert sorted(f.name for f in items[0].local_dir.iterdir()) == ["manifest.json", "metadata.json"]


def test_domain_regression_guard() -> None:
    ref = {"cpp": 20.0, "python": 25.0, "ja": 30.0}
    ok, regs = check_domain_regression({"cpp": 20.5, "python": 24.9, "ja": 30.2}, ref, max_regression_pct=1.0)
    assert ok is True
    assert regs == []

    bad_ok, bad_regs = check_domain_regression({"cpp": 22.0, "python": 25.0, "ja": 29.0}, ref, max_regression_pct=1.0)
    assert bad_ok is False
    assert len(bad_regs) == 1 and bad_regs[0].startswith("ja(")


def test_full_round_1_to_round_2_release_warm_start_and_parent_delta_merge(tmp_path: Path) -> None:
    """E2E: Round 1 merge -> GitHub Release & config bump -> Round 2 Warm-Start train -> parent_delta TIES/DARE merge."""
    torch.manual_seed(77)
    model_dir = tmp_path / "tiny_qwen3_rounds"
    model_dir.mkdir()

    vocab_tokens = [
        "<pad>", "<eos>", "<unk>", "<|im_start|>", "<|im_end|>",
        "system", "user", "assistant",
        "cpp", "raii", "vector", "mutex", "span",
        "python", "yield", "asyncio", "bisect", "dataclass",
        "日本語", "メモリ", "安全", "高速", "並列", "設計",
    ]
    vocab = {t: i for i, t in enumerate(vocab_tokens)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        chat_template=(
            "{% for message in messages %}"
            "<|im_start|> {{ message['role'] }} {{ message['content'] }} <|im_end|> "
            "{% endfor %}"
        ),
    )
    fast_tok.save_pretrained(str(model_dir))
    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(vocab),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            pad_token_id=0,
            eos_token_id=1,
        )
    ).save_pretrained(str(model_dir), safe_serialization=True)

    eval_file = tmp_path / "eval.jsonl"
    eval_items = [
        {
            "id": "e-cpp",
            "lang": "cpp",
            "messages": [
                {"role": "user", "content": "cpp raii"},
                {"role": "assistant", "content": ("cpp raii vector mutex span 安全 " * 12).strip()},
            ],
            "source_url": "https://github.com/stu2230085-maker/crowdlora/blob/main/benchmarks/eval_set.jsonl#L1",
            "source_name": "eval",
            "license": "CC0-1.0",
        },
        {
            "id": "e-py",
            "lang": "python",
            "messages": [
                {"role": "user", "content": "python yield"},
                {"role": "assistant", "content": ("python yield asyncio bisect dataclass 高速 " * 12).strip()},
            ],
            "source_url": "https://github.com/stu2230085-maker/crowdlora/blob/main/benchmarks/eval_set.jsonl#L2",
            "source_name": "eval",
            "license": "CC0-1.0",
        },
        {
            "id": "e-ja",
            "lang": "ja",
            "messages": [
                {"role": "user", "content": "日本語 設計"},
                {"role": "assistant", "content": ("日本語 メモリ 安全 高速 並列 設計 " * 12).strip()},
            ],
            "source_url": "https://github.com/stu2230085-maker/crowdlora/blob/main/benchmarks/eval_set.jsonl#L3",
            "source_name": "eval",
            "license": "CC0-1.0",
        },
    ]
    eval_file.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in eval_items) + "\n", encoding="utf-8")

    # Write Round 1 config.yaml in tmp_path
    raw_cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw_cfg["base_model"] = str(model_dir)
    raw_cfg["lora"]["r"] = 4
    raw_cfg["lora"]["lora_alpha"] = 8
    raw_cfg["lora"]["lora_dropout"] = 0.0
    raw_cfg["training"].update(
        {
            "quantization_4bit": False,
            "max_seq_length": 128,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "learning_rate": 3e-3,
            "max_steps": 8,
            "save_steps": 20,
            "logging_steps": 4,
        }
    )
    raw_cfg["evaluation"].update({"eval_file": str(eval_file), "batch_size": 3, "max_seq_length": 128})
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    cfg_r1 = load_config(cfg_path)

    # --- ROUND 1 ---
    r1_c1 = tmp_path / "r1_subs" / "c1"
    r1_c2 = tmp_path / "r1_subs" / "c2"
    run_training(cfg_r1, eval_file, r1_c1, checkpoint_dir=tmp_path / "ck_r1_1", allow_cpu=True)
    run_training(cfg_r1, eval_file, r1_c2, checkpoint_dir=tmp_path / "ck_r1_2", allow_cpu=True, max_steps_override=10)

    r1_merged = tmp_path / "r1_merged"
    r1_report = merge_submissions(
        config=cfg_r1,
        candidate_dirs=[r1_c1, r1_c2],
        output_dir=r1_merged,
        compare_methods=["linear", "ties"],
        allow_cpu=True,
    )
    assert r1_report.merged_eval_score is not None and r1_report.base_eval_score is not None
    assert r1_report.merged_eval_score > r1_report.base_eval_score

    # Publish Round 1 to mock GitHub Release AND bump config.yaml to Round 2!
    uploaded_zip_store: dict[str, bytes] = {}

    def _mock_release_api(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/releases"):
            return httpx.Response(
                201,
                json={"upload_url": "https://uploads.github.com/repos/stu2230085-maker/crowdlora/releases/1/assets{?name,label}"},
            )
        if request.method == "POST" and "/releases/1/assets" in request.url.path:
            name = request.url.params["name"]
            uploaded_zip_store[name] = request.content
            return httpx.Response(
                201,
                json={
                    "browser_download_url": f"https://github.com/stu2230085-maker/crowdlora/releases/download/round-001/{name}"
                },
            )
        return httpx.Response(404)

    rel = publish_round_release(
        config=cfg_r1,
        merged_adapter_dir=r1_merged,
        config_path=cfg_path,
        rounds_dir=tmp_path / "rounds",
        bundle_dir=tmp_path / "releases",
        publish=True,
        bump_config=True,
        token="ghp_test_maintainer_tok",
        http_transport=httpx.MockTransport(_mock_release_api),
    )
    assert rel.round_id == 1
    assert rel.next_round_id == 2
    assert rel.config_bumped is True
    assert rel.round_manifest_path.is_file()
    assert "adapter_round_001.zip" in uploaded_zip_store

    # Reload Round 2 config (point parent_adapter_url to the verified local zip for offline train/merge)
    cfg_r2_remote = load_config(cfg_path)
    assert cfg_r2_remote.round.id == 2
    assert cfg_r2_remote.round.merge_origin == "parent_delta"
    assert cfg_r2_remote.round.parent_adapter_sha256 == rel.bundle_sha256
    assert cfg_r2_remote.compute_hash() != cfg_r1.compute_hash()

    # Old Round 1 candidate MUST be rejected under Round 2 config_hash!
    with pytest.raises(SubmissionVerificationError, match="config_hash mismatch"):
        verify_submission_dir(r1_c1, cfg_r2_remote)

    # --- ROUND 2: Warm-Start from Round 1 ZIP + Parent-Delta TIES / DARE Merge ---
    cfg_r2 = cfg_r2_remote.model_copy(
        update={
            "round": cfg_r2_remote.round.model_copy(update={"parent_adapter_url": str(rel.bundle_zip)}),
            "training": cfg_r2_remote.training.model_copy(update={"learning_rate": 3e-3, "max_steps": 10}),
        }
    )

    r2_c1 = tmp_path / "r2_subs" / "c1"
    r2_c2 = tmp_path / "r2_subs" / "c2"
    run_training(cfg_r2, eval_file, r2_c1, checkpoint_dir=tmp_path / "ck_r2_1", allow_cpu=True)
    run_training(cfg_r2, eval_file, r2_c2, checkpoint_dir=tmp_path / "ck_r2_2", allow_cpu=True, max_steps_override=12)

    r2_merged = tmp_path / "r2_merged"
    r2_report = merge_submissions(
        config=cfg_r2,
        candidate_dirs=[r2_c1, r2_c2],
        output_dir=r2_merged,
        compare_methods=["linear", "ties", "dare_ties"],
        allow_cpu=True,
        cache_dir=tmp_path / "r2_cache",
    )
    assert r2_report.merge_origin == "parent_delta"
    assert r2_report.parent_eval_score is not None
    assert r2_report.merged_eval_score is not None
    # Round 2 merged adapter must strictly improve over Round 1 parent!
    assert r2_report.merged_eval_score > r2_report.parent_eval_score
    verify_submission_dir(r2_merged, cfg_r2, allow_merged_alpha=True)


def test_fetch_open_submission_prs_blocks_traversal_token_leak_and_ssrf(tmp_path: Path) -> None:
    cfg = _default_cfg()
    seen_raw_auth: list[str | None] = []
    secret_token = "ghp_super_secret_pr_fetcher_token_123456789"

    # 1. Verify Authorization token is NEVER forwarded to raw.githubusercontent.com
    def _mock_token_isolation(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/stu2230085-maker/crowdlora/pulls":
            assert request.headers.get("Authorization") == f"Bearer {secret_token}"
            return httpx.Response(200, json=[{"number": 21, "user": {"login": "alice"}}])
        if request.url.path == "/repos/stu2230085-maker/crowdlora/pulls/21/files":
            return httpx.Response(
                200,
                json=[
                    {
                        "filename": "submissions/adapters/adp_02/manifest.json",
                        "raw_url": "https://raw.githubusercontent.com/alice/crowdlora/br/manifest.json",
                    }
                ],
            )
        if request.url.host == "raw.githubusercontent.com":
            seen_raw_auth.append(request.headers.get("Authorization"))
            return httpx.Response(200, content=b'{"ok": true}')
        return httpx.Response(404)

    items = fetch_open_submission_prs(
        config=cfg,
        output_dir=tmp_path / "pr_isolated",
        category="adapters",
        token=secret_token,
        http_transport=httpx.MockTransport(_mock_token_isolation),
    )
    assert len(items) == 1
    assert seen_raw_auth == [None]

    # 2. Block '..' path traversal in submission_id
    def _mock_traversal(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/pulls"):
            return httpx.Response(200, json=[{"number": 22, "user": {"login": "mallory"}}])
        return httpx.Response(
            200,
            json=[
                {
                    "filename": "submissions/adapters/../metadata.json",
                    "raw_url": "https://raw.githubusercontent.com/mallory/crowdlora/br/metadata.json",
                }
            ],
        )

    with pytest.raises(RuntimeError, match="Invalid submission_id"):
        fetch_open_submission_prs(
            config=cfg,
            output_dir=tmp_path / "pr_traversal",
            category="adapters",
            http_transport=httpx.MockTransport(_mock_traversal),
        )

    # 3. Block disallowed external raw_url & SSRF redirect
    def _mock_ssrf_redirect(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/pulls"):
            return httpx.Response(200, json=[{"number": 23, "user": {"login": "mallory"}}])
        if request.url.path.endswith("/files"):
            return httpx.Response(
                200,
                json=[
                    {
                        "filename": "submissions/adapters/adp_03/manifest.json",
                        "raw_url": "https://github.com/mallory/crowdlora/raw/br/manifest.json",
                    }
                ],
            )
        return httpx.Response(
            302,
            headers={"Location": "https://169.254.169.254/latest/meta-data/"},
        )

    with pytest.raises(RuntimeError, match="Disallowed PR raw_url host"):
        fetch_open_submission_prs(
            config=cfg,
            output_dir=tmp_path / "pr_ssrf",
            category="adapters",
            http_transport=httpx.MockTransport(_mock_ssrf_redirect),
        )
