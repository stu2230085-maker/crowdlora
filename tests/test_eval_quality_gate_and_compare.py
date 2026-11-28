"""Phase 2 tests: shared evaluation benchmark, quality gate, weighting, and TIES/DARE/Linear comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from crowdlora.clean import detect_pii, has_secret_token
from crowdlora.config import AppConfig, load_config
from crowdlora.evaluate import load_eval_dataset, run_evaluation
from crowdlora.merge import (
    calibrated_peft_weights,
    compute_adapter_weights,
    merge_submissions,
)
from crowdlora.schema import DataSourceSummary, SubmissionMetadata
from crowdlora.train import run_training
from crowdlora.verify import VerifiedSubmission, verify_submission_dir

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_shared_benchmark_eval_set_integrity_and_domain_balance() -> None:
    eval_path = REPO_ROOT / "benchmarks" / "eval_set.jsonl"
    records, sha_hex = load_eval_dataset(eval_path)
    assert len(sha_hex) == 64
    assert len(records) == 18

    by_lang: dict[str, int] = {}
    for rec in records:
        by_lang[rec.lang] = by_lang.get(rec.lang, 0) + 1
        assert rec.license == "CC0-1.0"
        full = rec.full_text()
        assert sum(detect_pii(full).values()) == 0
        assert not has_secret_token(full)

    assert by_lang == {"cpp": 6, "python": 6, "ja": 6}


def test_quality_gate_and_sample_score_weighting_math(tmp_path: Path) -> None:
    def _mk_sub(name: str, samples: int, score: float | None, base_score: float = 20.0) -> VerifiedSubmission:
        details = {"base_eval_score": base_score} if score is not None else None
        meta = SubmissionMetadata(
            config_hash="sha256:test",
            base_model="test-model",
            sample_count=samples,
            eval_score=score,
            eval_details=details,
            library_versions={"python": "3.12"},
            sources=[DataSourceSummary(source_name="s", license="CC0-1.0", count=samples)],
            licenses=["CC0-1.0"],
        )
        p = tmp_path / name
        p.mkdir(exist_ok=True)
        return VerifiedSubmission(path=p, metadata=meta, tensor_count=4)

    cand_strong = _mk_sub("strong_big", samples=400, score=28.0, base_score=20.0)
    cand_modest = _mk_sub("modest_small", samples=100, score=22.0, base_score=20.0)
    cand_worse = _mk_sub("degraded", samples=1000, score=18.5, base_score=20.0)
    cand_equal = _mk_sub("no_gain", samples=500, score=20.0, base_score=20.0)
    cand_unscored = _mk_sub("unscored", samples=300, score=None, base_score=20.0)

    eligible, weights, gated_out = compute_adapter_weights(
        [cand_strong, cand_modest, cand_worse, cand_equal, cand_unscored],
        quality_gate=True,
    )
    assert [s.path.name for s in eligible] == ["strong_big", "modest_small"]
    assert len(gated_out) == 3
    assert pytest.approx(sum(weights), rel=1e-6) == 1.0
    # Larger sample_count AND higher eval_score must receive strictly higher weight
    assert weights[0] > weights[1]

    # Verify PEFT weight calibration for linear vs ties/dare_ties
    assert pytest.approx(sum(calibrated_peft_weights(weights, "linear")), rel=1e-6) == 1.0
    assert pytest.approx(sum(calibrated_peft_weights(weights, "dare_linear")), rel=1e-6) == 1.0
    assert pytest.approx(sum(calibrated_peft_weights(weights, "ties")), rel=1e-6) == 2.0
    assert pytest.approx(sum(calibrated_peft_weights(weights, "dare_ties")), rel=1e-6) == 2.0


def test_end_to_end_eval_quality_gate_spoof_detection_and_method_comparison(tmp_path: Path) -> None:
    """Train 2 helpful adapters + 1 degraded adapter with spoofed score, verify gate & TIES/DARE comparison."""
    torch.manual_seed(123)
    model_dir = tmp_path / "tiny_qwen3_eval"
    model_dir.mkdir(parents=True, exist_ok=True)

    vocab_tokens = [
        "<pad>",
        "<eos>",
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "system",
        "user",
        "assistant",
        "cpp",
        "unique_ptr",
        "raii",
        "mutex",
        "vector",
        "dijkstra",
        "python",
        "yield",
        "asyncio",
        "bisect",
        "dataclass",
        "日本語",
        "ガベージコレクション",
        "デッドロック",
        "ハッシュテーブル",
        "メモリ",
        "安全",
        "高速",
        "ノイズ",
        "崩壊",
    ]
    vocab = {tok: i for i, tok in enumerate(vocab_tokens)}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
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

    qcfg = Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=1,
    )
    Qwen3ForCausalLM(qcfg).save_pretrained(str(model_dir), safe_serialization=True)

    # Create miniature C++ / Python / JA shared eval_set.jsonl using known vocabulary
    eval_file = tmp_path / "mini_eval.jsonl"
    eval_items = [
        {
            "id": "e-cpp",
            "lang": "cpp",
            "messages": [
                {"role": "user", "content": "cpp raii"},
                {"role": "assistant", "content": ("cpp unique_ptr raii mutex vector 안전 " * 12).replace("안전", "安全").strip()},
            ],
            "source_url": "https://github.com/stu2230085-maker/crowdlora/blob/main/benchmarks/eval_set.jsonl#L1",
            "source_name": "mini_eval",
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
            "source_name": "mini_eval",
            "license": "CC0-1.0",
        },
        {
            "id": "e-ja",
            "lang": "ja",
            "messages": [
                {"role": "user", "content": "日本語 メモリ"},
                {"role": "assistant", "content": ("日本語 ガベージコレクション デッドロック ハッシュテーブル メモリ 安全 " * 10).strip()},
            ],
            "source_url": "https://github.com/stu2230085-maker/crowdlora/blob/main/benchmarks/eval_set.jsonl#L3",
            "source_name": "mini_eval",
            "license": "CC0-1.0",
        },
    ]
    eval_file.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in eval_items) + "\n",
        encoding="utf-8",
    )

    base_cfg = load_config(REPO_ROOT / "config.yaml")
    cfg: AppConfig = base_cfg.model_copy(
        update={
            "base_model": str(model_dir),
            "lora": base_cfg.lora.model_copy(update={"r": 4, "lora_alpha": 8, "lora_dropout": 0.0}),
            "training": base_cfg.training.model_copy(
                update={
                    "quantization_4bit": False,
                    "max_seq_length": 128,
                    "per_device_train_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "learning_rate": 3e-3,
                    "max_steps": 12,
                    "save_steps": 20,
                    "logging_steps": 6,
                }
            ),
            "evaluation": base_cfg.evaluation.model_copy(
                update={"eval_file": str(eval_file), "batch_size": 2, "max_seq_length": 128}
            ),
        }
    )

    # Train Specialist 1 (C++ & JA heavy) and Specialist 2 (Python & JA heavy)
    train_p1 = tmp_path / "train_p1.jsonl"
    train_p1.write_text(
        "\n".join(json.dumps({**eval_items[0], "id": f"p1-{i}"}, ensure_ascii=False) for i in range(4))
        + "\n"
        + "\n".join(json.dumps({**eval_items[2], "id": f"p1j-{i}"}, ensure_ascii=False) for i in range(2))
        + "\n",
        encoding="utf-8",
    )

    train_p2 = tmp_path / "train_p2.jsonl"
    train_p2.write_text(
        "\n".join(json.dumps({**eval_items[1], "id": f"p2-{i}"}, ensure_ascii=False) for i in range(4))
        + "\n"
        + "\n".join(json.dumps({**eval_items[2], "id": f"p2j-{i}"}, ensure_ascii=False) for i in range(4))
        + "\n",
        encoding="utf-8",
    )

    subs_dir = tmp_path / "submissions"
    cand_1 = subs_dir / "cand_cpp_ja"
    cand_2 = subs_dir / "cand_py_ja"

    run_training(cfg, train_p1, cand_1, checkpoint_dir=tmp_path / "ck1", allow_cpu=True)
    run_training(cfg, train_p2, cand_2, checkpoint_dir=tmp_path / "ck2", allow_cpu=True)

    # Verify post-train evaluation automatically populated eval_score > base_eval_score!
    meta_1 = json.loads((cand_1 / "metadata.json").read_text(encoding="utf-8"))
    meta_2 = json.loads((cand_2 / "metadata.json").read_text(encoding="utf-8"))
    assert meta_1["eval_score"] > meta_1["eval_details"]["base_eval_score"]
    assert meta_2["eval_score"] > meta_2["eval_details"]["base_eval_score"]

    # Also verify standalone run_evaluation matches
    standalone_m1 = run_evaluation(cfg, adapter_dir=cand_1, allow_cpu=True, update_metadata=False)
    assert pytest.approx(standalone_m1.eval_score, rel=1e-4) == meta_1["eval_score"]
    assert standalone_m1.score_delta is not None and standalone_m1.score_delta > 0

    # Create Candidate 3: Degraded adapter (inverted LoRA weights!) that LIES about eval_score=99.9 in metadata.json
    cand_bad = subs_dir / "cand_degraded_spoofed"
    cand_bad.mkdir(parents=True)
    good_tensors = load_file(str(cand_1 / "adapter_model.safetensors"))
    inverted_tensors = {
        k: (-3.0 * v if "lora_B" in k else v.clone()) for k, v in good_tensors.items()
    }
    save_file(inverted_tensors, str(cand_bad / "adapter_model.safetensors"))
    (cand_bad / "adapter_config.json").write_text(
        (cand_1 / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    spoofed_meta = dict(meta_1)
    spoofed_meta["eval_score"] = 99.9
    (cand_bad / "metadata.json").write_text(json.dumps(spoofed_meta, indent=2), encoding="utf-8")

    # Run maintainer merge with --re-evaluate + multi-method comparison (linear, ties, dare_ties, dare_linear)
    merged_out = tmp_path / "merged_best"
    report_json = tmp_path / "merge_comparison.json"
    report = merge_submissions(
        config=cfg,
        candidate_dirs=sorted(subs_dir.iterdir()),
        output_dir=merged_out,
        density=0.7,
        quality_gate=True,
        re_evaluate=True,
        compare_methods=["linear", "ties", "dare_ties", "dare_linear"],
        comparison_report_path=report_json,
        allow_cpu=True,
    )

    # Spoofed degraded candidate MUST be caught and rejected by live Quality Gate!
    accepted_names = [p.name for p, _, _ in report.accepted]
    rejected_names = [p.name for p, _ in report.rejected]
    assert accepted_names == ["cand_cpp_ja", "cand_py_ja"]
    assert rejected_names == ["cand_degraded_spoofed"]

    # All 4 merge methods must be compared and the winning merged adapter must beat the base model!
    assert {r.method for r in report.method_comparisons} == {
        "linear",
        "ties",
        "dare_ties",
        "dare_linear",
    }
    assert report.base_eval_score is not None
    assert report.merged_eval_score is not None
    assert report.merged_eval_score > report.base_eval_score

    # Verify exported merged adapter & comparison report JSON
    verified_merged = verify_submission_dir(merged_out, cfg, allow_merged_alpha=True)
    assert verified_merged.metadata.eval_score == report.merged_eval_score
    assert report_json.is_file()
    saved_cmp = json.loads(report_json.read_text(encoding="utf-8"))
    assert saved_cmp["selected_best_method"] == report.method
    assert len(saved_cmp["method_comparisons"]) == 4
