"""End-to-end local tests for QLoRA/LoRA training, checkpoint auto-resume, and PEFT adapter merging."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from crowdlora.clean import clean_jsonl_file
from crowdlora.config import AppConfig, load_config
from crowdlora.merge import merge_submissions
from crowdlora.train import run_training
from crowdlora.verify import verify_submission_dir

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def tiny_qwen_env(tmp_path: Path) -> tuple[AppConfig, Path]:
    """Build a tiny local Qwen3 model + tokenizer on disk so train & merge run fast offline."""
    model_dir = tmp_path / "tiny_qwen3"
    model_dir.mkdir(parents=True, exist_ok=True)

    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<unk>": 2,
        "<|im_start|>": 3,
        "<|im_end|>": 4,
        "system": 5,
        "user": 6,
        "assistant": 7,
        "cpp": 8,
        "python": 9,
        "sort": 10,
        "vector": 11,
        "int": 12,
        "main": 13,
        "return": 14,
        "def": 15,
        "print": 16,
        "hello": 17,
        "日本語": 18,
        "解説": 19,
        "テスト": 20,
    }
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        chat_template=(
            "{% for message in messages %}"
            "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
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
    tiny_model = Qwen3ForCausalLM(qcfg)
    tiny_model.save_pretrained(str(model_dir), safe_serialization=True)

    base_cfg = load_config(REPO_ROOT / "config.yaml")
    test_cfg = base_cfg.model_copy(
        update={
            "base_model": str(model_dir),
            "lora": base_cfg.lora.model_copy(update={"r": 4, "lora_alpha": 8}),
            "training": base_cfg.training.model_copy(
                update={
                    "quantization_4bit": False,
                    "max_seq_length": 128,
                    "per_device_train_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "save_steps": 1,
                    "logging_steps": 1,
                    "max_steps": 2,
                }
            ),
        }
    )

    raw_jsonl = tmp_path / "raw.jsonl"
    samples = [
        {
            "id": f"s-{i}",
            "lang": "cpp" if i % 2 == 0 else "python",
            "messages": [
                {"role": "user", "content": f"cpp python sort vector {i}"},
                {
                    "role": "assistant",
                    "content": f"int main vector sort return def print hello 日本語 解説 テスト sample_{i} " + ("ok " * 25),
                },
            ],
            "source_url": f"https://ja.wikibooks.org/wiki/C%2B%2B?p={i}",
            "source_name": "cpp_ja_wikibooks",
            "license": "CC-BY-SA-4.0",
        }
        for i in range(6)
    ]
    raw_jsonl.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n",
        encoding="utf-8",
    )
    clean_jsonl = tmp_path / "clean.jsonl"
    stats = clean_jsonl_file(raw_jsonl, clean_jsonl, test_cfg.cleaning)
    assert stats.kept == 6
    return test_cfg, clean_jsonl


def test_end_to_end_train_checkpoint_resume_and_peft_merge(
    tiny_qwen_env: tuple[AppConfig, Path],
    tmp_path: Path,
) -> None:
    cfg, clean_jsonl = tiny_qwen_env
    submissions_dir = tmp_path / "submissions"
    submissions_dir.mkdir()

    # Participant 1: Train 1 step -> simulate interruption -> resume to step 2!
    ckpt_p1 = tmp_path / "ckpts_p1"
    out_p1 = submissions_dir / "participant_1"
    run_training(
        config=cfg,
        data_path=clean_jsonl,
        output_dir=out_p1,
        checkpoint_dir=ckpt_p1,
        allow_cpu=True,
        max_steps_override=1,
        run_eval=False,
    )
    assert (ckpt_p1 / "checkpoint-1").is_dir()

    # Resume from checkpoint-1 up to max_steps=2
    run_training(
        config=cfg,
        data_path=clean_jsonl,
        output_dir=out_p1,
        checkpoint_dir=ckpt_p1,
        allow_cpu=True,
        max_steps_override=2,
        run_eval=False,
    )
    v1 = verify_submission_dir(out_p1, cfg)
    assert v1.metadata.sample_count == 6

    # Participant 2: Train valid adapter with different seed
    cfg_p2 = cfg
    out_p2 = submissions_dir / "participant_2"
    run_training(
        config=cfg_p2,
        data_path=clean_jsonl,
        output_dir=out_p2,
        checkpoint_dir=tmp_path / "ckpts_p2",
        allow_cpu=True,
        max_steps_override=2,
        run_eval=False,
    )

    # Bad Submission A: Contains forbidden .pkl file -> must be auto-rejected during merge
    bad_pkl_dir = submissions_dir / "bad_pickle_sub"
    bad_pkl_dir.mkdir()
    (bad_pkl_dir / "evil.pkl").write_bytes(pickle.dumps({"bad": 1}))

    # Bad Submission B: Wrong config_hash -> must be auto-rejected during merge
    bad_hash_dir = submissions_dir / "bad_hash_sub"
    bad_hash_dir.mkdir()
    for f in out_p1.iterdir():
        (bad_hash_dir / f.name).write_bytes(f.read_bytes())
    tampered_meta = json.loads((bad_hash_dir / "metadata.json").read_text(encoding="utf-8"))
    tampered_meta["config_hash"] = "sha256:0000000000000000"
    (bad_hash_dir / "metadata.json").write_text(json.dumps(tampered_meta), encoding="utf-8")

    # Merge using PEFT add_weighted_adapter (test ties and dare_ties!)
    for method in ("ties", "dare_ties", "linear"):
        merged_out = tmp_path / f"merged_{method}"
        candidates = sorted(submissions_dir.iterdir())
        report = merge_submissions(
            config=cfg,
            candidate_dirs=candidates,
            output_dir=merged_out,
            method=method,  # type: ignore[arg-type]
            density=0.5,
            quality_gate=False,
        )
        assert len(report.accepted) == 2
        assert len(report.rejected) == 2
        assert report.total_samples == 12

        # Merged output must itself pass strict verification AND load cleanly via PeftModel!
        verified_merged = verify_submission_dir(merged_out, cfg, allow_merged_alpha=True)
        assert verified_merged.metadata.sample_count == 12

        base = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=torch.float32)
        loaded_peft = PeftModel.from_pretrained(base, str(merged_out))
        inp = torch.tensor([[3, 6, 8, 10, 4]])
        with torch.no_grad():
            logits = loaded_peft(inp).logits
        assert logits.shape == (1, 5, base.config.vocab_size)
        assert torch.isfinite(logits).all()
