"""Tests for safetensors-only enforcement, pickle rejection, and config_hash verification."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from crowdlora.config import AppConfig, load_config
from crowdlora.verify import SubmissionVerificationError, verify_submission_dir

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_default_cfg() -> AppConfig:
    return load_config(REPO_ROOT / "config.yaml")


def _make_valid_submission(sub_dir: Path, cfg: AppConfig) -> Path:
    sub_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": np.zeros(
            (cfg.lora.r, 64), dtype=np.float32
        ),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": np.ones(
            (64, cfg.lora.r), dtype=np.float32
        ),
    }
    save_file(tensors, str(sub_dir / "adapter_model.safetensors"))

    adapter_cfg = {
        "peft_type": "LORA",
        "base_model_name_or_path": cfg.base_model,
        "r": cfg.lora.r,
        "lora_alpha": cfg.lora.lora_alpha,
        "target_modules": list(cfg.lora.target_modules),
    }
    (sub_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")

    metadata = {
        "config_hash": cfg.compute_hash(),
        "base_model": cfg.base_model,
        "sample_count": 50,
        "eval_score": None,
        "library_versions": {"crowdlora": "0.1.0", "python": "3.12"},
        "sources": [
            {
                "source_name": "cpp_codeforces_cots",
                "license": "ODC-BY-4.0",
                "count": 50,
                "example_urls": ["https://huggingface.co/datasets/open-r1/codeforces-cots"],
            }
        ],
        "licenses": ["ODC-BY-4.0"],
        "created_at": "2026-11-27T00:00:00+00:00",
    }
    (sub_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return sub_dir


def test_accepts_clean_safetensors_submission(tmp_path: Path) -> None:
    cfg = _load_default_cfg()
    sub_dir = _make_valid_submission(tmp_path / "good_sub", cfg)
    verified = verify_submission_dir(sub_dir, cfg)
    assert verified.tensor_count == 2
    assert verified.metadata.sample_count == 50


@pytest.mark.parametrize(
    "forbidden_filename",
    [
        "adapter_model.bin",
        "pytorch_model.bin",
        "weights.pt",
        "weights.pth",
        "payload.pkl",
        "payload.pickle",
        "evil.py",
        "script.sh",
    ],
)
def test_rejects_non_safetensors_and_pickle_files(tmp_path: Path, forbidden_filename: str) -> None:
    cfg = _load_default_cfg()
    sub_dir = _make_valid_submission(tmp_path / f"bad_{forbidden_filename}", cfg)
    (sub_dir / forbidden_filename).write_bytes(pickle.dumps({"malicious": True}))

    with pytest.raises(SubmissionVerificationError, match="Forbidden|safetensors"):
        verify_submission_dir(sub_dir, cfg)


def test_rejects_disguised_raw_pickle_renamed_to_safetensors(tmp_path: Path) -> None:
    cfg = _load_default_cfg()
    sub_dir = _make_valid_submission(tmp_path / "disguised_pkl", cfg)
    # Overwrite .safetensors with raw Python pickle bytes
    (sub_dir / "adapter_model.safetensors").write_bytes(pickle.dumps({"w": [1, 2, 3]}))

    with pytest.raises(SubmissionVerificationError, match="Disguised pickle"):
        verify_submission_dir(sub_dir, cfg)


def test_rejects_torch_save_zip_renamed_to_safetensors(tmp_path: Path) -> None:
    cfg = _load_default_cfg()
    sub_dir = _make_valid_submission(tmp_path / "disguised_torch_save", cfg)
    # Overwrite .safetensors with torch.save() (ZIP + pickle format)
    torch.save({"lora_A": torch.ones(4, 4)}, sub_dir / "adapter_model.safetensors")

    with pytest.raises(SubmissionVerificationError, match="Disguised pickle"):
        verify_submission_dir(sub_dir, cfg)


def test_rejects_nan_or_inf_in_safetensors(tmp_path: Path) -> None:
    cfg = _load_default_cfg()
    sub_dir = _make_valid_submission(tmp_path / "nan_sub", cfg)
    bad_arr = np.array([[np.nan, 1.0]], dtype=np.float32)
    save_file({"base_model.lora_A.weight": bad_arr}, str(sub_dir / "adapter_model.safetensors"))

    with pytest.raises(SubmissionVerificationError, match="NaN or Inf"):
        verify_submission_dir(sub_dir, cfg)


def test_rejects_config_hash_mismatch(tmp_path: Path) -> None:
    cfg = _load_default_cfg()
    sub_dir = _make_valid_submission(tmp_path / "wrong_hash_sub", cfg)

    # Simulate maintainer having a different LoRA rank or base_model in config.yaml
    modified_cfg = cfg.model_copy(
        update={"lora": cfg.lora.model_copy(update={"r": 32})}
    )
    assert modified_cfg.compute_hash() != cfg.compute_hash()

    with pytest.raises(SubmissionVerificationError, match="config_hash mismatch"):
        verify_submission_dir(sub_dir, modified_cfg)


def test_rejects_tampered_adapter_config_even_if_metadata_hash_copied(tmp_path: Path) -> None:
    cfg = _load_default_cfg()
    sub_dir = _make_valid_submission(tmp_path / "tampered_rank", cfg)

    # Attacker keeps valid metadata.config_hash, but submits r=8 adapter_config.json
    adapter_cfg = json.loads((sub_dir / "adapter_config.json").read_text(encoding="utf-8"))
    adapter_cfg["r"] = 8
    (sub_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg), encoding="utf-8")

    with pytest.raises(SubmissionVerificationError, match="LoRA rank mismatch"):
        verify_submission_dir(sub_dir, cfg)


def test_config_hash_is_identical_across_windows_crlf_and_linux_lf(tmp_path: Path) -> None:
    raw_text = (REPO_ROOT / "config.yaml").read_text(encoding="utf-8")
    lf_file = tmp_path / "config_lf.yaml"
    crlf_file = tmp_path / "config_crlf.yaml"

    lf_file.write_bytes(raw_text.replace("\r\n", "\n").encode("utf-8"))
    crlf_file.write_bytes((raw_text.replace("\r\n", "\n").replace("\n", "\r\n") + "\r\n# extra comment\r\n").encode("utf-8"))

    assert load_config(lf_file).compute_hash() == load_config(crlf_file).compute_hash()


@pytest.mark.parametrize(
    ("bad_field", "bad_value", "match_msg"),
    [
        ("base_model_name_or_path", "evil/backdoored-model", "base_model_name_or_path mismatch"),
        ("auto_mapping", {"AutoModelForCausalLM": "evil.CustomModel"}, "Forbidden auto_mapping"),
        ("modules_to_save", ["lm_head"], "modules_to_save is not permitted"),
        ("fan_in_fan_out", True, "fan_in_fan_out=True is not permitted"),
    ],
)
def test_rejects_poisoned_adapter_config_fields(
    tmp_path: Path,
    bad_field: str,
    bad_value: object,
    match_msg: str,
) -> None:
    cfg = _load_default_cfg()
    sub_dir = _make_valid_submission(tmp_path / f"bad_{bad_field}", cfg)

    adapter_cfg = json.loads((sub_dir / "adapter_config.json").read_text(encoding="utf-8"))
    adapter_cfg[bad_field] = bad_value
    (sub_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg), encoding="utf-8")

    with pytest.raises(SubmissionVerificationError, match=match_msg):
        verify_submission_dir(sub_dir, cfg)
