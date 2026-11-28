"""Unit tests for T4 vs Ampere+ native BF16 detection and 4-bit dtype selection."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from crowdlora.config import load_config
from crowdlora.evaluate import load_base_model_for_eval
from crowdlora.hardware import supports_native_bf16
from crowdlora.train import run_training

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_supports_native_bf16_distinguishes_t4_ampere_and_mixed_gpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)

    # Single Turing T4 (SM 7.5): emulation returns True, hardware capability is < 8.0 -> False
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: (7, 5))
    assert supports_native_bf16() is False

    # Single Ampere A100 / Ada L4 (SM >= 8.0): True
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: (8, 0))
    assert supports_native_bf16() is True

    # Mixed multi-GPU (GPU 0 = A100 SM 8.0, GPU 1 = T4 SM 7.5): must fall back to FP16 -> False
    caps = [(8, 0), (7, 5)]
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: caps[idx])
    assert supports_native_bf16() is False

    # Native emulation check returning False blocks BF16 even on SM 8.0
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: including_emulation,
    )
    assert supports_native_bf16() is False


@pytest.mark.parametrize(
    ("is_ampere", "expected_dtype"),
    [
        (False, torch.float16),
        (True, torch.bfloat16),
    ],
)
def test_load_base_model_for_eval_sets_dtype_and_bnb_compute_dtype(
    monkeypatch: pytest.MonkeyPatch,
    is_ampere: bool,
    expected_dtype: torch.dtype,
) -> None:
    cfg = load_config(REPO_ROOT / "config.yaml")
    captured_kwargs: dict[str, object] = {}

    fake_tok = SimpleNamespace(pad_token="<pad>", eos_token="<eos>")
    fake_model = MagicMock()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("crowdlora.evaluate.supports_native_bf16", lambda: is_ampere)
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: fake_tok,
    )

    def _fake_from_pretrained(model_id: str, **kwargs: object) -> MagicMock:
        captured_kwargs.update(kwargs)
        return fake_model

    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", _fake_from_pretrained)

    load_base_model_for_eval(cfg, allow_cpu=False)

    assert captured_kwargs["dtype"] is expected_dtype
    qcfg = captured_kwargs["quantization_config"]
    assert qcfg.bnb_4bit_compute_dtype is expected_dtype  # type: ignore[attr-defined]


def test_run_training_uses_fp16_for_t4_and_bf16_for_ampere(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(REPO_ROOT / "config.yaml")
    data_file = tmp_path / "train.jsonl"
    data_file.write_text(
        '{"id":"1","lang":"cpp","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello world " }],'
        '"source_url":"https://example.com","source_name":"test","license":"CC0-1.0"}\n',
        encoding="utf-8",
    )

    calls: list[dict[str, object]] = []

    def _run_case(is_ampere: bool) -> dict[str, object]:
        recorded: dict[str, object] = {}
        fake_tok = SimpleNamespace(pad_token="<pad>", eos_token="<eos>")

        class _FakeModel:
            def __init__(self) -> None:
                self.config = SimpleNamespace(use_cache=True)

            def save_pretrained(self, out_dir: str, safe_serialization: bool = True) -> None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                (Path(out_dir) / "adapter_model.safetensors").write_bytes(b"stub")

        class _FakeTrainer:
            def __init__(self, model: object, args: object, **kwargs: object) -> None:
                self.model = model
                recorded["bf16"] = args.bf16  # type: ignore[attr-defined]
                recorded["fp16"] = args.fp16  # type: ignore[attr-defined]

            def train(self, resume_from_checkpoint: str | None = None) -> None:
                return None

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(torch.cuda, "set_device", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            torch.cuda,
            "is_bf16_supported",
            lambda including_emulation=True: is_ampere,
        )
        monkeypatch.setattr("crowdlora.train._supports_native_bf16", lambda: is_ampere)
        monkeypatch.setattr(
            "transformers.AutoTokenizer.from_pretrained",
            lambda *args, **kwargs: fake_tok,
        )

        def _fake_model_load(model_id: str, **kwargs: object) -> _FakeModel:
            recorded["model_dtype"] = kwargs["dtype"]
            recorded["bnb_dtype"] = kwargs["quantization_config"].bnb_4bit_compute_dtype  # type: ignore[attr-defined]
            return _FakeModel()

        monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", _fake_model_load)
        monkeypatch.setattr("trl.SFTTrainer", _FakeTrainer)

        out_dir = tmp_path / ("ampere_out" if is_ampere else "t4_out")
        ckpt_dir = tmp_path / ("ampere_ck" if is_ampere else "t4_ck")
        run_training(cfg, data_file, out_dir, checkpoint_dir=ckpt_dir, run_eval=False)
        calls.append(recorded)
        return recorded

    t4 = _run_case(is_ampere=False)
    assert t4 == {
        "model_dtype": torch.float16,
        "bnb_dtype": torch.float16,
        "bf16": False,
        "fp16": True,
    }

    ampere = _run_case(is_ampere=True)
    assert ampere == {
        "model_dtype": torch.bfloat16,
        "bnb_dtype": torch.bfloat16,
        "bf16": True,
        "fp16": False,
    }
