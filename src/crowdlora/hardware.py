"""Cross-platform (Linux / Windows) GPU detection without requiring PyTorch."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MIN_QLORA_VRAM_MB = 6000


@dataclass(frozen=True)
class HardwareInfo:
    has_cuda_gpu: bool
    gpu_name: str | None
    vram_mb: int | None
    torch_cuda_ready: bool
    recommended_mode: Literal["train", "collect_only"]
    reason: str


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt":
        win_candidates = [
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
        ]
        for cand in win_candidates:
            if cand.is_file():
                return str(cand)
    return None


def _query_nvidia_smi() -> tuple[str, int] | None:
    exe = _find_nvidia_smi()
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        first_line = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
        if not first_line or "," not in first_line:
            return None
        name_part, mem_part = first_line.rsplit(",", 1)
        return name_part.strip(), int(float(mem_part.strip()))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def detect_hardware(min_vram_mb: int = MIN_QLORA_VRAM_MB) -> HardwareInfo:
    """Detect NVIDIA CUDA GPU + VRAM on Linux and Windows cleanly."""
    gpu_name: str | None = None
    vram_mb: int | None = None
    torch_cuda_ready = False

    smi_res = _query_nvidia_smi()
    if smi_res is not None:
        gpu_name, vram_mb = smi_res

    try:
        import torch

        if torch.cuda.is_available():
            torch_cuda_ready = True
            props = torch.cuda.get_device_properties(0)
            gpu_name = gpu_name or props.name
            vram_mb = vram_mb or int(props.total_memory // (1024 * 1024))
    except ImportError:
        torch_cuda_ready = False

    if gpu_name is None:
        return HardwareInfo(
            has_cuda_gpu=False,
            gpu_name=None,
            vram_mb=None,
            torch_cuda_ready=False,
            recommended_mode="collect_only",
            reason="CUDA GPU が検出されなかったため、データ収集・提出専用モードで実行します。",
        )

    if vram_mb is not None and vram_mb < min_vram_mb:
        return HardwareInfo(
            has_cuda_gpu=True,
            gpu_name=gpu_name,
            vram_mb=vram_mb,
            torch_cuda_ready=torch_cuda_ready,
            recommended_mode="collect_only",
            reason=(
                f"GPU ({gpu_name}, VRAM {vram_mb} MB) は 4bit QLoRA 推奨容量 ({min_vram_mb} MB) "
                "未満のため、データ収集・提出専用モードで実行します。"
            ),
        )

    if not torch_cuda_ready:
        return HardwareInfo(
            has_cuda_gpu=True,
            gpu_name=gpu_name,
            vram_mb=vram_mb,
            torch_cuda_ready=False,
            recommended_mode="collect_only",
            reason=(
                f"GPU ({gpu_name}) を検出しましたが CUDA 版 PyTorch が未導入です。"
                "`uv sync --frozen --extra cuda` で学習モードを有効化できます。"
            ),
        )

    return HardwareInfo(
        has_cuda_gpu=True,
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        torch_cuda_ready=True,
        recommended_mode="train",
        reason=f"CUDA GPU ({gpu_name}, VRAM {vram_mb} MB) が利用可能です。4bit QLoRA 学習モードで実行します。",
    )


def supports_native_bf16() -> bool:
    """Return True only when all visible CUDA GPUs support native hardware BF16 (SM >= 8.0)."""
    try:
        import torch
    except ImportError:
        return False

    if not torch.cuda.is_available():
        return False
    device_count = torch.cuda.device_count()
    if device_count <= 0:
        return False
    if not all(torch.cuda.get_device_capability(idx)[0] >= 8 for idx in range(device_count)):
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())
