"""Strict verification of submitted adapters (direct or GitHub Release pointer) and dataset submissions."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import httpx
from pydantic import ValidationError
from safetensors import SafetensorError, safe_open

from crowdlora.clean import detect_pii, has_secret_token
from crowdlora.config import AppConfig
from crowdlora.remote import (
    is_pointer_submission_dir,
    materialize_pointer_submission,
    validate_github_release_url,
)
from crowdlora.schema import DatasetRecord, ReleaseAssetManifest, SubmissionMetadata

FORBIDDEN_EXTENSIONS = {
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
    ".ckpt",
    ".joblib",
    ".npy",
    ".npz",
    ".h5",
    ".hdf5",
    ".onnx",
    ".py",
    ".pyc",
    ".pyo",
    ".sh",
    ".bash",
    ".bat",
    ".cmd",
    ".ps1",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
}

ALLOWED_ADAPTER_FILENAMES = {
    "adapter_model.safetensors",
    "adapter_config.json",
    "metadata.json",
    "ATTRIBUTION.md",
    "README.md",
}

REQUIRED_ADAPTER_FILENAMES = {
    "adapter_model.safetensors",
    "adapter_config.json",
    "metadata.json",
}

ALLOWED_ADAPTER_POINTER_FILENAMES = {
    "manifest.json",
    "adapter_config.json",
    "metadata.json",
    "README.md",
}

REQUIRED_ADAPTER_POINTER_FILENAMES = {
    "manifest.json",
    "adapter_config.json",
    "metadata.json",
}

ALLOWED_DATASET_FILENAMES = {
    "dataset.jsonl",
    "data_metadata.json",
    "README.md",
}

REQUIRED_DATASET_FILENAMES = {
    "dataset.jsonl",
    "data_metadata.json",
}

ALLOWED_DATASET_POINTER_FILENAMES = {
    "manifest.json",
    "data_metadata.json",
    "README.md",
}

REQUIRED_DATASET_POINTER_FILENAMES = {
    "manifest.json",
    "data_metadata.json",
}

# Keep legacy aliases for backwards compatibility
ALLOWED_FILENAMES = ALLOWED_ADAPTER_FILENAMES
REQUIRED_FILENAMES = REQUIRED_ADAPTER_FILENAMES

MAX_ADAPTER_BYTES = 95 * 1024 * 1024
MAX_DATASET_BYTES = 25 * 1024 * 1024

# Magic headers for Python pickle protocols and ZIP archives (used by torch.save)
PICKLE_OR_ZIP_MAGIC_PREFIXES = (
    b"\x80\x01",
    b"\x80\x02",
    b"\x80\x03",
    b"\x80\x04",
    b"\x80\x05",
    b"PK\x03\x04",
    b"PK\x05\x06",
)


class SubmissionVerificationError(ValueError):
    """Raised when a submitted adapter or dataset fails security or compatibility checks."""


@dataclass
class VerifiedSubmission:
    path: Path
    metadata: SubmissionMetadata
    tensor_count: int
    resolved_path: Path | None = None
    manifest: ReleaseAssetManifest | None = None

    @property
    def adapter_dir(self) -> Path:
        """Directory containing materialized adapter_model.safetensors & adapter_config.json."""
        return self.resolved_path or self.path


@dataclass
class VerifiedDatasetSubmission:
    path: Path
    metadata: SubmissionMetadata
    record_count: int
    resolved_path: Path | None = None
    manifest: ReleaseAssetManifest | None = None


def _check_not_disguised_pickle(file_path: Path) -> None:
    head = file_path.read_bytes()[:8]
    if len(head) < 8:
        raise SubmissionVerificationError(f"File is empty or truncated: {file_path.name}")
    for magic in PICKLE_OR_ZIP_MAGIC_PREFIXES:
        if head.startswith(magic):
            raise SubmissionVerificationError(
                f"Disguised pickle/archive detected in {file_path.name}; only genuine safetensors are accepted"
            )


def _check_bf16_finite_without_torch(st_path: Path, data_start: int, offsets: list[int], key: str) -> None:
    """Validate IEEE bfloat16 raw bytes for NaN/Inf without requiring PyTorch."""
    start_off, end_off = offsets
    byte_len = end_off - start_off
    if byte_len % 2 != 0:
        raise SubmissionVerificationError(f"Corrupted BF16 byte length for tensor '{key}'")
    with st_path.open("rb") as f:
        f.seek(data_start + start_off)
        raw = f.read(byte_len)
    for (u16,) in struct.iter_unpack("<H", raw):
        if (u16 & 0x7F80) == 0x7F80:
            raise SubmissionVerificationError(
                f"NaN or Inf values detected in adapter tensor '{key}'"
            )


def _inspect_safetensors_file(st_path: Path) -> int:
    """Safely inspect safetensors keys and check all tensors are finite (zero code execution)."""
    _check_not_disguised_pickle(st_path)
    if st_path.stat().st_size > MAX_ADAPTER_BYTES:
        raise SubmissionVerificationError(
            f"adapter_model.safetensors exceeds max allowed size ({MAX_ADAPTER_BYTES // (1024 * 1024)} MB)"
        )

    try:
        import torch

        has_torch = True
    except ImportError:
        has_torch = False

    tensor_count = 0
    try:
        if has_torch:
            with safe_open(str(st_path), framework="pt") as f:
                keys = list(f.keys())
                if not keys:
                    raise SubmissionVerificationError("adapter_model.safetensors contains zero tensors")
                for key in keys:
                    if "lora_" not in key:
                        raise SubmissionVerificationError(
                            f"Unexpected non-LoRA tensor key in safetensors: '{key}'"
                        )
                    t = f.get_tensor(key)
                    if not torch.isfinite(t).all().item():
                        raise SubmissionVerificationError(
                            f"NaN or Inf values detected in adapter tensor '{key}'"
                        )
                    tensor_count += 1
            return tensor_count

        with st_path.open("rb") as raw_f:
            header_len = struct.unpack("<Q", raw_f.read(8))[0]
            header = json.loads(raw_f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len

        with safe_open(str(st_path), framework="np") as f:
            keys = list(f.keys())
            if not keys:
                raise SubmissionVerificationError("adapter_model.safetensors contains zero tensors")
            for key in keys:
                if "lora_" not in key:
                    raise SubmissionVerificationError(
                        f"Unexpected non-LoRA tensor key in safetensors: '{key}'"
                    )
                meta = header.get(key, {})
                dtype_str = str(meta.get("dtype", ""))
                if dtype_str == "BF16":
                    _check_bf16_finite_without_torch(
                        st_path, data_start, meta["data_offsets"], key
                    )
                else:
                    import numpy as np

                    arr = f.get_tensor(key)
                    if not np.all(np.isfinite(arr)):
                        raise SubmissionVerificationError(
                            f"NaN or Inf values detected in adapter tensor '{key}'"
                        )
                tensor_count += 1
    except SafetensorError as exc:
        raise SubmissionVerificationError(f"Corrupted or invalid safetensors file: {exc}") from exc

    return tensor_count


def _scan_directory_files(
    sub_dir: Path,
    allowed_filenames: set[str],
    required_filenames: set[str],
) -> set[str]:
    if not sub_dir.is_dir():
        raise SubmissionVerificationError(f"Submission directory does not exist: {sub_dir}")

    present_names: set[str] = set()
    for entry in sorted(sub_dir.rglob("*")):
        if entry.is_symlink():
            raise SubmissionVerificationError(f"Symlinks are forbidden in submissions: {entry.name}")
        if entry.is_dir():
            raise SubmissionVerificationError(f"Unexpected subdirectory in submission: {entry.name}")

        rel_name = entry.relative_to(sub_dir).as_posix()
        suffix = entry.suffix.lower()
        if suffix in FORBIDDEN_EXTENSIONS:
            raise SubmissionVerificationError(
                f"Forbidden pickle/executable file format '{rel_name}' ({suffix}); only safetensors are accepted"
            )
        if rel_name not in allowed_filenames:
            raise SubmissionVerificationError(
                f"Unexpected file '{rel_name}' in submission; allowed files: {sorted(allowed_filenames)}"
            )
        present_names.add(rel_name)

    missing = required_filenames - present_names
    if missing:
        raise SubmissionVerificationError(f"Missing required submission files: {sorted(missing)}")
    return present_names


def _validate_metadata_file(
    meta_path: Path,
    config: AppConfig,
    expected_config_hash: str | None = None,
    check_config_hash: bool = True,
) -> SubmissionMetadata:
    try:
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata = SubmissionMetadata.model_validate(raw_meta)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise SubmissionVerificationError(f"Invalid {meta_path.name}: {exc}") from exc

    if check_config_hash:
        target_hash = expected_config_hash or config.compute_hash()
        if metadata.config_hash != target_hash:
            raise SubmissionVerificationError(
                f"config_hash mismatch: submission has '{metadata.config_hash}', expected '{target_hash}'"
            )

    if metadata.base_model != config.base_model:
        raise SubmissionVerificationError(
            f"base_model mismatch in {meta_path.name}: '{metadata.base_model}' != '{config.base_model}'"
        )

    allowed_licenses = set(config.cleaning.allowed_licenses)
    bad_licenses = [lic for lic in metadata.licenses if lic not in allowed_licenses]
    if bad_licenses:
        raise SubmissionVerificationError(f"Disallowed licenses in {meta_path.name}: {bad_licenses}")

    return metadata


def _validate_manifest_file(
    manifest_path: Path,
    expected_kind: str,
    config: AppConfig,
    expected_config_hash: str | None = None,
    expected_owner: str | None = None,
) -> ReleaseAssetManifest:
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = ReleaseAssetManifest.model_validate(raw)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise SubmissionVerificationError(f"Invalid manifest.json: {exc}") from exc

    if manifest.kind != expected_kind:
        raise SubmissionVerificationError(
            f"manifest.json kind mismatch: expected '{expected_kind}', got '{manifest.kind}'"
        )

    target_hash = expected_config_hash or config.compute_hash()
    if manifest.config_hash != target_hash:
        raise SubmissionVerificationError(
            f"manifest.json config_hash mismatch: '{manifest.config_hash}' != '{target_hash}'"
        )

    try:
        validate_github_release_url(manifest.asset_url, expected_owner=expected_owner)
    except ValueError as exc:
        raise SubmissionVerificationError(str(exc)) from exc

    return manifest


def verify_submission_dir(
    submission_dir: Path,
    config: AppConfig,
    expected_config_hash: str | None = None,
    allow_merged_alpha: bool = False,
    check_config_hash: bool = True,
    cache_dir: Path | None = None,
    expected_owner: str | None = None,
    http_transport: httpx.BaseTransport | None = None,
) -> VerifiedSubmission:
    """Validate an adapter directory (either direct local files or zero-bloat Release pointer)."""
    sub_dir = Path(submission_dir)
    manifest: ReleaseAssetManifest | None = None
    work_dir = sub_dir

    if is_pointer_submission_dir(sub_dir):
        _scan_directory_files(
            sub_dir,
            ALLOWED_ADAPTER_POINTER_FILENAMES,
            REQUIRED_ADAPTER_POINTER_FILENAMES,
        )
        _validate_manifest_file(
            sub_dir / "manifest.json",
            expected_kind="adapter",
            config=config,
            expected_config_hash=expected_config_hash,
            expected_owner=expected_owner,
        )
        try:
            work_dir, manifest = materialize_pointer_submission(
                submission_dir=sub_dir,
                max_bytes=MAX_ADAPTER_BYTES,
                cache_dir=cache_dir,
                expected_owner=expected_owner,
                transport=http_transport,
            )
        except (ValueError, httpx.HTTPError, OSError) as exc:
            raise SubmissionVerificationError(f"Failed to materialize Release asset: {exc}") from exc
    else:
        _scan_directory_files(sub_dir, ALLOWED_ADAPTER_FILENAMES, REQUIRED_ADAPTER_FILENAMES)

    metadata = _validate_metadata_file(
        work_dir / "metadata.json",
        config=config,
        expected_config_hash=expected_config_hash,
        check_config_hash=check_config_hash,
    )

    adapter_cfg_path = work_dir / "adapter_config.json"
    try:
        adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SubmissionVerificationError(f"Invalid adapter_config.json: {exc}") from exc

    if not isinstance(adapter_cfg, dict):
        raise SubmissionVerificationError("Invalid adapter_config.json: expected JSON object")
    if adapter_cfg.get("peft_type") != "LORA":
        raise SubmissionVerificationError(
            f"Unsupported peft_type '{adapter_cfg.get('peft_type')}'; expected 'LORA'"
        )
    base_model_in_cfg = adapter_cfg.get("base_model_name_or_path")
    if base_model_in_cfg is not None and str(base_model_in_cfg) != config.base_model:
        raise SubmissionVerificationError(
            f"base_model_name_or_path mismatch in adapter_config.json: '{base_model_in_cfg}' != '{config.base_model}'"
        )
    if adapter_cfg.get("auto_mapping"):
        raise SubmissionVerificationError("Forbidden auto_mapping field in adapter_config.json")
    if adapter_cfg.get("modules_to_save"):
        raise SubmissionVerificationError("modules_to_save is not permitted in LoRA adapter submissions")
    if adapter_cfg.get("fan_in_fan_out"):
        raise SubmissionVerificationError("fan_in_fan_out=True is not permitted in adapter_config.json")
    if adapter_cfg.get("r") != config.lora.r:
        raise SubmissionVerificationError(
            f"LoRA rank mismatch: adapter has r={adapter_cfg.get('r')}, expected r={config.lora.r}"
        )
    valid_alphas = {config.lora.lora_alpha, config.lora.r} if allow_merged_alpha else {config.lora.lora_alpha}
    if adapter_cfg.get("lora_alpha") not in valid_alphas:
        raise SubmissionVerificationError(
            f"LoRA alpha mismatch: adapter has lora_alpha={adapter_cfg.get('lora_alpha')}, expected {config.lora.lora_alpha}"
        )
    sub_targets = set(adapter_cfg.get("target_modules") or [])
    cfg_targets = set(config.lora.target_modules)
    if sub_targets != cfg_targets:
        raise SubmissionVerificationError(
            f"target_modules mismatch: adapter has {sorted(sub_targets)}, expected {sorted(cfg_targets)}"
        )

    tensor_count = _inspect_safetensors_file(work_dir / "adapter_model.safetensors")
    return VerifiedSubmission(
        path=sub_dir,
        metadata=metadata,
        tensor_count=tensor_count,
        resolved_path=work_dir,
        manifest=manifest,
    )


def verify_dataset_submission_dir(
    submission_dir: Path,
    config: AppConfig,
    expected_config_hash: str | None = None,
    cache_dir: Path | None = None,
    expected_owner: str | None = None,
    http_transport: httpx.BaseTransport | None = None,
) -> VerifiedDatasetSubmission:
    """Validate a CPU-only dataset submission (direct or Release pointer; zero PII/secrets)."""
    sub_dir = Path(submission_dir)
    manifest: ReleaseAssetManifest | None = None
    work_dir = sub_dir

    if is_pointer_submission_dir(sub_dir):
        _scan_directory_files(
            sub_dir,
            ALLOWED_DATASET_POINTER_FILENAMES,
            REQUIRED_DATASET_POINTER_FILENAMES,
        )
        _validate_manifest_file(
            sub_dir / "manifest.json",
            expected_kind="dataset",
            config=config,
            expected_config_hash=expected_config_hash,
            expected_owner=expected_owner,
        )
        try:
            work_dir, manifest = materialize_pointer_submission(
                submission_dir=sub_dir,
                max_bytes=MAX_DATASET_BYTES,
                cache_dir=cache_dir,
                expected_owner=expected_owner,
                transport=http_transport,
            )
        except (ValueError, httpx.HTTPError, OSError) as exc:
            raise SubmissionVerificationError(f"Failed to materialize Release dataset: {exc}") from exc
    else:
        _scan_directory_files(sub_dir, ALLOWED_DATASET_FILENAMES, REQUIRED_DATASET_FILENAMES)

    metadata = _validate_metadata_file(
        work_dir / "data_metadata.json",
        config=config,
        expected_config_hash=expected_config_hash,
    )

    jsonl_path = work_dir / "dataset.jsonl"
    if jsonl_path.stat().st_size > MAX_DATASET_BYTES:
        raise SubmissionVerificationError(
            f"dataset.jsonl exceeds max allowed size ({MAX_DATASET_BYTES // (1024 * 1024)} MB)"
        )

    allowed_licenses = set(config.cleaning.allowed_licenses)
    record_count = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = DatasetRecord.model_validate(json.loads(stripped))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise SubmissionVerificationError(
                    f"Invalid DatasetRecord at dataset.jsonl:{line_no}: {exc}"
                ) from exc

            if rec.license not in allowed_licenses:
                raise SubmissionVerificationError(
                    f"Disallowed license '{rec.license}' at dataset.jsonl:{line_no}"
                )
            full_text = rec.full_text()
            if has_secret_token(full_text):
                raise SubmissionVerificationError(
                    f"Secret/API token detected at dataset.jsonl:{line_no}; submission rejected"
                )
            pii_hits = detect_pii(full_text)
            if sum(pii_hits.values()) > 0:
                raise SubmissionVerificationError(
                    f"Unredacted PII detected at dataset.jsonl:{line_no} ({pii_hits}); run `crowdlora clean` first"
                )
            record_count += 1

    if record_count == 0:
        raise SubmissionVerificationError("dataset.jsonl contains 0 records")
    if record_count != metadata.sample_count:
        raise SubmissionVerificationError(
            f"sample_count mismatch: data_metadata.json says {metadata.sample_count}, dataset.jsonl has {record_count}"
        )

    return VerifiedDatasetSubmission(
        path=sub_dir,
        metadata=metadata,
        record_count=record_count,
        resolved_path=work_dir,
        manifest=manifest,
    )
