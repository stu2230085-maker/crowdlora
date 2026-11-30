"""Round-based iterative training, parent-delta SVD merging, PR fetching, and GitHub Releases publishing."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import httpx
import yaml

from crowdlora.clean import _fingerprint
from crowdlora.config import AppConfig
from crowdlora.remote import (
    _is_allowed_redirect_host,
    compute_file_sha256,
    download_verified_release_asset,
    safe_extract_zip,
)
from crowdlora.schema import DatasetRecord, SubmissionMetadata, utc_now_iso
from crowdlora.verify import (
    MAX_ADAPTER_BYTES,
    SubmissionVerificationError,
    verify_dataset_submission_dir,
    verify_submission_dir,
)

GITHUB_API_BASE = "https://api.github.com"
DeltaMergeMethod = Literal["linear", "ties", "dare_ties", "dare_linear", "svd"]

_ROUND_LR_SCHEDULE: dict[int, float] = {
    1: 2.0e-4,
    2: 1.5e-4,
    3: 1.0e-4,
}


@dataclass
class FetchedPRSubmission:
    pr_number: int
    pr_author: str
    submission_id: str
    category: Literal["adapters", "datasets"]
    local_dir: Path


@dataclass
class RoundReleaseResult:
    round_id: int
    release_tag: str
    bundle_zip: Path
    bundle_sha256: str
    asset_url: str | None
    round_manifest_path: Path
    attribution_path: Path | None = None
    config_bumped: bool = False
    next_round_id: int | None = None
    eval_score: float | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class ReplayBuildReport:
    output_path: Path
    accepted_dirs: list[Path] = field(default_factory=list)
    rejected: list[tuple[Path, str]] = field(default_factory=list)
    total_records: int = 0
    unique_records: int = 0
    duplicates_removed: int = 0
    counts_by_lang: dict[str, int] = field(default_factory=dict)


@dataclass
class UnpackReport:
    output_dir: Path
    accepted_adapters: list[Path] = field(default_factory=list)
    accepted_datasets: list[Path] = field(default_factory=list)
    rejected: list[tuple[Path, str]] = field(default_factory=list)


def _scrub_token(text: str, token: str | None) -> str:
    if not token:
        return text
    return text.replace(token, "[REDACTED_TOKEN]")


def resolve_parent_adapter(
    config: AppConfig,
    cache_dir: Path | None = None,
    http_transport: httpx.BaseTransport | None = None,
) -> Path | None:
    """Download/extract (if needed) and strictly verify the parent round adapter."""
    parent_ref = config.round.parent_adapter_url
    if not parent_ref:
        return None

    cache_root = cache_dir or (Path("work") / "cache" / "parents")
    cache_root.mkdir(parents=True, exist_ok=True)
    expected_sha = config.round.parent_adapter_sha256

    local_candidate = Path(parent_ref)
    if local_candidate.is_dir():
        verify_submission_dir(
            local_candidate,
            config=config,
            allow_merged_alpha=True,
            check_config_hash=False,
        )
        return local_candidate

    # Either a local .zip archive or a remote GitHub Release .zip URL
    if local_candidate.is_file():
        zip_path = local_candidate
        if expected_sha:
            actual_sha = compute_file_sha256(zip_path)
            if actual_sha != expected_sha:
                raise SubmissionVerificationError(
                    f"Parent adapter zip SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
                )
    elif parent_ref.startswith("https://"):
        if not expected_sha:
            raise SubmissionVerificationError(
                "round.parent_adapter_sha256 is required for remote parent_adapter_url"
            )
        digest_tag = expected_sha.split(":", 1)[-1][:16]
        zip_path = cache_root / f"parent_r{config.round.id}_{digest_tag}.zip"
        download_verified_release_asset(
            url=parent_ref,
            expected_sha256=expected_sha,
            dest_path=zip_path,
            max_bytes=MAX_ADAPTER_BYTES + 2 * 1024 * 1024,
            transport=http_transport,
        )
    else:
        raise FileNotFoundError(f"Parent adapter not found: {parent_ref}")

    zip_sha = expected_sha or compute_file_sha256(zip_path)
    zip_digest = zip_sha.split(":", 1)[-1][:16]
    extract_dir = cache_root / f"parent_r{config.round.id}_{zip_digest}_dir"
    if not (extract_dir / "adapter_model.safetensors").is_file():
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        safe_extract_zip(zip_path, extract_dir, max_total_bytes=MAX_ADAPTER_BYTES + 2 * 1024 * 1024)

    verify_submission_dir(
        extract_dir,
        config=config,
        allow_merged_alpha=True,
        check_config_hash=False,
    )
    return extract_dir


def prepare_warm_start_adapter(
    parent_dir: Path,
    config: AppConfig,
    dest_dir: Path,
) -> Path:
    """Align parent adapter's lora_alpha to config.lora.lora_alpha with mathematically identical W = s*B@A."""
    from safetensors.torch import load_file, save_file

    dest_dir.mkdir(parents=True, exist_ok=True)
    parent_cfg = json.loads((parent_dir / "adapter_config.json").read_text(encoding="utf-8"))
    parent_alpha = float(parent_cfg.get("lora_alpha", config.lora.lora_alpha))
    target_alpha = float(config.lora.lora_alpha)

    tensors = load_file(str(parent_dir / "adapter_model.safetensors"))
    if abs(parent_alpha - target_alpha) > 1e-8:
        ratio = parent_alpha / target_alpha
        scaled_tensors = {}
        for k, v in tensors.items():
            if "lora_B" in k:
                scaled_tensors[k] = (v.float() * ratio).to(v.dtype)
            else:
                scaled_tensors[k] = v
    else:
        scaled_tensors = tensors

    save_file(scaled_tensors, str(dest_dir / "adapter_model.safetensors"))
    aligned_cfg = dict(parent_cfg)
    aligned_cfg["lora_alpha"] = config.lora.lora_alpha
    aligned_cfg["lora_dropout"] = config.lora.lora_dropout
    aligned_cfg["base_model_name_or_path"] = config.base_model
    (dest_dir / "adapter_config.json").write_text(
        json.dumps(aligned_cfg, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return dest_dir


def _extract_lora_pairs(
    adapter_dir: Path,
) -> tuple[dict[str, tuple[object, object]], float, dict]:
    """Load safetensors as {module_prefix: (lora_A, lora_B)} plus scaling factor alpha/r."""
    from safetensors.torch import load_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
    raw = load_file(str(adapter_dir / "adapter_model.safetensors"))

    a_map: dict[str, object] = {}
    b_map: dict[str, object] = {}
    for k, tensor in raw.items():
        if ".lora_A." in k:
            prefix = k.split(".lora_A.", 1)[0]
            a_map[prefix] = tensor
        elif ".lora_B." in k:
            prefix = k.split(".lora_B.", 1)[0]
            b_map[prefix] = tensor

    pairs: dict[str, tuple[object, object]] = {}
    for prefix, a_t in a_map.items():
        if prefix in b_map:
            pairs[prefix] = (a_t, b_map[prefix])
    return pairs, scaling, cfg


def merge_adapters_with_parent_delta(
    parent_dir: Path,
    candidate_dirs: list[Path],
    weights: list[float],
    output_dir: Path,
    config: AppConfig,
    method: DeltaMergeMethod = "ties",
    density: float = 0.5,
) -> Path:
    """Merge Round t>=2 adapters in exact delta product space: W_new = W_parent + Merge({W_i - W_parent}).

    Uses PEFT's official `merge_utils` (`ties`, `dare_ties`, `dare_linear`, `task_arithmetic`)
    and compresses back to rank `config.lora.r` via truncated SVD, avoiding both A/B naive averaging
    and accidental pruning of previously learned parent knowledge.
    """
    import torch
    from peft.utils import merge_utils
    from safetensors.torch import save_file

    parent_pairs, parent_scaling, parent_cfg = _extract_lora_pairs(parent_dir)
    cand_loaded = [_extract_lora_pairs(cdir) for cdir in candidate_dirs]
    target_rank = config.lora.r

    # Match calibrated scaling for PEFT's disjoint_merge vs additive merge
    cal_weights = (
        [w * float(len(weights)) for w in weights]
        if method in ("ties", "dare_ties")
        else list(weights)
    )
    weight_tensor = torch.tensor(cal_weights, dtype=torch.float32)

    torch.manual_seed(config.training.seed)
    out_tensors: dict[str, torch.Tensor] = {}

    for prefix, (p_a_obj, p_b_obj) in parent_pairs.items():
        p_a: torch.Tensor = p_a_obj.float()  # type: ignore[union-attr]
        p_b: torch.Tensor = p_b_obj.float()  # type: ignore[union-attr]
        w_parent = parent_scaling * (p_b @ p_a)

        deltas: list[torch.Tensor] = []
        for c_pairs, c_scaling, _ in cand_loaded:
            c_a_obj, c_b_obj = c_pairs[prefix]
            w_cand = c_scaling * (c_b_obj.float() @ c_a_obj.float())  # type: ignore[union-attr]
            deltas.append(w_cand - w_parent)

        if method in ("linear", "svd"):
            merged_delta = merge_utils.task_arithmetic(deltas, weight_tensor)
        elif method == "ties":
            merged_delta = merge_utils.ties(deltas, weight_tensor, density=density)
        elif method == "dare_ties":
            merged_delta = merge_utils.dare_ties(deltas, weight_tensor, density=density)
        elif method == "dare_linear":
            merged_delta = merge_utils.dare_linear(deltas, weight_tensor, density=density)
        else:
            raise ValueError(f"Unsupported parent-delta merge method: {method}")

        w_new = w_parent + merged_delta

        # Optimal rank-r factorization via SVD: W_new ~= (U_r * sqrt(S_r)) @ (sqrt(S_r) * Vh_r)
        u, s, vh = torch.linalg.svd(w_new, full_matrices=False)
        r_eff = min(target_rank, s.shape[0])
        sqrt_s = torch.sqrt(torch.clamp(s[:r_eff], min=0.0))
        b_new = u[:, :r_eff] * sqrt_s.unsqueeze(0)
        a_new = sqrt_s.unsqueeze(1) * vh[:r_eff, :]

        if r_eff < target_rank:
            b_pad = torch.zeros((w_new.shape[0], target_rank), dtype=torch.float32)
            a_pad = torch.zeros((target_rank, w_new.shape[1]), dtype=torch.float32)
            b_pad[:, :r_eff] = b_new
            a_pad[:r_eff, :] = a_new
            b_new, a_new = b_pad, a_pad

        out_tensors[f"{prefix}.lora_A.weight"] = a_new.contiguous()
        out_tensors[f"{prefix}.lora_B.weight"] = b_new.contiguous()

    output_dir.mkdir(parents=True, exist_ok=True)
    st_path = output_dir / "adapter_model.safetensors"
    save_file(out_tensors, str(st_path))

    # Downcast to bfloat16 if >45MB so GitHub Release assets stay compact
    if st_path.stat().st_size > 45 * 1024 * 1024:
        compact = {k: v.to(torch.bfloat16) for k, v in out_tensors.items()}
        save_file(compact, str(st_path))

    out_cfg = dict(parent_cfg)
    out_cfg["r"] = target_rank
    out_cfg["lora_alpha"] = target_rank  # scaling = 1.0 matches W_new = B_new @ A_new
    out_cfg["base_model_name_or_path"] = config.base_model
    (output_dir / "adapter_config.json").write_text(
        json.dumps(out_cfg, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_dir


_SAFE_SUB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_MAX_PR_META_BYTES = 1024 * 1024  # 1 MiB limit for lightweight PR pointer/metadata JSONs


def _download_raw_pr_bytes(
    client: httpx.Client,
    raw_url: str,
    max_bytes: int = _MAX_PR_META_BYTES,
) -> bytes:
    current_url = raw_url.strip()
    for _ in range(5):
        parsed = urlparse(current_url)
        if parsed.scheme != "https" or not _is_allowed_redirect_host(parsed.netloc):
            raise ValueError(f"Disallowed PR raw_url host: {parsed.scheme}://{parsed.netloc}")
        with client.stream("GET", current_url) as resp:
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("Location", "").strip()
                if not loc:
                    raise ValueError("Empty redirect Location fetching PR submission file")
                current_url = loc
                continue
            resp.raise_for_status()
            content_len = resp.headers.get("Content-Length")
            if content_len and content_len.isdigit() and int(content_len) > max_bytes:
                raise ValueError(f"PR metadata file exceeds size limit ({max_bytes} bytes)")
            buf = bytearray()
            for chunk in resp.iter_bytes(chunk_size=65536):
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise ValueError(f"PR metadata stream exceeded limit ({max_bytes} bytes)")
            return bytes(buf)
    raise ValueError(f"Too many redirects fetching PR submission file: {raw_url}")


def fetch_open_submission_prs(
    config: AppConfig,
    output_dir: Path,
    category: Literal["adapters", "datasets"] = "adapters",
    token: str | None = None,
    api_base: str = GITHUB_API_BASE,
    http_transport: httpx.BaseTransport | None = None,
) -> list[FetchedPRSubmission]:
    """Fetch lightweight submission pointer/metadata files from open GitHub PRs without merging into main."""
    github_repo = config.repository.github_repo
    sub_prefix = f"{config.repository.submissions_dir.strip('/')}/{category}/"
    category_root = (output_dir / category).resolve()

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "CrowdLoRA/0.1",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    fetched: list[FetchedPRSubmission] = []
    allowed_names = (
        {"manifest.json", "adapter_config.json", "metadata.json"}
        if category == "adapters"
        else {"manifest.json", "data_metadata.json"}
    )

    try:
        with (
            httpx.Client(
                base_url=api_base,
                headers=headers,
                timeout=60.0,
                follow_redirects=False,
                transport=http_transport,
            ) as client,
            httpx.Client(
                headers={"User-Agent": "CrowdLoRA/0.1"},
                timeout=60.0,
                follow_redirects=False,
                transport=http_transport,
            ) as raw_client,
        ):
            prs_resp = client.get(
                f"/repos/{github_repo}/pulls",
                params={"state": "open", "per_page": 100},
            )
            prs_resp.raise_for_status()
            prs = prs_resp.json()

            for pr in prs:
                pr_number = int(pr["number"])
                pr_author = str(pr.get("user", {}).get("login") or "")
                files_resp = client.get(
                    f"/repos/{github_repo}/pulls/{pr_number}/files",
                    params={"per_page": 100},
                )
                files_resp.raise_for_status()
                pr_files = files_resp.json()

                grouped: dict[str, list[dict]] = {}
                for fobj in pr_files:
                    fname = str(fobj.get("filename") or "")
                    if not fname.startswith(sub_prefix):
                        continue
                    rest = fname[len(sub_prefix) :]
                    parts = rest.split("/")
                    if len(parts) != 2:
                        continue
                    sub_id, leaf = parts
                    if sub_id in (".", "..") or not _SAFE_SUB_ID_RE.match(sub_id):
                        raise ValueError(f"Invalid submission_id path segment in PR #{pr_number}: {sub_id!r}")
                    if leaf not in allowed_names:
                        continue
                    grouped.setdefault(sub_id, []).append(fobj)

                for sub_id, fobjs in grouped.items():
                    dest = (category_root / sub_id).resolve()
                    if not dest.is_relative_to(category_root):
                        raise ValueError(f"Path traversal blocked for submission_id {sub_id!r}")
                    dest.mkdir(parents=True, exist_ok=True)
                    for fobj in fobjs:
                        leaf = str(fobj["filename"]).rsplit("/", 1)[-1]
                        raw_url = str(fobj.get("raw_url") or "")
                        if not raw_url:
                            continue
                        payload_bytes = _download_raw_pr_bytes(raw_client, raw_url)
                        (dest / leaf).write_bytes(payload_bytes)

                    fetched.append(
                        FetchedPRSubmission(
                            pr_number=pr_number,
                            pr_author=pr_author,
                            submission_id=sub_id,
                            category=category,
                            local_dir=dest,
                        )
                    )
    except (httpx.HTTPError, KeyError, ValueError, OSError) as exc:
        raise RuntimeError(f"Failed fetching open PR submissions: {_scrub_token(str(exc), token)}") from None

    return fetched


def _upload_github_release_asset(
    github_repo: str,
    tag_name: str,
    release_name: str,
    release_body: str,
    asset_path: Path,
    token: str,
    prerelease: bool = False,
    api_base: str = GITHUB_API_BASE,
    http_transport: httpx.BaseTransport | None = None,
) -> str:
    """Create (or reuse) a GitHub Release and upload a binary asset via streaming binary POST."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "CrowdLoRA/0.1",
    }

    try:
        with httpx.Client(
            base_url=api_base,
            headers=headers,
            timeout=180.0,
            transport=http_transport,
        ) as client:
            rel_resp = client.post(
                f"/repos/{github_repo}/releases",
                json={
                    "tag_name": tag_name,
                    "name": release_name,
                    "body": release_body,
                    "draft": False,
                    "prerelease": prerelease,
                },
            )
            if rel_resp.status_code == 422:
                # Reuse existing release tag if re-running
                rel_resp = client.get(f"/repos/{github_repo}/releases/tags/{tag_name}")
            rel_resp.raise_for_status()
            rel_data = rel_resp.json()

            upload_tpl = str(rel_data["upload_url"])
            upload_base = re.sub(r"\{.*\}$", "", upload_tpl)
            upload_url = f"{upload_base}?name={asset_path.name}"

            asset_headers = {
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/octet-stream",
                "User-Agent": "CrowdLoRA/0.1",
            }
            up_resp = client.post(
                upload_url,
                headers=asset_headers,
                content=asset_path.read_bytes(),
            )
            up_resp.raise_for_status()
            return str(up_resp.json()["browser_download_url"])
    except (httpx.HTTPError, KeyError, ValueError, OSError) as exc:
        raise RuntimeError(f"GitHub Release upload failed: {_scrub_token(str(exc), token)}") from None


def generate_attribution_markdown(
    metadata: SubmissionMetadata,
    round_id: int | None = None,
    release_tag: str | None = None,
) -> str:
    """Generate ATTRIBUTION.md from verified SubmissionMetadata sources and licenses."""
    has_share_alike = any("SA" in lic.upper() for lic in metadata.licenses)
    heading = f"# CrowdLoRA Attribution ({release_tag})" if release_tag else "# CrowdLoRA Attribution"

    lines = [
        heading,
        "",
        "本ドキュメントは、マージ済み LoRA アダプターの学習に利用したベースモデルおよび公開データセットの帰属表示（Attribution）一覧です。",
        "ライセンス方針の詳細はリポジトリの `docs/licensing.md` を参照してください。",
        "",
        "## モデル・ビルド情報",
        "",
        f"- **Base Model**: `{metadata.base_model}`",
        f"- **Config Hash**: `{metadata.config_hash}`",
        f"- **Total Training Samples**: {metadata.sample_count}",
        f"- **Included Licenses**: {', '.join(f'`{lic}`' for lic in metadata.licenses) if metadata.licenses else 'N/A'}",
        f"- **Generated At**: `{metadata.created_at}`",
    ]
    if round_id is not None:
        lines.insert(8, f"- **Round**: {round_id}")

    if has_share_alike:
        lines.extend(
            [
                "",
                "## ShareAlike (CC-BY-SA) データセットに関する注記",
                "",
                "本ラウンドの学習データには `CC-BY-SA` 系ライセンスの公開テキスト（例: Wikipedia）が含まれます。",
                "再配布を行う際は、本 `ATTRIBUTION.md` および各原典ライセンス表記を保持してください。",
            ]
        )

    lines.extend(
        [
            "",
            "## 学習データソース一覧",
            "",
            "| Source Name | License | Samples | Reference URLs |",
            "| --- | --- | ---: | --- |",
        ]
    )
    for src in sorted(metadata.sources, key=lambda s: (s.source_name, s.license)):
        urls = ", ".join(src.example_urls[:3]) if src.example_urls else "-"
        lines.append(f"| `{src.source_name}` | `{src.license}` | {src.count} | {urls} |")

    lines.append("")
    return "\n".join(lines)


def discover_dataset_submission_dirs(submissions_root: Path) -> list[Path]:
    """Find candidate dataset submission directories (local or pointer manifests) under submissions_root."""
    if not submissions_root.is_dir():
        raise FileNotFoundError(f"Dataset submissions directory not found: {submissions_root}")

    if (
        (submissions_root / "data_metadata.json").is_file()
        or (submissions_root / "dataset.jsonl").is_file()
    ):
        return [submissions_root]

    datasets_subdir = submissions_root / "datasets"
    if datasets_subdir.is_dir():
        return [
            p
            for p in sorted(datasets_subdir.iterdir())
            if p.is_dir() and not p.name.startswith(".")
        ]

    return [
        p
        for p in sorted(submissions_root.iterdir())
        if p.is_dir() and not p.name.startswith(".") and p.name != "adapters"
    ]


def build_replay_dataset(
    config: AppConfig,
    submissions_root: Path,
    output_path: Path,
    max_samples: int | None = None,
    cache_dir: Path | None = None,
    http_transport: httpx.BaseTransport | None = None,
) -> ReplayBuildReport:
    """Verify & merge GPU-less dataset submissions into a deduplicated cross-round replay JSONL."""
    report = ReplayBuildReport(output_path=output_path)
    candidate_dirs = discover_dataset_submission_dirs(submissions_root)
    if not candidate_dirs:
        raise ValueError(f"No dataset submission directories found under {submissions_root}")

    expected_hash = config.compute_hash()
    seen_hashes: set[str] = set()
    kept_records: list[DatasetRecord] = []

    for cand in candidate_dirs:
        try:
            verified = verify_dataset_submission_dir(
                cand,
                config=config,
                expected_config_hash=expected_hash,
                cache_dir=cache_dir,
                http_transport=http_transport,
            )
        except SubmissionVerificationError as exc:
            report.rejected.append((cand, str(exc)))
            continue

        report.accepted_dirs.append(cand)
        jsonl_path = (verified.resolved_path or verified.path) / "dataset.jsonl"
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            rec = DatasetRecord.model_validate(json.loads(stripped))
            report.total_records += 1
            fp = _fingerprint(rec)
            if fp in seen_hashes:
                report.duplicates_removed += 1
                continue
            seen_hashes.add(fp)
            kept_records.append(rec)

    if not kept_records:
        raise ValueError(
            f"No valid dataset records remained after verification (rejected dirs: {len(report.rejected)})."
        )

    if max_samples is not None and max_samples > 0:
        kept_records = kept_records[:max_samples]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fout:
        for rec in kept_records:
            fout.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")
            report.counts_by_lang[rec.lang] = report.counts_by_lang.get(rec.lang, 0) + 1

    report.unique_records = len(kept_records)
    return report


def unpack_submission_zips(
    config: AppConfig,
    inbox_path: Path,
    output_dir: Path,
) -> UnpackReport:
    """Safely extract & strictly verify anonymous/local submission .zip files into adapters/ and datasets/."""
    if not inbox_path.exists():
        raise FileNotFoundError(f"Submission inbox not found: {inbox_path}")

    zip_files = (
        [inbox_path]
        if inbox_path.is_file()
        else sorted(p for p in inbox_path.rglob("*.zip") if p.is_file() and not p.name.startswith("."))
    )
    if not zip_files:
        raise ValueError(f"No .zip submission archives found under {inbox_path}")

    expected_hash = config.compute_hash()
    report = UnpackReport(output_dir=output_dir)
    used_names: set[tuple[str, str]] = set()

    for zp in zip_files:
        raw_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", zp.stem).strip("._") or "submission"
        with tempfile.TemporaryDirectory(prefix="crowdlora_unpack_") as tmp_str:
            stage = Path(tmp_str)
            try:
                safe_extract_zip(
                    zp,
                    stage,
                    max_total_bytes=MAX_ADAPTER_BYTES + 2 * 1024 * 1024,
                )
            except (zipfile.BadZipFile, ValueError, OSError) as exc:
                report.rejected.append((zp, f"Archive extraction rejected: {exc}"))
                continue

            is_dataset = (stage / "dataset.jsonl").is_file() or (stage / "data_metadata.json").is_file()
            category = "datasets" if is_dataset else "adapters"

            try:
                if is_dataset:
                    verify_dataset_submission_dir(
                        stage,
                        config=config,
                        expected_config_hash=expected_hash,
                    )
                else:
                    verify_submission_dir(
                        stage,
                        config=config,
                        expected_config_hash=expected_hash,
                    )
            except SubmissionVerificationError as exc:
                report.rejected.append((zp, str(exc)))
                continue

            cand_name = raw_stem
            suffix_idx = 2
            while (category, cand_name) in used_names:
                cand_name = f"{raw_stem}_{suffix_idx}"
                suffix_idx += 1
            used_names.add((category, cand_name))

            dest = output_dir / category / cand_name
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(stage, dest)

            if is_dataset:
                report.accepted_datasets.append(dest)
            else:
                report.accepted_adapters.append(dest)

    return report


def publish_round_release(
    config: AppConfig,
    merged_adapter_dir: Path,
    config_path: Path = Path("config.yaml"),
    rounds_dir: Path = Path("rounds"),
    bundle_dir: Path = Path("work/releases"),
    publish: bool = True,
    bump_config: bool = False,
    token: str | None = None,
    http_transport: httpx.BaseTransport | None = None,
) -> RoundReleaseResult:
    """Package verified merged adapter (+ ATTRIBUTION.md) into GitHub Release and optionally bump config.yaml."""
    verified = verify_submission_dir(
        merged_adapter_dir,
        config=config,
        allow_merged_alpha=True,
    )
    meta: SubmissionMetadata = verified.metadata
    round_id = config.round.id
    tag = f"round-{round_id:03d}"
    zip_name = f"adapter_round_{round_id:03d}.zip"

    bundle_dir.mkdir(parents=True, exist_ok=True)
    bundle_zip = bundle_dir / zip_name
    attribution_md = generate_attribution_markdown(meta, round_id=round_id, release_tag=tag)

    with tempfile.TemporaryDirectory() as tmp_str:
        stage = Path(tmp_str)
        for fname in ("adapter_model.safetensors", "adapter_config.json", "metadata.json"):
            shutil.copy2(verified.adapter_dir / fname, stage / fname)
        (stage / "ATTRIBUTION.md").write_text(attribution_md, encoding="utf-8")
        with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fname in (
                "adapter_model.safetensors",
                "adapter_config.json",
                "metadata.json",
                "ATTRIBUTION.md",
            ):
                zf.write(stage / fname, arcname=fname)

    bundle_sha = compute_file_sha256(bundle_zip)
    asset_url: str | None = None
    notes: list[str] = []

    if publish and token:
        release_body = (
            f"## CrowdLoRA Merged Adapter — {tag}\n\n"
            f"- **Base Model**: `{config.base_model}`\n"
            f"- **Config Hash**: `{meta.config_hash}`\n"
            f"- **Total Samples**: {meta.sample_count}\n"
            f"- **Eval Score**: {meta.eval_score if meta.eval_score is not None else 'N/A'}\n"
            f"- **SHA-256**: `{bundle_sha}`\n"
            f"- **Licenses**: {', '.join(meta.licenses)}\n"
            f"- **Attribution**: Included as `ATTRIBUTION.md` inside `{zip_name}`\n"
        )
        asset_url = _upload_github_release_asset(
            github_repo=config.repository.github_repo,
            tag_name=tag,
            release_name=f"CrowdLoRA {tag} Merged Adapter",
            release_body=release_body,
            asset_path=bundle_zip,
            token=token,
            prerelease=False,
            http_transport=http_transport,
        )
        notes.append(f"GitHub Release へ公開しました: {asset_url}")
    else:
        asset_url = (
            f"https://github.com/{config.repository.github_repo}/releases/download/{tag}/{zip_name}"
            if not publish
            else None
        )
        notes.append(
            "ドライランまたはトークン未指定のため GitHub Release へのアップロードをスキップしました。"
        )

    round_dir = rounds_dir / f"round_{round_id:03d}"
    round_dir.mkdir(parents=True, exist_ok=True)
    attribution_path = round_dir / "ATTRIBUTION.md"
    attribution_path.write_text(attribution_md, encoding="utf-8")

    manifest_path = round_dir / "manifest.json"
    manifest_payload = {
        "round_id": round_id,
        "release_tag": tag,
        "base_model": config.base_model,
        "config_hash": meta.config_hash,
        "sample_count": meta.sample_count,
        "eval_score": meta.eval_score,
        "eval_details": meta.eval_details,
        "licenses": meta.licenses,
        "sources": [s.model_dump(mode="json") for s in meta.sources],
        "asset_filename": zip_name,
        "asset_url": asset_url,
        "asset_sha256": bundle_sha,
        "asset_size_bytes": bundle_zip.stat().st_size,
        "attribution_file": "ATTRIBUTION.md",
        "created_at": utc_now_iso(),
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    config_bumped = False
    next_round_id: int | None = None
    if bump_config:
        if not asset_url:
            raise RuntimeError("Cannot --bump-config without a resolved Release asset URL")
        next_round_id = round_id + 1
        raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        raw_cfg["round"] = {
            "id": next_round_id,
            "parent_adapter_url": asset_url,
            "parent_adapter_sha256": bundle_sha,
            "parent_eval_score": meta.eval_score,
            "merge_origin": "parent_delta",
            "max_domain_regression_pct": config.round.max_domain_regression_pct,
        }
        next_lr = _ROUND_LR_SCHEDULE.get(next_round_id, 7.0e-5)
        raw_cfg["training"]["learning_rate"] = next_lr
        config_path.write_text(
            yaml.safe_dump(raw_cfg, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        config_bumped = True
        notes.append(
            f"{config_path} を Round {next_round_id} 用に自動更新しました (lr={next_lr}, merge_origin=parent_delta)。"
        )

    return RoundReleaseResult(
        round_id=round_id,
        release_tag=tag,
        bundle_zip=bundle_zip,
        bundle_sha256=bundle_sha,
        asset_url=asset_url,
        round_manifest_path=manifest_path,
        attribution_path=attribution_path,
        config_bumped=config_bumped,
        next_round_id=next_round_id,
        eval_score=meta.eval_score,
        notes=notes,
    )
