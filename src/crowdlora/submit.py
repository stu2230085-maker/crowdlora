"""Zero-bloat GitHub Release asset upload + lightweight pointer PR submission."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx
from rich.console import Console

from crowdlora.config import AppConfig
from crowdlora.consent import ensure_consent
from crowdlora.remote import compute_file_sha256
from crowdlora.schema import ReleaseAssetManifest, SubmissionMetadata, utc_now_iso
from crowdlora.train import (
    collect_library_versions,
    load_validated_records,
    summarize_dataset_records,
)
from crowdlora.verify import (
    verify_dataset_submission_dir,
    verify_submission_dir,
)

GITHUB_API_BASE = "https://api.github.com"


@dataclass
class SubmissionResult:
    kind: Literal["adapter", "dataset"]
    submission_id: str
    repo_subpath: str
    bundle_zip: Path
    pr_url: str | None = None
    branch_name: str | None = None
    asset_url: str | None = None
    asset_sha256: str | None = None
    dry_run: bool = False
    note: str = ""


def _scrub_secret(text: str, secret: str | None) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED_TOKEN]")


def _make_submission_id(kind: Literal["adapter", "dataset"]) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    short_uid = uuid.uuid4().hex[:8]
    prefix = "adp" if kind == "adapter" else "ds"
    return f"{prefix}_{stamp}_{short_uid}"


def _write_bundle_zip(stage_dir: Path, bundle_zip: Path) -> Path:
    bundle_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(stage_dir.iterdir()):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.name)
    return bundle_zip


def stage_adapter_submission(
    adapter_dir: Path,
    config: AppConfig,
    stage_dir: Path,
) -> SubmissionMetadata:
    """Validate adapter_dir and copy ONLY the 3 allowed safetensors/JSON files into stage_dir."""
    verify_submission_dir(adapter_dir, config=config)
    stage_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_model.safetensors", "adapter_config.json", "metadata.json"):
        shutil.copy2(adapter_dir / fname, stage_dir / fname)
    reverified = verify_submission_dir(stage_dir, config=config)
    return reverified.metadata


def stage_dataset_submission(
    dataset_path: Path,
    config: AppConfig,
    stage_dir: Path,
) -> SubmissionMetadata:
    """Validate cleaned JSONL, write data_metadata.json, and verify zero PII/secrets."""
    records = load_validated_records(dataset_path)
    source_summaries, unique_licenses = summarize_dataset_records(records)

    collection_seed: int | None = None
    for cand_meta in (
        dataset_path.with_suffix(".collect_meta.json"),
        dataset_path.parent / "raw.collect_meta.json",
    ):
        if cand_meta.is_file():
            try:
                collection_seed = json.loads(cand_meta.read_text(encoding="utf-8")).get("collection_seed")
                break
            except (json.JSONDecodeError, OSError):
                collection_seed = None

    metadata = SubmissionMetadata(
        config_hash=config.compute_hash(),
        base_model=config.base_model,
        sample_count=len(records),
        eval_score=None,
        eval_details=None,
        library_versions=collect_library_versions(),
        sources=source_summaries,
        licenses=unique_licenses,
        collection_seed=collection_seed,
        created_at=utc_now_iso(),
    )

    stage_dir.mkdir(parents=True, exist_ok=True)
    staged_jsonl = stage_dir / "dataset.jsonl"
    with staged_jsonl.open("w", encoding="utf-8") as fout:
        for rec in records:
            fout.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")

    (stage_dir / "data_metadata.json").write_text(
        json.dumps(metadata.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    verified = verify_dataset_submission_dir(stage_dir, config=config)
    return verified.metadata


def resolve_github_token(
    interactive_login: bool = True,
    console: Console | None = None,
) -> str | None:
    """Resolve GitHub token from env or `gh` CLI (never hardcoded, never logged)."""
    for env_key in ("GH_TOKEN", "GITHUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val

    gh_exe = shutil.which("gh")
    if not gh_exe:
        return None

    proc = subprocess.run(
        [gh_exe, "auth", "token"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()

    if not interactive_login:
        return None

    out = console or Console()
    out.print(
        "[bold cyan]GitHub PR 自動提出のためのワンクリック認証を起動します（ブラウザが開きます）。[/bold cyan]"
    )
    login_proc = subprocess.run(
        [gh_exe, "auth", "login", "--hostname", "github.com", "--git-protocol", "https", "--web"],
        check=False,
    )
    if login_proc.returncode != 0:
        return None

    retry = subprocess.run(
        [gh_exe, "auth", "token"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if retry.returncode == 0 and retry.stdout.strip():
        return retry.stdout.strip()
    return None


def _build_pr_body(
    kind: Literal["adapter", "dataset"],
    submission_id: str,
    metadata: SubmissionMetadata,
    manifest: ReleaseAssetManifest,
) -> str:
    kind_label = "LoRA Adapter (`safetensors` via GitHub Release)" if kind == "adapter" else "Cleaned Public Dataset (`jsonl` via GitHub Release)"
    score_line = f"{metadata.eval_score:.4f}" if metadata.eval_score is not None else "N/A (dataset-only)"
    sources_md = "\n".join(
        f"- `{s.source_name}` ({s.license}): {s.count} samples" for s in metadata.sources
    )
    size_mb = manifest.asset_size_bytes / (1024 * 1024)
    return (
        f"## CrowdLoRA Zero-Bloat Submission (`{submission_id}`)\n\n"
        f"- **Type**: {kind_label}\n"
        f"- **Base Model**: `{metadata.base_model}`\n"
        f"- **Config Hash**: `{metadata.config_hash}`\n"
        f"- **Sample Count**: {metadata.sample_count}\n"
        f"- **Eval Score**: {score_line}\n"
        f"- **Licenses**: {', '.join(metadata.licenses)}\n"
        f"- **Release Asset**: {manifest.asset_url} ({size_mb:.2f} MB)\n"
        f"- **Asset SHA-256**: `{manifest.asset_sha256}`\n"
        f"- **Created At**: `{metadata.created_at}`\n\n"
        f"### Data Sources\n{sources_md}\n\n"
        f"### Safety & Zero-Bloat Checklist\n"
        f"- [x] Opt-in consent granted before collection/upload\n"
        f"- [x] Binary payload hosted on contributor's GitHub Release (0 bytes of binary committed to Git history)\n"
        f"- [x] Strict safetensors-only / schema, SHA-256 & PII verification passed\n"
    )


def create_github_pr_via_api(
    github_repo: str,
    repo_subpath: str,
    stage_dir: Path,
    submission_id: str,
    kind: Literal["adapter", "dataset"],
    metadata: SubmissionMetadata,
    token: str,
    api_base: str = GITHUB_API_BASE,
    transport: httpx.BaseTransport | None = None,
) -> tuple[str, str, str, str]:
    """Upload payload binary to contributor's GitHub Release and open a lightweight (<5KB) pointer PR.

    Returns (pr_url, branch_name, asset_url, asset_sha256).
    """
    if "/" not in github_repo:
        raise ValueError(f"Invalid repository.github_repo '{github_repo}'; expected 'owner/repo'")
    upstream_owner, upstream_repo = github_repo.split("/", 1)
    branch_name = f"crowdlora/{submission_id}"
    release_tag = f"sub-{submission_id}"
    asset_filename: Literal["adapter_model.safetensors", "dataset.jsonl"] = (
        "adapter_model.safetensors" if kind == "adapter" else "dataset.jsonl"
    )
    asset_path = stage_dir / asset_filename
    asset_sha256 = compute_file_sha256(asset_path)
    asset_size = asset_path.stat().st_size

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
            transport=transport,
        ) as client:
            # 1. Identify authenticated GitHub user
            user_resp = client.get("/user")
            user_resp.raise_for_status()
            my_login = str(user_resp.json()["login"])

            # 2. Fetch upstream repository default branch
            up_resp = client.get(f"/repos/{upstream_owner}/{upstream_repo}")
            up_resp.raise_for_status()
            default_branch = str(up_resp.json().get("default_branch", "main"))

            # 3. Use direct repo if owner, else create/reuse fork
            if my_login.lower() == upstream_owner.lower():
                target_owner = upstream_owner
                target_repo = upstream_repo
            else:
                fork_resp = client.post(f"/repos/{upstream_owner}/{upstream_repo}/forks")
                if fork_resp.status_code not in (200, 201, 202):
                    fork_resp.raise_for_status()
                fork_data = fork_resp.json()
                target_owner = str(fork_data.get("owner", {}).get("login") or my_login)
                target_repo = str(fork_data.get("name") or upstream_repo)

                for _ in range(15):
                    check_ref = client.get(
                        f"/repos/{target_owner}/{target_repo}/git/ref/heads/{default_branch}"
                    )
                    if check_ref.status_code == 200:
                        break
                    time.sleep(2.0)

                client.post(
                    f"/repos/{target_owner}/{target_repo}/merge-upstream",
                    json={"branch": default_branch},
                )

            # 4. Upload payload binary to target_owner/target_repo GitHub Release (zero Git history bloat!)
            rel_resp = client.post(
                f"/repos/{target_owner}/{target_repo}/releases",
                json={
                    "tag_name": release_tag,
                    "target_commitish": default_branch,
                    "name": f"CrowdLoRA Submission {submission_id}",
                    "body": f"Auto-uploaded payload for CrowdLoRA PR ({submission_id}). SHA-256: `{asset_sha256}`",
                    "draft": False,
                    "prerelease": True,
                },
            )
            rel_resp.raise_for_status()
            upload_tpl = str(rel_resp.json()["upload_url"])
            upload_base = re.sub(r"\{.*\}$", "", upload_tpl)
            upload_url = f"{upload_base}?name={asset_filename}"

            asset_up_resp = client.post(
                upload_url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                    "Content-Type": "application/octet-stream",
                    "User-Agent": "CrowdLoRA/0.1",
                },
                content=asset_path.read_bytes(),
            )
            asset_up_resp.raise_for_status()
            asset_url = str(asset_up_resp.json()["browser_download_url"])

            manifest = ReleaseAssetManifest(
                kind=kind,
                submission_id=submission_id,
                asset_filename=asset_filename,
                asset_url=asset_url,
                asset_sha256=asset_sha256,
                asset_size_bytes=asset_size,
                release_tag=release_tag,
                config_hash=metadata.config_hash,
                created_at=utc_now_iso(),
            )

            # 5. Get base commit & base tree SHA
            ref_resp = client.get(
                f"/repos/{target_owner}/{target_repo}/git/ref/heads/{default_branch}"
            )
            ref_resp.raise_for_status()
            base_commit_sha = str(ref_resp.json()["object"]["sha"])

            commit_resp = client.get(
                f"/repos/{target_owner}/{target_repo}/git/commits/{base_commit_sha}"
            )
            commit_resp.raise_for_status()
            base_tree_sha = str(commit_resp.json()["tree"]["sha"])

            # 6. Commit ONLY lightweight JSON metadata + manifest.json pointer (<5KB total!) to Git
            pointer_files: dict[str, bytes] = {
                "manifest.json": json.dumps(
                    manifest.model_dump(mode="json"), indent=2, ensure_ascii=False
                ).encode("utf-8")
            }
            companion_names = (
                ("adapter_config.json", "metadata.json")
                if kind == "adapter"
                else ("data_metadata.json",)
            )
            for fname in companion_names:
                pointer_files[fname] = (stage_dir / fname).read_bytes()

            tree_entries: list[dict[str, str]] = []
            for fname, payload_bytes in sorted(pointer_files.items()):
                encoded = base64.b64encode(payload_bytes).decode("ascii")
                blob_resp = client.post(
                    f"/repos/{target_owner}/{target_repo}/git/blobs",
                    json={"content": encoded, "encoding": "base64"},
                )
                blob_resp.raise_for_status()
                blob_sha = str(blob_resp.json()["sha"])
                tree_entries.append(
                    {
                        "path": f"{repo_subpath.strip('/')}/{fname}",
                        "mode": "100644",
                        "type": "blob",
                        "sha": blob_sha,
                    }
                )

            # 7. Create tree, commit, branch ref, and Pull Request
            tree_resp = client.post(
                f"/repos/{target_owner}/{target_repo}/git/trees",
                json={"base_tree": base_tree_sha, "tree": tree_entries},
            )
            tree_resp.raise_for_status()
            new_tree_sha = str(tree_resp.json()["sha"])

            new_commit_resp = client.post(
                f"/repos/{target_owner}/{target_repo}/git/commits",
                json={
                    "message": f"submission({kind}): add pointer {submission_id}",
                    "tree": new_tree_sha,
                    "parents": [base_commit_sha],
                },
            )
            new_commit_resp.raise_for_status()
            new_commit_sha = str(new_commit_resp.json()["sha"])

            new_ref_resp = client.post(
                f"/repos/{target_owner}/{target_repo}/git/refs",
                json={"ref": f"refs/heads/{branch_name}", "sha": new_commit_sha},
            )
            new_ref_resp.raise_for_status()

            pr_head = (
                branch_name
                if target_owner.lower() == upstream_owner.lower()
                else f"{target_owner}:{branch_name}"
            )
            pr_resp = client.post(
                f"/repos/{upstream_owner}/{upstream_repo}/pulls",
                json={
                    "title": f"[CrowdLoRA] Submit {kind} {submission_id} ({metadata.sample_count} samples)",
                    "head": pr_head,
                    "base": default_branch,
                    "body": _build_pr_body(kind, submission_id, metadata, manifest),
                },
            )
            pr_resp.raise_for_status()
            pr_url = str(pr_resp.json()["html_url"])
            return pr_url, branch_name, asset_url, asset_sha256
    except (httpx.HTTPError, KeyError, ValueError, OSError) as exc:
        safe_msg = _scrub_secret(str(exc), token)
        raise RuntimeError(f"GitHub PR submission failed: {safe_msg}") from None


def submit_artifact(
    config: AppConfig,
    adapter_dir: Path | None = None,
    dataset_path: Path | None = None,
    bundle_dir: Path = Path("work/submissions_out"),
    dry_run: bool = False,
    assume_yes: bool = False,
    consent_path: Path | None = None,
    console: Console | None = None,
    input_fn: Callable[[str], str] | None = None,
    token_override: str | None = None,
    interactive_gh_login: bool = True,
    http_transport: httpx.BaseTransport | None = None,
) -> SubmissionResult:
    """Verify, require opt-in consent, bundle .zip, upload payload to Release, and open pointer PR."""
    if (adapter_dir is None) == (dataset_path is None):
        raise ValueError("Specify exactly one of adapter_dir or dataset_path")

    kind: Literal["adapter", "dataset"] = "adapter" if adapter_dir is not None else "dataset"
    consent_mode = "train" if kind == "adapter" else "collect_only"

    # Mandatory opt-in consent BEFORE any upload or network call
    ensure_consent(
        config=config,
        mode=consent_mode,
        assume_yes=assume_yes,
        consent_path=consent_path,
        console=console,
        input_fn=input_fn,
    )

    submission_id = _make_submission_id(kind)
    sub_category = "adapters" if kind == "adapter" else "datasets"
    repo_subpath = f"{config.repository.submissions_dir.strip('/')}/{sub_category}/{submission_id}"

    with tempfile.TemporaryDirectory() as tmp_str:
        stage_dir = Path(tmp_str) / submission_id
        if adapter_dir is not None:
            metadata = stage_adapter_submission(adapter_dir, config=config, stage_dir=stage_dir)
        else:
            assert dataset_path is not None
            metadata = stage_dataset_submission(dataset_path, config=config, stage_dir=stage_dir)

        asset_name = "adapter_model.safetensors" if kind == "adapter" else "dataset.jsonl"
        asset_sha256 = compute_file_sha256(stage_dir / asset_name)
        bundle_zip = _write_bundle_zip(stage_dir, bundle_dir / f"{submission_id}.zip")

        if dry_run:
            return SubmissionResult(
                kind=kind,
                submission_id=submission_id,
                repo_subpath=repo_subpath,
                bundle_zip=bundle_zip,
                asset_sha256=asset_sha256,
                dry_run=True,
                note="dry-run のためネットワーク送信をスキップし、検証済みZIPのみ作成しました。",
            )

        token = token_override or resolve_github_token(
            interactive_login=interactive_gh_login,
            console=console,
        )
        if not token:
            return SubmissionResult(
                kind=kind,
                submission_id=submission_id,
                repo_subpath=repo_subpath,
                bundle_zip=bundle_zip,
                asset_sha256=asset_sha256,
                pr_url=None,
                note=(
                    "GitHub 認証が未設定のため自動PR作成をスキップしました。"
                    "検証済みパッケージをローカルに保存しました。`gh auth login --web` 実行後、"
                    "`crowdlora submit` を再実行するとそのまま自動PR提出できます。"
                ),
            )

        pr_url, branch_name, asset_url, uploaded_sha = create_github_pr_via_api(
            github_repo=config.repository.github_repo,
            repo_subpath=repo_subpath,
            stage_dir=stage_dir,
            submission_id=submission_id,
            kind=kind,
            metadata=metadata,
            token=token,
            transport=http_transport,
        )
        return SubmissionResult(
            kind=kind,
            submission_id=submission_id,
            repo_subpath=repo_subpath,
            bundle_zip=bundle_zip,
            pr_url=pr_url,
            branch_name=branch_name,
            asset_url=asset_url,
            asset_sha256=uploaded_sha,
            note="Release アセットをアップロードし、軽量ポインタ PR を作成しました（Git履歴へのバイナリ追加 0B）。",
        )
