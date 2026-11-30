"""Secure GitHub Release asset URL validation, streaming download, SHA-256 check, and pointer materialization."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import httpx

from crowdlora.schema import ReleaseAssetManifest

_RELEASE_PATH_RE = re.compile(
    r"^/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)/releases/download/"
    r"(?P<tag>[A-Za-z0-9_.-]+)/(?P<filename>[A-Za-z0-9_.-]+)$"
)

_ALLOWED_REDIRECT_SUFFIXES = (
    "github.com",
    ".githubusercontent.com",
)


def compute_file_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def validate_github_release_url(
    url: str,
    expected_owner: str | None = None,
) -> tuple[str, str, str, str]:
    """Ensure URL strictly points to a GitHub Releases download endpoint (blocks SSRF / arbitrary hosts)."""
    parsed = urlparse(url.strip())
    if parsed.scheme != "https":
        raise ValueError(f"Release asset URL must use https://, got: {url!r}")
    if parsed.netloc.lower() != "github.com":
        raise ValueError(
            f"Release asset URL host must be github.com (no external hosts allowed), got: {parsed.netloc!r}"
        )
    if parsed.query or parsed.fragment or ".." in parsed.path:
        raise ValueError(f"Release asset URL contains disallowed query/fragment/traversal: {url!r}")

    match = _RELEASE_PATH_RE.match(parsed.path)
    if not match:
        raise ValueError(
            f"Release asset URL must match https://github.com/<owner>/<repo>/releases/download/<tag>/<file>, got: {url!r}"
        )

    owner = match.group("owner")
    repo = match.group("repo")
    tag = match.group("tag")
    filename = match.group("filename")

    if expected_owner is not None and owner.lower() != expected_owner.lower():
        raise ValueError(
            f"Release asset owner '{owner}' does not match expected owner '{expected_owner}'"
        )

    return owner, repo, tag, filename


def _is_allowed_redirect_host(host: str) -> bool:
    lowered = host.lower()
    for suffix in _ALLOWED_REDIRECT_SUFFIXES:
        if suffix.startswith("."):
            if lowered.endswith(suffix):
                return True
        elif lowered == suffix:
            return True
    return False


def download_verified_release_asset(
    url: str,
    expected_sha256: str,
    dest_path: Path,
    max_bytes: int,
    expected_owner: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    """Stream-download a GitHub Release asset with host allowlist, size cap, and strict SHA-256 verification."""
    validate_github_release_url(url, expected_owner=expected_owner)

    # Reuse verified local cache if digest already matches
    if dest_path.is_file() and compute_file_sha256(dest_path) == expected_sha256:
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    headers = {"User-Agent": "CrowdLoRA/0.1"}
    current_url = url.strip()

    try:
        with httpx.Client(
            headers=headers,
            timeout=120.0,
            follow_redirects=False,
            transport=transport,
        ) as client:
            for _ in range(5):
                with client.stream("GET", current_url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("Location", "").strip()
                        if not loc:
                            raise ValueError("Empty redirect Location from GitHub Releases")
                        loc_parsed = urlparse(loc)
                        if loc_parsed.scheme != "https" or not _is_allowed_redirect_host(loc_parsed.netloc):
                            raise ValueError(
                                f"Disallowed redirect target from release URL: {loc_parsed.scheme}://{loc_parsed.netloc}"
                            )
                        current_url = loc
                        continue

                    resp.raise_for_status()
                    content_len = resp.headers.get("Content-Length")
                    if content_len and content_len.isdigit() and int(content_len) > max_bytes:
                        raise ValueError(
                            f"Remote asset size ({content_len} bytes) exceeds limit ({max_bytes} bytes)"
                        )

                    hasher = hashlib.sha256()
                    total = 0
                    with tmp_path.open("wb") as fout:
                        for chunk in resp.iter_bytes(chunk_size=262144):
                            total += len(chunk)
                            if total > max_bytes:
                                raise ValueError(
                                    f"Downloaded stream exceeded max allowed size ({max_bytes} bytes)"
                                )
                            hasher.update(chunk)
                            fout.write(chunk)

                    actual_sha = f"sha256:{hasher.hexdigest()}"
                    if actual_sha != expected_sha256:
                        raise ValueError(
                            f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual_sha}"
                        )
                    shutil.move(str(tmp_path), str(dest_path))
                    return dest_path

            raise ValueError(f"Too many redirects downloading release asset: {url}")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def is_pointer_submission_dir(submission_dir: Path) -> bool:
    return (submission_dir / "manifest.json").is_file()


def default_asset_cache_dir() -> Path:
    return Path("work") / "cache" / "release_assets"


def materialize_pointer_submission(
    submission_dir: Path,
    max_bytes: int,
    cache_dir: Path | None = None,
    expected_owner: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> tuple[Path, ReleaseAssetManifest]:
    """Download & SHA-256-verify the Release asset referenced by manifest.json into a clean directory."""
    manifest_path = submission_dir / "manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = ReleaseAssetManifest.model_validate(raw)

    if manifest.asset_size_bytes > max_bytes:
        raise ValueError(
            f"manifest.json declares asset_size_bytes={manifest.asset_size_bytes} > limit {max_bytes}"
        )

    cache_root = cache_dir or default_asset_cache_dir()
    mat_dir = cache_root / manifest.submission_id
    mat_dir.mkdir(parents=True, exist_ok=True)

    # Copy companion metadata JSON files (never copy manifest.json into strict materialized dir)
    companion_names = (
        ("adapter_config.json", "metadata.json")
        if manifest.kind == "adapter"
        else ("data_metadata.json",)
    )
    for fname in companion_names:
        src_file = submission_dir / fname
        if src_file.is_file():
            shutil.copy2(src_file, mat_dir / fname)

    asset_dest = mat_dir / manifest.asset_filename
    download_verified_release_asset(
        url=manifest.asset_url,
        expected_sha256=manifest.asset_sha256,
        dest_path=asset_dest,
        max_bytes=max_bytes,
        expected_owner=expected_owner,
        transport=transport,
    )

    # Verify exact downloaded byte size matches manifest declaration
    actual_size = asset_dest.stat().st_size
    if actual_size != manifest.asset_size_bytes:
        asset_dest.unlink(missing_ok=True)
        raise ValueError(
            f"Asset byte size mismatch: manifest declares {manifest.asset_size_bytes}, downloaded {actual_size}"
        )

    return mat_dir, manifest


_ZIP_MAX_ENTRIES = 64


def safe_extract_zip(zip_path: Path, dest_dir: Path, max_total_bytes: int) -> Path:
    """Safely extract a zip file preventing Zip Slip traversal, symlinks, and header-spoofed zip bombs."""
    import stat
    import zipfile

    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_dest = dest_dir.resolve()
    total_extracted = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > _ZIP_MAX_ENTRIES:
            raise ValueError(f"Archive contains too many entries ({len(infos)} > {_ZIP_MAX_ENTRIES})")
        for info in infos:
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symlink entries are forbidden in archives: {info.filename!r}")
            if info.is_dir():
                continue
            member_path = (resolved_dest / info.filename).resolve()
            if not member_path.is_relative_to(resolved_dest):
                raise ValueError(f"Zip Slip traversal blocked for archive entry: {info.filename!r}")
            if info.file_size > max_total_bytes or total_extracted + info.file_size > max_total_bytes:
                raise ValueError(f"Archive uncompressed size exceeds limit ({max_total_bytes} bytes)")
            member_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with zf.open(info, "r") as src, member_path.open("wb") as dst:
                    while chunk := src.read(65536):
                        total_extracted += len(chunk)
                        if total_extracted > max_total_bytes:
                            raise ValueError(
                                f"Archive decompressed stream exceeded limit ({max_total_bytes} bytes)"
                            )
                        dst.write(chunk)
            except Exception:
                member_path.unlink(missing_ok=True)
                raise

    return dest_dir


def create_temp_cache_dir(prefix: str = "crowdlora_mat_") -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))
