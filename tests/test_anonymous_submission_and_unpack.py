"""Tests for zero-account anonymous Google Drive (GAS) submission and safe ZIP inbox unpacking."""

from __future__ import annotations

import json
import pickle
import zipfile
from pathlib import Path

import httpx
import pytest
import torch
from rich.console import Console
from safetensors.torch import save_file
from typer.testing import CliRunner

from crowdlora.cli import app
from crowdlora.config import AppConfig, load_config
from crowdlora.consent import render_consent_disclosure
from crowdlora.rounds import unpack_submission_zips
from crowdlora.schema import DatasetRecord, DataSourceSummary, SubmissionMetadata
from crowdlora.submit import (
    SubmissionUploadError,
    submit_artifact,
    upload_bundle_anonymously,
    validate_anonymous_endpoint_url,
    validate_drive_resumable_upload_url,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_GAS_URL = "https://script.google.com/macros/s/AKfycbTestDeployment123/exec"
VALID_DRIVE_SESSION = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=sess_xyz789"


def _make_adapter_dir(sub_dir: Path, cfg: AppConfig) -> Path:
    sub_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (cfg.lora.r, 16), dtype=torch.bfloat16
            ),
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(
                (16, cfg.lora.r), dtype=torch.bfloat16
            ),
        },
        str(sub_dir / "adapter_model.safetensors"),
    )
    (sub_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "base_model_name_or_path": cfg.base_model,
                "r": cfg.lora.r,
                "lora_alpha": cfg.lora.lora_alpha,
                "target_modules": list(cfg.lora.target_modules),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    meta = SubmissionMetadata(
        config_hash=cfg.compute_hash(),
        base_model=cfg.base_model,
        sample_count=45,
        eval_score=24.2,
        library_versions={"crowdlora": "0.1.0"},
        sources=[DataSourceSummary(source_name="cpp_codeforces_cots", license="CC-BY-4.0", count=45)],
        licenses=["CC-BY-4.0"],
    )
    (sub_dir / "metadata.json").write_text(
        json.dumps(meta.model_dump(mode="json"), indent=2), encoding="utf-8"
    )
    return sub_dir


def _make_dataset_zip(zip_path: Path, cfg: AppConfig, pii: bool = False) -> Path:
    content = (
        "お問い合わせメール leak@example.com までどうぞ。" * 4
        if pii
        else "RAII manages C++ resource lifetimes automatically across scopes cleanly. " * 3
    )
    rec = DatasetRecord(
        id="ds-1",
        lang="cpp",
        messages=[
            {"role": "user", "content": "Explain RAII"},
            {"role": "assistant", "content": content},
        ],
        source_url="https://huggingface.co/datasets/open-r1/codeforces-cots",
        source_name="cpp_codeforces_cots",
        license="CC-BY-4.0",
    )
    meta = SubmissionMetadata(
        config_hash=cfg.compute_hash(),
        base_model=cfg.base_model,
        sample_count=1,
        library_versions={"crowdlora": "0.1.0"},
        sources=[DataSourceSummary(source_name="cpp_codeforces_cots", license="CC-BY-4.0", count=1)],
        licenses=["CC-BY-4.0"],
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("dataset.jsonl", json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")
        zf.writestr("data_metadata.json", json.dumps(meta.model_dump(mode="json"), indent=2))
    return zip_path


@pytest.mark.parametrize(
    "good_url",
    [
        VALID_GAS_URL,
        "https://script.google.com/a/macros/university.ac.jp/s/AKfycbWorkspace99/exec",
    ],
)
def test_accepts_valid_gas_endpoint_urls(good_url: str) -> None:
    assert validate_anonymous_endpoint_url(good_url) == good_url


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://script.google.com/macros/s/AKfycb123/exec",
        "https://evil.example.com/macros/s/AKfycb123/exec",
        "https://script.google.com/macros/s/AKfycb123/exec?token=leak",
        "https://script.google.com/macros/s/../other/exec",
        "https://script.google.com/macros/s/AKfycb123/dev",
    ],
)
def test_rejects_invalid_gas_endpoint_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_anonymous_endpoint_url(bad_url)


@pytest.mark.parametrize(
    "bad_drive_url",
    [
        "http://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=1",
        "https://169.254.169.254/upload/drive/v3/files?uploadType=resumable&upload_id=1",
        "https://evil.example.com/upload/drive/v3/files?uploadType=resumable&upload_id=1",
        "https://www.googleapis.com/drive/v3/files?uploadType=resumable&upload_id=1",
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=media&upload_id=1",
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable",
    ],
)
def test_rejects_unsafe_drive_resumable_urls(bad_drive_url: str) -> None:
    with pytest.raises(ValueError):
        validate_drive_resumable_upload_url(bad_drive_url)


def test_anonymous_gas_chunked_upload_follows_redirect_and_blocks_ssrf(tmp_path: Path) -> None:
    payload_zip = tmp_path / "adp_20261128T000000Z_deadbeef.zip"
    raw_bytes = b"PK\x03\x04" + (b"0123456789abcdef" * 400)
    payload_zip.write_bytes(raw_bytes)

    meta = SubmissionMetadata(
        config_hash="sha256:" + "a" * 64,
        base_model="test/model",
        sample_count=10,
        eval_score=20.0,
        library_versions={"crowdlora": "0.1.0"},
        sources=[DataSourceSummary(source_name="s", license="CC-BY-4.0", count=10)],
        licenses=["CC-BY-4.0"],
    )

    received_chunks = bytearray()
    seen_ranges: list[str] = []

    def _mock_gas_and_drive(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.host == "script.google.com":
            body = json.loads(request.content.decode("utf-8"))
            assert body["action"] == "init_upload"
            assert body["size_bytes"] == len(raw_bytes)
            assert body["bundle_sha256"].startswith("sha256:")
            # GAS Web Apps respond to POST with HTTP 302 -> script.googleusercontent.com
            return httpx.Response(
                302,
                headers={"Location": "https://script.googleusercontent.com/macros/echo?key=test1"},
            )
        if request.method == "GET" and request.url.host == "script.googleusercontent.com":
            return httpx.Response(
                200,
                json={"ok": True, "submission_id": "adp_20261128T000000Z_deadbeef", "upload_url": VALID_DRIVE_SESSION},
            )
        if request.method == "PUT" and request.url.host == "www.googleapis.com":
            seen_ranges.append(request.headers["Content-Range"])
            received_chunks.extend(request.content)
            if len(received_chunks) < len(raw_bytes):
                return httpx.Response(308)
            return httpx.Response(200, json={"id": "gdrive_file_42", "name": payload_zip.name})
        return httpx.Response(404)

    receipt_id, sha = upload_bundle_anonymously(
        endpoint_url=VALID_GAS_URL,
        bundle_zip=payload_zip,
        submission_id="adp_20261128T000000Z_deadbeef",
        kind="adapter",
        metadata=meta,
        transport=httpx.MockTransport(_mock_gas_and_drive),
        chunk_bytes=2048,
    )
    assert receipt_id == "gdrive_file_42"
    assert sha.startswith("sha256:")
    assert bytes(received_chunks) == raw_bytes
    assert len(seen_ranges) >= 3

    # SSRF guard: malicious redirect from GAS MUST be blocked
    def _evil_gas_redirect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://evil.example.com/steal"})

    with pytest.raises(RuntimeError, match="Disallowed GAS redirect target"):
        upload_bundle_anonymously(
            endpoint_url=VALID_GAS_URL,
            bundle_zip=payload_zip,
            submission_id="adp_20261128T000000Z_deadbeef",
            kind="adapter",
            metadata=meta,
            transport=httpx.MockTransport(_evil_gas_redirect),
        )

    # SSRF guard: malicious upload_url returned in JSON MUST be blocked
    def _evil_upload_url(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True, "upload_url": "https://evil.example.com/upload"})

    with pytest.raises(RuntimeError, match="SSRF guard"):
        upload_bundle_anonymously(
            endpoint_url=VALID_GAS_URL,
            bundle_zip=payload_zip,
            submission_id="adp_20261128T000000Z_deadbeef",
            kind="adapter",
            metadata=meta,
            transport=httpx.MockTransport(_evil_upload_url),
        )


def test_submit_artifact_auto_routes_to_anonymous_drive_without_github_account(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_cfg = load_config(REPO_ROOT / "config.yaml")
    cfg = base_cfg.model_copy(
        update={
            "repository": base_cfg.repository.model_copy(update={"anonymous_submit_url": VALID_GAS_URL})
        }
    )

    # Consent panel must clearly disclose the anonymous Drive destination
    rec_console = Console(record=True, width=140)
    render_consent_disclosure(cfg, mode="train", console=rec_console)
    rendered = rec_console.export_text()
    assert "アカウント不要・匿名提出" in rendered
    assert VALID_GAS_URL in rendered

    adapter_dir = _make_adapter_dir(tmp_path / "adapter", cfg)
    consent_file = tmp_path / "consent.json"

    # Simulate participant with ZERO GitHub credentials (interactive login must NOT be called)
    def _no_gh_token(interactive_login: bool = True, console: object = None) -> None:
        assert interactive_login is False, "Should not launch interactive GitHub login when anonymous URL is configured"

    monkeypatch.setattr("crowdlora.submit.resolve_github_token", _no_gh_token)

    uploaded_zip_bytes = bytearray()

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        if request.url.host == "script.google.com":
            return httpx.Response(200, json={"ok": True, "upload_url": VALID_DRIVE_SESSION})
        if request.url.host == "www.googleapis.com":
            uploaded_zip_bytes.extend(request.content)
            return httpx.Response(200, json={"id": "gdrive_file_99"})
        raise AssertionError(f"Unexpected request to {request.url}")

    result = submit_artifact(
        config=cfg,
        adapter_dir=adapter_dir,
        bundle_dir=tmp_path / "bundles",
        via="auto",
        consent_path=consent_file,
        input_fn=lambda _: "y",
        http_transport=httpx.MockTransport(_mock_transport),
    )
    assert result.transport == "anonymous"
    assert result.receipt_id == "gdrive_file_99"
    assert result.pr_url is None
    assert bytes(uploaded_zip_bytes) == result.bundle_zip.read_bytes()


def test_unpack_submission_zips_verifies_valid_and_quarantines_malicious_archives(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "config.yaml")
    inbox = tmp_path / "drive_inbox"
    inbox.mkdir()

    # 1. Valid adapter ZIP
    good_adp_dir = _make_adapter_dir(tmp_path / "good_adp_src", cfg)
    good_adp_zip = inbox / "adp_20261128T010101Z_11111111.zip"
    with zipfile.ZipFile(good_adp_zip, "w") as zf:
        for f in good_adp_dir.iterdir():
            zf.write(f, arcname=f.name)

    # 2. Valid dataset ZIP
    good_ds_zip = _make_dataset_zip(inbox / "ds_20261128T010102Z_22222222.zip", cfg, pii=False)
    assert good_ds_zip.is_file()

    # 3. Malicious Zip Slip archive
    zip_slip = inbox / "evil_zipslip.zip"
    with zipfile.ZipFile(zip_slip, "w") as zf:
        zf.writestr("../../escaped.txt", "pwned")

    # 4. Disguised pickle adapter ZIP
    disguised_zip = inbox / "adp_20261128T010103Z_33333333.zip"
    with zipfile.ZipFile(disguised_zip, "w") as zf:
        zf.writestr("adapter_model.safetensors", pickle.dumps({"evil": 1}))
        zf.write(good_adp_dir / "adapter_config.json", arcname="adapter_config.json")
        zf.write(good_adp_dir / "metadata.json", arcname="metadata.json")

    # 5. Wrong config_hash adapter ZIP
    wrong_hash_zip = inbox / "adp_20261128T010104Z_44444444.zip"
    bad_meta = json.loads((good_adp_dir / "metadata.json").read_text(encoding="utf-8"))
    bad_meta["config_hash"] = "sha256:" + "0" * 64
    with zipfile.ZipFile(wrong_hash_zip, "w") as zf:
        zf.write(good_adp_dir / "adapter_model.safetensors", arcname="adapter_model.safetensors")
        zf.write(good_adp_dir / "adapter_config.json", arcname="adapter_config.json")
        zf.writestr("metadata.json", json.dumps(bad_meta))

    # 6. Unredacted PII dataset ZIP
    _make_dataset_zip(inbox / "ds_20261128T010105Z_55555555.zip", cfg, pii=True)

    out_dir = tmp_path / "unpacked"
    report = unpack_submission_zips(cfg, inbox, out_dir)
    assert [p.name for p in report.accepted_adapters] == ["adp_20261128T010101Z_11111111"]
    assert [p.name for p in report.accepted_datasets] == ["ds_20261128T010102Z_22222222"]
    assert len(report.rejected) == 4
    rejected_names = {zp.name for zp, _ in report.rejected}
    assert rejected_names == {
        "evil_zipslip.zip",
        "adp_20261128T010103Z_33333333.zip",
        "adp_20261128T010104Z_44444444.zip",
        "ds_20261128T010105Z_55555555.zip",
    }
    assert not (tmp_path / "escaped.txt").exists()


def test_gas_receiver_files_present_and_well_formed() -> None:
    gas_dir = REPO_ROOT / "docs" / "gas_receiver"
    manifest = json.loads((gas_dir / "appsscript.json").read_text(encoding="utf-8"))
    assert manifest["webapp"]["access"] == "ANYONE_ANONYMOUS"
    assert "https://www.googleapis.com/auth/drive" in manifest["oauthScopes"]
    assert "https://www.googleapis.com/auth/script.external_request" in manifest["oauthScopes"]

    code_gs = (gas_dir / "Code.gs").read_text(encoding="utf-8")
    assert "SUBMISSION_ID_RE" in code_gs
    assert "LockService.getScriptLock()" in code_gs
    assert "uploadType=resumable" in code_gs
    assert (gas_dir / "README.md").is_file()


def _make_dummy_metadata(sample_count: int = 1) -> SubmissionMetadata:
    return SubmissionMetadata(
        config_hash="0" * 64,
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        sample_count=sample_count,
        library_versions={"torch": "2.6.0"},
        sources=[
            DataSourceSummary(
                source_name="wikipedia_ja",
                license="CC-BY-4.0",
                count=sample_count,
                example_urls=["https://ja.wikipedia.org/wiki/Python"],
            )
        ],
        licenses=["CC-BY-4.0"],
    )


def _write_valid_dataset_jsonl(path: Path) -> None:
    record = DatasetRecord(
        id="rec-gas-test-001",
        lang="ja",
        messages=[
            {
                "role": "user",
                "content": "日本語の自然言語処理における形態素解析の役割について簡潔に説明してください。",
            },
            {
                "role": "assistant",
                "content": "形態素解析は、日本語の文を単語などの最小の意味単位（形態素）に分割し、品詞や活用形を特定する重要な前処理技術です。",
            },
        ],
        source_url="https://ja.wikipedia.org/wiki/形態素解析",
        source_name="wikipedia_ja",
        license="CC-BY-4.0",
    )
    path.write_text(json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n", encoding="utf-8")


def test_upload_bundle_anonymously_reports_google_login_redirect(tmp_path: Path) -> None:
    bundle_zip = tmp_path / "bundle.zip"
    bundle_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    transport = httpx.MockTransport(
        lambda _request: httpx.Response(
            302,
            headers={
                "Location": "https://accounts.google.com/ServiceLogin?service=wise&continue=https://script.google.com/"
            },
        )
    )

    with pytest.raises(RuntimeError) as exc_info:
        upload_bundle_anonymously(
            endpoint_url="https://script.google.com/macros/s/test-deploy-id/exec",
            bundle_zip=bundle_zip,
            submission_id="sub-login-redirect",
            kind="dataset",
            metadata=_make_dummy_metadata(),
            transport=transport,
        )

    msg = str(exc_info.value)
    assert "Disallowed GAS redirect target" in msg
    assert "accounts.google.com" in msg
    assert "Google Sign-In required" in msg
    assert "Anyone" in msg
    assert "全員" in msg
    assert "@gmail.com" in msg


def test_upload_bundle_anonymously_reports_non_json_html_error(tmp_path: Path) -> None:
    bundle_zip = tmp_path / "bundle.zip"
    bundle_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    transport = httpx.MockTransport(
        lambda _request: httpx.Response(
            404,
            headers={"Content-Type": "text/html; charset=utf-8"},
            text="<!doctype html><html><title>Page Not Found</title><body>Sorry, unable to open the file at this time.</body></html>",
        )
    )

    with pytest.raises(RuntimeError) as exc_info:
        upload_bundle_anonymously(
            endpoint_url="https://script.google.com/macros/s/test-deploy-id/exec",
            bundle_zip=bundle_zip,
            submission_id="sub-html-error",
            kind="dataset",
            metadata=_make_dummy_metadata(),
            transport=transport,
        )

    msg = str(exc_info.value)
    assert "non-JSON response (HTML/Drive error)" in msg
    assert "全員" in msg


def test_submit_artifact_wraps_upload_error_preserving_backup_zip(tmp_path: Path) -> None:
    config = load_config(REPO_ROOT / "config.yaml")
    dataset_path = tmp_path / "cleaned.jsonl"
    _write_valid_dataset_jsonl(dataset_path)

    transport = httpx.MockTransport(
        lambda _request: httpx.Response(
            302,
            headers={"Location": "https://accounts.google.com/ServiceLogin"},
        )
    )

    bundle_dir = tmp_path / "submissions_out"
    consent_path = tmp_path / "consent.json"

    with pytest.raises(SubmissionUploadError) as exc_info:
        submit_artifact(
            config=config,
            dataset_path=dataset_path,
            bundle_dir=bundle_dir,
            assume_yes=True,
            via="anonymous",
            anonymous_url_override="https://script.google.com/macros/s/test-deploy-id/exec",
            consent_path=consent_path,
            http_transport=transport,
        )

    err = exc_info.value
    assert err.bundle_zip is not None
    assert err.bundle_zip.is_file()
    assert err.bundle_zip.parent == bundle_dir
    assert "accounts.google.com" in str(err)


def test_cli_submit_prints_backup_zip_on_upload_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_path = tmp_path / "cleaned.jsonl"
    _write_valid_dataset_jsonl(dataset_path)
    backup_zip = tmp_path / "sub-cli-backup.zip"
    backup_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    def _raise_upload_error(**_kwargs: object) -> object:
        raise SubmissionUploadError(
            "Anonymous Google Drive submission failed: login required",
            bundle_zip=backup_zip,
        )

    monkeypatch.setattr("crowdlora.cli.submit_artifact", _raise_upload_error)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "submit",
            "--dataset",
            str(dataset_path),
            "--config",
            str(REPO_ROOT / "config.yaml"),
            "--bundle-dir",
            str(tmp_path / "out"),
            "--via",
            "anonymous",
            "--yes",
        ],
    )

    normalized = "".join(result.output.splitlines())
    assert result.exit_code == 1
    assert "検証済みローカルバックアップZIP:" in normalized
    assert str(backup_zip) in normalized


def test_safe_extract_zip_blocks_symlinks_and_header_spoofed_zip_bombs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from crowdlora.remote import _ZIP_MAX_ENTRIES, safe_extract_zip

    # 1. Symlink entry in ZIP archive must be rejected
    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zinfo = zipfile.ZipInfo("link_to_etc")
        zinfo.create_system = 3
        zinfo.external_attr = 0o120777 << 16
        zf.writestr(zinfo, "/etc/passwd")

    with pytest.raises(ValueError, match="Symlink entries are forbidden"):
        safe_extract_zip(sym_zip, tmp_path / "out_sym", max_total_bytes=1024 * 1024)

    # 2. Entry-count flood must be rejected
    flood_zip = tmp_path / "flood.zip"
    with zipfile.ZipFile(flood_zip, "w") as zf:
        for i in range(_ZIP_MAX_ENTRIES + 1):
            zf.writestr(f"f_{i}.txt", b"x")

    with pytest.raises(ValueError, match="too many entries"):
        safe_extract_zip(flood_zip, tmp_path / "out_flood", max_total_bytes=1024 * 1024)

    # 3. Normal compressed ZIP exceeding max_total_bytes must be rejected cleanly
    big_zip = tmp_path / "big.zip"
    with zipfile.ZipFile(big_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("payload.bin", b"A" * 4096)

    out_big = tmp_path / "out_big"
    with pytest.raises(ValueError, match="exceeds limit"):
        safe_extract_zip(big_zip, out_big, max_total_bytes=1024)
    assert not (out_big / "payload.bin").exists()

    # 4. Header-spoofed ZIP (claimed file_size=10 vs real 4096 payload) raises BadZipFile and leaves no partial file
    orig_infolist = zipfile.ZipFile.infolist

    def _spoofed_infolist(self: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
        infos = orig_infolist(self)
        for info in infos:
            info.file_size = 10
        return infos

    monkeypatch.setattr(zipfile.ZipFile, "infolist", _spoofed_infolist)
    out_spoof = tmp_path / "out_spoof"
    with pytest.raises(zipfile.BadZipFile):
        safe_extract_zip(big_zip, out_spoof, max_total_bytes=1024)
    assert not (out_spoof / "payload.bin").exists()
