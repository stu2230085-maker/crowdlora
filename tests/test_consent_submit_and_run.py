"""Phase 3 tests: opt-in consent gate, BF16 safetensors verification, GitHub PR API, run pipeline, and Colab notebook."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import httpx
import pytest
import torch
from safetensors.torch import save_file

from crowdlora.config import AppConfig, load_config
from crowdlora.consent import (
    ConsentDeclinedError,
    ensure_consent,
    has_valid_consent,
    revoke_consent,
)
from crowdlora.hardware import HardwareInfo
from crowdlora.runner import run_participant_pipeline
from crowdlora.schema import DatasetRecord
from crowdlora.submit import submit_artifact
from crowdlora.verify import (
    SubmissionVerificationError,
    _check_bf16_finite_without_torch,
    verify_dataset_submission_dir,
    verify_submission_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_cfg() -> AppConfig:
    return load_config(REPO_ROOT / "config.yaml")


def _make_clean_jsonl(path: Path, count: int = 3) -> Path:
    records = [
        DatasetRecord(
            id=f"rec-{i}",
            lang="cpp" if i % 2 == 0 else "python",
            messages=[
                {"role": "user", "content": f"Sample coding question {i}"},
                {
                    "role": "assistant",
                    "content": f"Detailed clean solution explanation for sample {i}: " + ("std::vector<int> v; " * 5),
                },
            ],
            source_url=f"https://huggingface.co/datasets/open-r1/codeforces-cots?row={i}",
            source_name="cpp_codeforces_cots",
            license="ODC-BY-4.0",
        )
        for i in range(count)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    return path


def _make_bf16_adapter_dir(sub_dir: Path, cfg: AppConfig) -> Path:
    sub_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (cfg.lora.r, 32), dtype=torch.bfloat16
            ),
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(
                (32, cfg.lora.r), dtype=torch.bfloat16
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
    (sub_dir / "metadata.json").write_text(
        json.dumps(
            {
                "config_hash": cfg.compute_hash(),
                "base_model": cfg.base_model,
                "sample_count": 40,
                "eval_score": 25.5,
                "library_versions": {"crowdlora": "0.1.0", "python": "3.12"},
                "sources": [
                    {
                        "source_name": "cpp_codeforces_cots",
                        "license": "ODC-BY-4.0",
                        "count": 40,
                        "example_urls": ["https://huggingface.co/datasets/open-r1/codeforces-cots"],
                    }
                ],
                "licenses": ["ODC-BY-4.0"],
                "created_at": "2026-11-27T00:00:00+00:00",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return sub_dir


def test_consent_declined_blocks_all_network_and_reprompts_on_config_change(tmp_path: Path) -> None:
    cfg = _load_cfg()
    consent_file = tmp_path / "consent.json"
    dataset_file = _make_clean_jsonl(tmp_path / "clean.jsonl")

    network_called = False

    def _forbidden_transport(request: httpx.Request) -> httpx.Response:
        nonlocal network_called
        network_called = True
        return httpx.Response(500)

    # Declining consent MUST abort immediately with zero network requests and zero bundle creation
    with pytest.raises(ConsentDeclinedError):
        submit_artifact(
            config=cfg,
            dataset_path=dataset_file,
            bundle_dir=tmp_path / "bundles",
            consent_path=consent_file,
            input_fn=lambda _: "n",
            token_override="ghp_test_secret_token_do_not_leak",
            http_transport=httpx.MockTransport(_forbidden_transport),
        )
    assert not network_called
    assert not consent_file.exists()
    assert not (tmp_path / "bundles").exists()

    # Granting consent persists and satisfies matching config_hash
    assert ensure_consent(cfg, consent_path=consent_file, input_fn=lambda _: "y") is True
    assert has_valid_consent(cfg, consent_path=consent_file) is True

    # Changing config.yaml (e.g., repository or base_model) invalidates prior consent -> must re-prompt
    modified_cfg = cfg.model_copy(update={"base_model": "other/model"})
    assert has_valid_consent(modified_cfg, consent_path=consent_file) is False

    # Revoking consent clears persisted state
    assert revoke_consent(consent_path=consent_file) is True
    assert has_valid_consent(cfg, consent_path=consent_file) is False


def test_bf16_safetensors_verification_and_nan_detection_without_torch(tmp_path: Path) -> None:
    cfg = _load_cfg()
    sub_dir = _make_bf16_adapter_dir(tmp_path / "bf16_adapter", cfg)
    verified = verify_submission_dir(sub_dir, cfg)
    assert verified.tensor_count == 2

    # Explicitly exercise pure-Python BF16 NaN/Inf checker used on PyTorch-less environments
    nan_file = tmp_path / "nan_bf16.safetensors"
    bad_tensor = torch.tensor([[1.0, float("nan")]], dtype=torch.bfloat16)
    save_file({"base_model.lora_A.weight": bad_tensor}, str(nan_file))
    header_len = int.from_bytes(nan_file.read_bytes()[:8], "little")
    header = json.loads(nan_file.read_bytes()[8 : 8 + header_len].decode("utf-8"))
    with pytest.raises(SubmissionVerificationError, match="NaN or Inf"):
        _check_bf16_finite_without_torch(
            nan_file,
            8 + header_len,
            header["base_model.lora_A.weight"]["data_offsets"],
            "base_model.lora_A.weight",
        )


def test_dataset_submission_verification_rejects_unredacted_pii(tmp_path: Path) -> None:
    cfg = _load_cfg()
    stage = tmp_path / "bad_ds_sub"
    stage.mkdir()
    dirty_rec = DatasetRecord(
        id="dirty-1",
        lang="ja",
        messages=[
            {"role": "user", "content": "連絡先を教えて"},
            {"role": "assistant", "content": "担当メールは leak@example.co.jp です。" + ("説明 " * 30)},
        ],
        source_url="https://ja.wikipedia.org/wiki/Test",
        source_name="ja_wikipedia",
        license="CC-BY-SA-4.0",
    )
    (stage / "dataset.jsonl").write_text(
        json.dumps(dirty_rec.model_dump(mode="json"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (stage / "data_metadata.json").write_text(
        json.dumps(
            {
                "config_hash": cfg.compute_hash(),
                "base_model": cfg.base_model,
                "sample_count": 1,
                "library_versions": {"crowdlora": "0.1.0"},
                "sources": [{"source_name": "ja_wikipedia", "license": "CC-BY-SA-4.0", "count": 1}],
                "licenses": ["CC-BY-SA-4.0"],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SubmissionVerificationError, match="Unredacted PII"):
        verify_dataset_submission_dir(stage, cfg)


def test_submit_creates_github_pr_via_rest_api_and_never_leaks_token(tmp_path: Path) -> None:
    cfg = _load_cfg()
    adapter_dir = _make_bf16_adapter_dir(tmp_path / "valid_adapter", cfg)
    consent_file = tmp_path / "consent.json"
    secret_token = "ghp_SUPERSECRET9876543210TOKENVALUE"

    calls: list[tuple[str, str]] = []
    uploaded_paths: list[str] = []
    uploaded_release_assets: list[tuple[str, int]] = []

    def _mock_github(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        calls.append((request.method, path))
        assert request.headers.get("Authorization") == f"Bearer {secret_token}"

        if request.method == "GET" and path == "/user":
            return httpx.Response(200, json={"login": "contributor-alice"})
        if request.method == "GET" and path == "/repos/stu2230085-maker/crowdlora":
            return httpx.Response(200, json={"default_branch": "main"})
        if request.method == "POST" and path == "/repos/stu2230085-maker/crowdlora/forks":
            return httpx.Response(
                202,
                json={"name": "crowdlora", "owner": {"login": "contributor-alice"}},
            )
        if request.method == "POST" and path.endswith("/merge-upstream"):
            return httpx.Response(200, json={"message": "ok"})
        if request.method == "POST" and path == "/repos/contributor-alice/crowdlora/releases":
            body = json.loads(request.content.decode("utf-8"))
            tag = body["tag_name"]
            return httpx.Response(
                201,
                json={
                    "id": 777,
                    "tag_name": tag,
                    "upload_url": "https://uploads.github.com/repos/contributor-alice/crowdlora/releases/777/assets{?name,label}",
                },
            )
        if request.method == "POST" and path == "/repos/contributor-alice/crowdlora/releases/777/assets":
            asset_name = request.url.params.get("name", "")
            uploaded_release_assets.append((asset_name, len(request.content)))
            return httpx.Response(
                201,
                json={
                    "browser_download_url": (
                        f"https://github.com/contributor-alice/crowdlora/releases/download/sub-test/{asset_name}"
                    )
                },
            )
        if request.method == "GET" and path == "/repos/contributor-alice/crowdlora/git/ref/heads/main":
            return httpx.Response(200, json={"object": {"sha": "base_commit_sha_111"}})
        if request.method == "GET" and path == "/repos/contributor-alice/crowdlora/git/commits/base_commit_sha_111":
            return httpx.Response(200, json={"tree": {"sha": "base_tree_sha_222"}})
        if request.method == "POST" and path == "/repos/contributor-alice/crowdlora/git/blobs":
            return httpx.Response(201, json={"sha": f"blob_{len(calls)}"})
        if request.method == "POST" and path == "/repos/contributor-alice/crowdlora/git/trees":
            body = json.loads(request.content.decode("utf-8"))
            uploaded_paths.extend(e["path"] for e in body["tree"])
            return httpx.Response(201, json={"sha": "new_tree_sha_333"})
        if request.method == "POST" and path == "/repos/contributor-alice/crowdlora/git/commits":
            return httpx.Response(201, json={"sha": "new_commit_sha_444"})
        if request.method == "POST" and path == "/repos/contributor-alice/crowdlora/git/refs":
            return httpx.Response(201, json={"ref": "refs/heads/crowdlora/test"})
        if request.method == "POST" and path == "/repos/stu2230085-maker/crowdlora/pulls":
            body = json.loads(request.content.decode("utf-8"))
            assert secret_token not in body["body"]
            assert cfg.compute_hash() in body["body"]
            assert "releases/download" in body["body"]
            return httpx.Response(
                201,
                json={"html_url": "https://github.com/stu2230085-maker/crowdlora/pull/42"},
            )
        return httpx.Response(404, json={"message": f"Unexpected {request.method} {path}"})

    result = submit_artifact(
        config=cfg,
        adapter_dir=adapter_dir,
        bundle_dir=tmp_path / "bundles",
        consent_path=consent_file,
        input_fn=lambda _: "y",
        token_override=secret_token,
        http_transport=httpx.MockTransport(_mock_github),
    )

    assert result.kind == "adapter"
    assert result.pr_url == "https://github.com/stu2230085-maker/crowdlora/pull/42"
    assert result.asset_url == (
        "https://github.com/contributor-alice/crowdlora/releases/download/sub-test/adapter_model.safetensors"
    )
    assert result.asset_sha256 is not None and result.asset_sha256.startswith("sha256:")
    assert result.bundle_zip.is_file()
    with zipfile.ZipFile(result.bundle_zip) as zf:
        assert set(zf.namelist()) == {
            "adapter_model.safetensors",
            "adapter_config.json",
            "metadata.json",
        }
    # Binary safetensors MUST go to GitHub Release asset, NEVER to Git tree blobs!
    assert len(uploaded_release_assets) == 1
    assert uploaded_release_assets[0][0] == "adapter_model.safetensors"
    assert sorted(Path(p).name for p in uploaded_paths) == [
        "adapter_config.json",
        "manifest.json",
        "metadata.json",
    ]
    assert all(p.startswith("submissions/adapters/") for p in uploaded_paths)
    assert secret_token not in consent_file.read_text(encoding="utf-8")


def test_run_pipeline_gpu_less_mode_collects_and_submits_dataset_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _load_cfg()
    work_dir = tmp_path / "run_work"
    consent_file = tmp_path / "consent.json"

    def _fake_collect(
        config: AppConfig,
        output_path: Path,
        total_samples: int = 60,
        seed: int | None = None,
    ) -> tuple[int, int, dict[str, int]]:
        _make_clean_jsonl(output_path, count=4)
        return 4, 12345, {"cpp_codeforces_cots": 4}

    monkeypatch.setattr("crowdlora.runner.collect_dataset", _fake_collect)

    no_gpu_hw = HardwareInfo(
        has_cuda_gpu=False,
        gpu_name=None,
        vram_mb=None,
        torch_cuda_ready=False,
        recommended_mode="collect_only",
        reason="No GPU in test",
    )

    res = run_participant_pipeline(
        config=cfg,
        work_dir=work_dir,
        samples=4,
        dry_run=True,
        consent_path=consent_file,
        input_fn=lambda _: "y",
        hardware_override=no_gpu_hw,
    )
    assert res.mode == "collect_only"
    assert res.adapter_dir is None
    assert res.submission is not None
    assert res.submission.kind == "dataset"
    assert res.submission.bundle_zip.is_file()
    with zipfile.ZipFile(res.submission.bundle_zip) as zf:
        assert set(zf.namelist()) == {"dataset.jsonl", "data_metadata.json"}


def test_colab_notebook_has_single_code_cell_and_valid_json() -> None:
    import ast

    nb_path = REPO_ROOT / "notebooks" / "crowdlora_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 1
    src = "".join(code_cells[0]["source"])
    # Must be syntactically valid Python
    ast.parse(src)
    assert "crowdlora" in src
    assert '"uv", "sync", "--frozen"' in src
    assert 'USE_GOOGLE_DRIVE = False' in src
    assert "input(" in src
    assert "ghp_" not in src and "hf_" not in src
