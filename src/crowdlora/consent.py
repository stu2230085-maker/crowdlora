"""Mandatory opt-in consent flow before any data collection or network submission."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from crowdlora.config import AppConfig
from crowdlora.schema import utc_now_iso

CONSENT_SCHEMA_VERSION = 1


class ConsentDeclinedError(RuntimeError):
    """Raised when the user does not grant opt-in consent."""


class ConsentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = CONSENT_SCHEMA_VERSION
    accepted: bool
    config_hash: str
    github_repo: str
    sources: list[str]
    accepted_at: str


def default_consent_path() -> Path:
    override = os.environ.get("CROWDLORA_CONSENT_FILE")
    if override:
        return Path(override)
    return Path.home() / ".crowdlora" / "consent.json"


def load_consent(consent_path: Path | None = None) -> ConsentRecord | None:
    path = consent_path or default_consent_path()
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return ConsentRecord.model_validate(raw)
    except (json.JSONDecodeError, OSError, ValueError):
        return None


def has_valid_consent(config: AppConfig, consent_path: Path | None = None) -> bool:
    rec = load_consent(consent_path)
    if rec is None or not rec.accepted:
        return False
    return (
        rec.schema_version == CONSENT_SCHEMA_VERSION
        and rec.config_hash == config.compute_hash()
        and rec.github_repo == config.repository.github_repo
    )


def save_consent(config: AppConfig, consent_path: Path | None = None) -> Path:
    path = consent_path or default_consent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = ConsentRecord(
        accepted=True,
        config_hash=config.compute_hash(),
        github_repo=config.repository.github_repo,
        sources=[f"{s.name} ({s.license})" for s in config.sources],
        accepted_at=utc_now_iso(),
    )
    path.write_text(
        json.dumps(record.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def revoke_consent(consent_path: Path | None = None) -> bool:
    path = consent_path or default_consent_path()
    if path.is_file():
        path.unlink()
        return True
    return False


def render_consent_disclosure(
    config: AppConfig,
    mode: str,
    console: Console | None = None,
) -> None:
    """Display exact transparent disclosure of what is collected, never collected, and uploaded."""
    out = console or Console()

    src_table = Table(
        title="1. 収集する公開教材（HFカード記載ライセンス・robots.txt遵守 / 詳細: docs/licensing.md）",
        expand=True,
    )
    src_table.add_column("収集元", style="cyan")
    src_table.add_column("分野", style="magenta")
    src_table.add_column("ライセンス", style="green")
    src_table.add_column("取得先", overflow="fold")
    for src in config.sources:
        origin = src.source_url_template or src.rest_base_url or src.dataset or ""
        src_table.add_row(src.name, src.lang, src.license, origin)

    anon_url = (
        os.environ.get("CROWDLORA_SUBMIT_URL", "").strip()
        or config.repository.anonymous_submit_url
    )
    if anon_url:
        dest_desc = (
            f"  - 送信先（アカウント不要・匿名提出）: メンテナ管理の Google Drive 受付窓口 (`{anon_url}`)\n"
            f"    ※ GitHub 認証済みの場合は `https://github.com/{config.repository.github_repo}` への軽量ポインタ PR も利用可能\n"
            "  - 送信方式: 検証済み `.zip` のみを HTTPS で送信（アカウント情報・ローカルファイル・トークン等は一切送信しません）\n"
        )
    else:
        dest_desc = (
            f"  - 送信先: GitHub 公開リポジトリ `https://github.com/{config.repository.github_repo}` への軽量ポインタ Pull Request\n"
            "  - 重み/データ本体の配置先: 参加者フォーク上の GitHub Release アセット（Git履歴肥大化ゼロ・公開無料枠）\n"
        )

    if mode == "train":
        download_desc = (
            "  - CUDA対応 PyTorch / 学習ライブラリ（約 3〜4 GB、初回のみ）\n"
            f"  - ベースモデル `{config.base_model}`（約 3.5 GB、Hugging Face 公開キャッシュへ保存）\n"
            "  - 公開教材テキスト（数 MB）"
        )
        upload_desc = (
            f"{dest_desc}"
            "  - 送信するファイル（アダプター提出・safetensors限定）:\n"
            "      1) `adapter_model.safetensors`（学習済みLoRA重みのみ・pickle禁止）\n"
            "      2) `adapter_config.json`（LoRA構造設定）\n"
            "      3) `metadata.json`（config_hash、サンプル数、評価スコア、ライブラリバージョン、収集元とライセンス、作成日時）\n"
            "      ※ GitHub PR 経由の場合は Release ポインタ `manifest.json` を PR へ記載"
        )
    else:
        download_desc = (
            "  - 公開教材テキストのみ（数 MB・巨大な CUDA PyTorch やベースモデルはダウンロードしません）"
        )
        upload_desc = (
            f"{dest_desc}"
            "  - 送信するファイル（GPUなし環境・洗浄済み公開データのみ提出）:\n"
            "      1) `dataset.jsonl`（公開収集元から取得し、PII・シークレット除去済みの学習用データ）\n"
            "      2) `data_metadata.json`（config_hash、サンプル数、ライブラリバージョン、収集元とライセンス、作成日時）\n"
            "      ※ GitHub PR 経由の場合は Release ポインタ `manifest.json` を PR へ記載"
        )

    body = (
        "[bold yellow]CrowdLoRA 実行・送信前の同意確認（オプトイン）[/bold yellow]\n\n"
        "[bold]■ 絶対に収集・送信しないもの[/bold]\n"
        "  - あなたのローカルファイル、チャット履歴、ブラウザ履歴、個人メモ\n"
        "  - 環境変数、APIキー、認証トークン、SSH鍵、OSユーザー名やローカルパス\n\n"
        "[bold]■ 同意後にダウンロードされる目安サイズ[/bold]\n"
        f"{download_desc}\n\n"
        "[bold]■ どこに何を送るか[/bold]\n"
        f"{upload_desc}\n\n"
        f"[bold]■ 設定ハッシュ[/bold]: `{config.compute_hash()}`\n"
        "[dim]※ 同意しない場合、大容量ダウンロードや外部への提出・送信は一切行われずに終了します。[/dim]"
    )

    out.print(Panel(body, title="データ収集・送信ポリシー確認", border_style="yellow"))
    out.print(src_table)


def _default_prompt(prompt_text: str) -> str:
    return input(prompt_text)


def ensure_consent(
    config: AppConfig,
    mode: str = "train",
    assume_yes: bool = False,
    consent_path: Path | None = None,
    console: Console | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> bool:
    """Require explicit opt-in consent on first run (or whenever config_hash/repo changes).

    Returns True if consent is granted (newly or previously saved), or raises ConsentDeclinedError.
    """
    out = console or Console()
    if has_valid_consent(config, consent_path=consent_path):
        return True

    render_consent_disclosure(config, mode=mode, console=out)

    if assume_yes:
        save_consent(config, consent_path=consent_path)
        out.print("[green]--yes 指定により同意を記録しました。[/green]")
        return True

    reader = input_fn or _default_prompt
    if input_fn is None and not sys.stdin.isatty():
        raise ConsentDeclinedError(
            "非対話環境で初回同意が未取得のため中断しました。内容を確認のうえ対話端末で実行するか、"
            "同意する場合は `--yes` オプションを明示指定してください。"
        )

    try:
        answer = reader("上記の内容を確認し、公開データの収集および提出に同意しますか？ [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt) as exc:
        raise ConsentDeclinedError("同意確認がキャンセルされたため、送信を行わず終了しました。") from exc

    if answer not in ("y", "yes"):
        raise ConsentDeclinedError("同意が得られなかったため、一切の送信を行わず終了しました。")

    saved_to = save_consent(config, consent_path=consent_path)
    out.print(f"[bold green]同意を記録しました:[/bold green] {saved_to}")
    return True
