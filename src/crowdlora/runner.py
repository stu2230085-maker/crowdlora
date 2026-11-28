"""One-command participant pipeline orchestrator (`crowdlora run`)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
from rich.console import Console
from rich.panel import Panel

from crowdlora.clean import CleanStats, clean_jsonl_file
from crowdlora.collect import collect_dataset
from crowdlora.config import AppConfig
from crowdlora.consent import ensure_consent
from crowdlora.hardware import HardwareInfo, detect_hardware
from crowdlora.submit import SubmissionResult, SubmissionTransport, submit_artifact
from crowdlora.train import run_training


@dataclass
class RunResult:
    mode: Literal["train", "collect_only"]
    hardware: HardwareInfo
    raw_jsonl: Path
    clean_jsonl: Path
    clean_stats: CleanStats
    adapter_dir: Path | None = None
    submission: SubmissionResult | None = None


def run_participant_pipeline(
    config: AppConfig,
    work_dir: Path = Path("work/run_session"),
    samples: int = 60,
    seed: int | None = None,
    assume_yes: bool = False,
    dry_run: bool = False,
    no_submit: bool = False,
    allow_cpu_train: bool = False,
    max_steps_override: int | None = None,
    submit_via: SubmissionTransport = "auto",
    consent_path: Path | None = None,
    console: Console | None = None,
    input_fn: Callable[[str], str] | None = None,
    hardware_override: HardwareInfo | None = None,
    token_override: str | None = None,
    interactive_gh_login: bool = True,
    http_transport: httpx.BaseTransport | None = None,
) -> RunResult:
    """Execute end-to-end participant flow: GPU check -> Consent -> Collect -> Clean -> Train -> Submit.

    If no CUDA GPU is available (and allow_cpu_train is False), runs collect -> clean -> dataset-only submit.
    Supports seamless resume when re-run against the same work_dir (e.g. after Colab disconnect).
    """
    out = console or Console()

    # Step 1: GPU / hardware detection
    hw = hardware_override or detect_hardware()
    mode: Literal["train", "collect_only"] = (
        "train" if (hw.recommended_mode == "train" or allow_cpu_train) else "collect_only"
    )
    gpu_desc = f"{hw.gpu_name} ({hw.vram_mb} MB)" if hw.gpu_name else "なし (CPUのみ)"
    out.print(
        Panel(
            f"[bold]検出GPU[/bold]: {gpu_desc}\n"
            f"[bold]実行モード[/bold]: {'4bit QLoRA 学習 + アダプター提出' if mode == 'train' else '公開データ収集 + データのみ提出 (GPU不要)'}\n"
            f"[bold]理由[/bold]: {hw.reason}",
            title="Step 1/5: 環境・GPUチェック",
            border_style="cyan",
        )
    )

    # Step 2: Mandatory first-run opt-in consent (aborts cleanly before ANY network/data activity)
    ensure_consent(
        config=config,
        mode=mode,
        assume_yes=assume_yes,
        consent_path=consent_path,
        console=out,
        input_fn=input_fn,
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = work_dir / "data" / "raw.jsonl"
    clean_jsonl = work_dir / "data" / "clean.jsonl"
    adapter_dir = work_dir / "adapter"
    ckpt_dir = work_dir / "checkpoints"
    bundle_dir = work_dir / "submissions_out"

    # Step 3: Collect & Clean (reuse existing clean.jsonl automatically on checkpoint resume!)
    if clean_jsonl.is_file() and clean_jsonl.stat().st_size > 0:
        out.print(f"[cyan]Step 2-3/5: 既存の洗浄済みデータを再利用します（再開モード）:[/cyan] {clean_jsonl}")
        clean_stats = CleanStats(
            total_input=sum(1 for ln in clean_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()),
            kept=sum(1 for ln in clean_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()),
        )
    else:
        out.print(f"[bold cyan]Step 2/5: 公開教材を自動収集しています ({samples}件目標)...[/bold cyan]")
        written, eff_seed, _ = collect_dataset(
            config=config,
            output_path=raw_jsonl,
            total_samples=samples,
            seed=seed,
        )
        out.print(f"[green]収集完了:[/green] {written}件 (seed={eff_seed})")

        out.print("[bold cyan]Step 3/5: スキーマ検証・重複排除・PIIフィルタを実行しています...[/bold cyan]")
        clean_stats = clean_jsonl_file(
            input_path=raw_jsonl,
            output_path=clean_jsonl,
            settings=config.cleaning,
        )
        if clean_stats.kept == 0:
            raise RuntimeError("洗浄後の有効レコードが0件のため処理を中断しました。")
        out.print(f"[green]洗浄完了:[/green] 有効 {clean_stats.kept}/{clean_stats.total_input}件")

    # Step 4: QLoRA Training (+ automatic in-memory benchmark evaluation) if GPU available
    trained_dir: Path | None = None
    if mode == "train":
        out.print(
            f"[bold cyan]Step 4/5: 4bit QLoRA 学習＆共通ベンチマーク評価を開始します "
            f"(モデル: {config.base_model})...[/bold cyan]"
        )
        trained_dir = run_training(
            config=config,
            data_path=clean_jsonl,
            output_dir=adapter_dir,
            checkpoint_dir=ckpt_dir,
            allow_cpu=allow_cpu_train,
            max_steps_override=max_steps_override,
        )
        out.print(f"[green]学習・評価完了:[/green] {trained_dir}")
    else:
        out.print("[yellow]Step 4/5: GPUなし環境のため学習をスキップし、洗浄済みデータのみ提出します。[/yellow]")

    # Step 5: Verified Submission (GitHub PR, anonymous Drive endpoint, or dry-run bundle)
    sub_result: SubmissionResult | None = None
    if no_submit:
        out.print("[yellow]Step 5/5: --no-submit 指定のため提出をスキップしました。[/yellow]")
    else:
        out.print("[bold cyan]Step 5/5: 提出物を最終検証して送信しています...[/bold cyan]")
        sub_result = submit_artifact(
            config=config,
            adapter_dir=trained_dir if mode == "train" else None,
            dataset_path=clean_jsonl if mode == "collect_only" else None,
            bundle_dir=bundle_dir,
            dry_run=dry_run,
            assume_yes=True,  # Already explicitly verified & recorded in Step 2 above
            via=submit_via,
            consent_path=consent_path,
            console=out,
            token_override=token_override,
            interactive_gh_login=interactive_gh_login,
            http_transport=http_transport,
        )
        if sub_result.pr_url:
            out.print(f"[bold green]PR 提出完了！[/bold green] {sub_result.pr_url}")
        elif sub_result.transport == "anonymous":
            out.print(
                f"[bold green]匿名提出完了！（アカウント不要）[/bold green] "
                f"submission_id={sub_result.submission_id} (receipt={sub_result.receipt_id})"
            )
        else:
            out.print(f"[yellow]{sub_result.note}[/yellow]")
            out.print(f"[cyan]検証済みバックアップZIP:[/cyan] {sub_result.bundle_zip}")

    return RunResult(
        mode=mode,
        hardware=hw,
        raw_jsonl=raw_jsonl,
        clean_jsonl=clean_jsonl,
        clean_stats=clean_stats,
        adapter_dir=trained_dir,
        submission=sub_result,
    )
