"""Typer CLI entry point for CrowdLoRA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from crowdlora.clean import clean_jsonl_file
from crowdlora.collect import collect_dataset
from crowdlora.config import DEFAULT_CONFIG_PATH, load_config
from crowdlora.consent import (
    ConsentDeclinedError,
    ensure_consent,
    has_valid_consent,
    render_consent_disclosure,
    revoke_consent,
)
from crowdlora.evaluate import run_evaluation
from crowdlora.merge import (
    DEFAULT_COMPARE_METHODS,
    MergeMethod,
    discover_candidate_dirs,
    merge_submissions,
)
from crowdlora.runner import run_participant_pipeline
from crowdlora.submit import submit_artifact
from crowdlora.train import run_training
from crowdlora.verify import (
    SubmissionVerificationError,
    verify_dataset_submission_dir,
    verify_submission_dir,
)

app = typer.Typer(
    name="crowdlora",
    help="非同期・分散 QLoRA ファインチューニング CLI (C++ / Python / 日本語)",
    no_args_is_help=True,
)
console = Console()


@app.command()
def run(
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
    work_dir: Annotated[
        Path,
        typer.Option("--work-dir", "-w", help="Working directory for data, checkpoints, and outputs"),
    ] = Path("work/run_session"),
    samples: Annotated[
        int,
        typer.Option("--samples", "-n", help="Target number of samples to collect"),
    ] = 60,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Optional RNG seed (random by default)"),
    ] = None,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Explicitly confirm opt-in consent without interactive prompt"),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Run full pipeline and create verified ZIP without opening a PR"),
    ] = False,
    no_submit: Annotated[
        bool,
        typer.Option("--no-submit", help="Stop before submission step"),
    ] = False,
    allow_cpu_train: Annotated[
        bool,
        typer.Option("--allow-cpu-train", help="Force local CPU training instead of dataset-only mode"),
    ] = False,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", help="Optional max_steps override for testing"),
    ] = None,
) -> None:
    """参加者用の一括実行: GPU確認 → 初回同意 → collect → clean → train/eval → PR提出。"""
    cfg = load_config(config_path)
    try:
        run_participant_pipeline(
            config=cfg,
            work_dir=work_dir,
            samples=samples,
            seed=seed,
            assume_yes=yes,
            dry_run=dry_run,
            no_submit=no_submit,
            allow_cpu_train=allow_cpu_train,
            max_steps_override=max_steps,
            console=console,
        )
    except ConsentDeclinedError as exc:
        console.print(f"[bold yellow]{exc}[/bold yellow]")
        raise typer.Exit(code=2) from None


@app.command()
def collect(
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output raw JSONL file path"),
    ] = Path("work/data/raw.jsonl"),
    samples: Annotated[
        int,
        typer.Option("--samples", "-n", help="Target number of samples to collect"),
    ] = 60,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Optional RNG seed (random by default so each PC collects distinct data)"),
    ] = None,
) -> None:
    """許可された公開収集元から教材(C++ / Python / 日本語)を集め、JSONLにする。"""
    cfg = load_config(config_path)
    console.print(f"[bold cyan]CrowdLoRA collect[/bold cyan] | config_hash={cfg.compute_hash()[:20]}...")
    written, eff_seed, counts = collect_dataset(cfg, output_path=output, total_samples=samples, seed=seed)

    table = Table(title=f"Collected {written} samples (seed={eff_seed}) -> {output}")
    table.add_column("Source", style="cyan")
    table.add_column("Samples", justify="right", style="green")
    for src_name, cnt in sorted(counts.items()):
        table.add_row(src_name, str(cnt))
    console.print(table)


@app.command()
def clean(
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
    input_path: Annotated[
        Path,
        typer.Option("--input", "-i", help="Input raw JSONL path"),
    ] = Path("work/data/raw.jsonl"),
    output_path: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output cleaned JSONL path"),
    ] = Path("work/data/clean.jsonl"),
) -> None:
    """スキーマ検証、重複排除、短すぎる文章の除去、PII・シークレットフィルタを実行する。"""
    cfg = load_config(config_path)
    stats = clean_jsonl_file(input_path=input_path, output_path=output_path, settings=cfg.cleaning)

    table = Table(title=f"Cleaning Summary -> {output_path}")
    table.add_column("Metric", style="cyan")
    table.add_column("Count", justify="right")
    table.add_row("Total input records", str(stats.total_input))
    table.add_row("Kept valid records", f"[bold green]{stats.kept}[/bold green]")
    table.add_row("Invalid schema dropped", str(stats.invalid_schema))
    table.add_row("Disallowed license dropped", str(stats.disallowed_license))
    table.add_row("Too short / too long dropped", str(stats.too_short_or_long))
    table.add_row("Duplicates removed", str(stats.duplicates_removed))
    table.add_row("Secret/token leaks dropped", str(stats.secrets_dropped))
    table.add_row(
        "Records with PII scrubbed/filtered",
        f"{stats.pii_records_touched} (email={stats.pii_hits_by_type['email']}, "
        f"phone={stats.pii_hits_by_type['phone']}, addr={stats.pii_hits_by_type['address']})",
    )
    console.print(table)
    if stats.kept == 0:
        console.print("[bold red]Warning:[/bold red] 0 records remained after cleaning.")
        raise typer.Exit(code=1)


@app.command()
def train(
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
    data_path: Annotated[
        Path,
        typer.Option("--data", "-d", help="Cleaned JSONL dataset path"),
    ] = Path("work/data/clean.jsonl"),
    output_dir: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output adapter directory"),
    ] = Path("work/adapter"),
    checkpoint_dir: Annotated[
        Path | None,
        typer.Option("--checkpoints", help="Checkpoint directory for auto-resume"),
    ] = None,
    allow_cpu: Annotated[
        bool,
        typer.Option("--allow-cpu", help="Allow CPU-only execution for local testing without GPU"),
    ] = False,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", help="Optional max_steps override for quick smoke runs"),
    ] = None,
    eval_after_train: Annotated[
        bool | None,
        typer.Option("--eval/--no-eval", help="Evaluate on shared benchmark immediately after training"),
    ] = None,
) -> None:
    """固定設定でQLoRA学習を実行する。中断時はチェックポイントから自動再開する。"""
    cfg = load_config(config_path)
    console.print(
        f"[bold cyan]CrowdLoRA train[/bold cyan] | model={cfg.base_model} | hash={cfg.compute_hash()[:20]}..."
    )
    out = run_training(
        config=cfg,
        data_path=data_path,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        allow_cpu=allow_cpu,
        max_steps_override=max_steps,
        run_eval=eval_after_train,
    )
    console.print(f"[bold green]Training complete![/bold green] Adapter & metadata saved to: {out}")


@app.command()
def submit(
    adapter_dir: Annotated[
        Path | None,
        typer.Option("--adapter", "-a", help="Trained adapter directory to submit (safetensors)"),
    ] = None,
    dataset_path: Annotated[
        Path | None,
        typer.Option("--dataset", "-d", help="Cleaned JSONL file to submit (for GPU-less machines)"),
    ] = None,
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
    bundle_dir: Annotated[
        Path,
        typer.Option("--bundle-dir", help="Local directory to store verified backup ZIP"),
    ] = Path("work/submissions_out"),
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate and write local ZIP without sending to GitHub"),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Explicitly confirm opt-in consent without interactive prompt"),
    ] = False,
) -> None:
    """アダプター(safetensors)または洗浄済み公開データを共有GitHubリポジトリへPR提出する。"""
    cfg = load_config(config_path)
    if adapter_dir is None and dataset_path is None:
        console.print("[bold red]エラー:[/bold red] `--adapter` または `--dataset` のどちらかを指定してください。")
        raise typer.Exit(code=1)

    try:
        result = submit_artifact(
            config=cfg,
            adapter_dir=adapter_dir,
            dataset_path=dataset_path,
            bundle_dir=bundle_dir,
            dry_run=dry_run,
            assume_yes=yes,
            console=console,
        )
    except ConsentDeclinedError as exc:
        console.print(f"[bold yellow]{exc}[/bold yellow]")
        raise typer.Exit(code=2) from None
    except SubmissionVerificationError as exc:
        console.print(f"[bold red]提出前検証エラー (REJECTED):[/bold red] {exc}")
        raise typer.Exit(code=1) from None

    if result.pr_url:
        console.print(f"[bold green]PR 作成成功:[/bold green] {result.pr_url}")
    else:
        console.print(f"[yellow]{result.note}[/yellow]")
    console.print(f"[cyan]検証済みZIP:[/cyan] {result.bundle_zip}")


@app.command()
def consent(
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
    revoke: Annotated[
        bool,
        typer.Option("--revoke", help="保存済みの同意を撤回（削除）する"),
    ] = False,
    accept: Annotated[
        bool,
        typer.Option("--accept", help="同意内容を表示して同意プロンプトを実行する"),
    ] = False,
) -> None:
    """収集・送信ポリシーの表示、同意状態の確認、または同意の撤回を行う。"""
    cfg = load_config(config_path)
    if revoke:
        removed = revoke_consent()
        if removed:
            console.print("[green]保存済みの同意を撤回しました。次回実行時に再度確認されます。[/green]")
        else:
            console.print("[yellow]保存済みの同意レコードはありませんでした。[/yellow]")
        return

    render_consent_disclosure(cfg, mode="train", console=console)
    if has_valid_consent(cfg):
        console.print("[bold green]現在の設定に対する同意状態: 同意済み[/bold green]")
    else:
        console.print("[bold yellow]現在の設定に対する同意状態: 未同意[/bold yellow]")
        if accept:
            try:
                ensure_consent(cfg, mode="train", console=console)
            except ConsentDeclinedError as exc:
                console.print(f"[yellow]{exc}[/yellow]")
                raise typer.Exit(code=2) from None


@app.command()
def verify(
    submission_dir: Annotated[
        Path,
        typer.Argument(help="Adapter or dataset submission directory to validate"),
    ],
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
    merged: Annotated[
        bool,
        typer.Option("--merged", help="Allow normalized PEFT merged lora_alpha=r scaling"),
    ] = False,
) -> None:
    """提出物ディレクトリを検証する(アダプターsafetensors限定・データのみ提出のPII/スキーマ・config_hash一致)。"""
    cfg = load_config(config_path)
    is_dataset_dir = (submission_dir / "dataset.jsonl").is_file() or (
        submission_dir / "data_metadata.json"
    ).is_file()
    try:
        if is_dataset_dir:
            ds_res = verify_dataset_submission_dir(submission_dir, config=cfg)
            console.print(
                f"[bold green]ACCEPTED (dataset):[/bold green] {ds_res.path} "
                f"(records={ds_res.record_count}, licenses={ds_res.metadata.licenses})"
            )
        else:
            res = verify_submission_dir(submission_dir, config=cfg, allow_merged_alpha=merged)
            score_str = f"{res.metadata.eval_score:.4f}" if res.metadata.eval_score is not None else "N/A"
            console.print(
                f"[bold green]ACCEPTED (adapter):[/bold green] {res.path} "
                f"(tensors={res.tensor_count}, samples={res.metadata.sample_count}, "
                f"eval_score={score_str}, licenses={res.metadata.licenses})"
            )
    except SubmissionVerificationError as exc:
        console.print(f"[bold red]REJECTED:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command(name="eval")
def evaluate_cmd(
    adapter_dir: Annotated[
        Path | None,
        typer.Option("--adapter", "-a", help="Optional adapter directory (evaluates base model if omitted)"),
    ] = None,
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
    eval_file: Annotated[
        Path | None,
        typer.Option("--eval-file", "-e", help="Override path to shared evaluation JSONL"),
    ] = None,
    update_metadata: Annotated[
        bool,
        typer.Option("--update-metadata/--no-update-metadata", help="Write eval_score into adapter metadata.json"),
    ] = True,
    output_json: Annotated[
        Path | None,
        typer.Option("--output-json", "-o", help="Optional JSON file to save evaluation summary"),
    ] = None,
    allow_cpu: Annotated[
        bool,
        typer.Option("--allow-cpu", help="Allow CPU-only evaluation when no CUDA GPU is available"),
    ] = False,
) -> None:
    """共通の評価セット(C++ / Python / 日本語)でスコアを算出する。"""
    cfg = load_config(config_path)
    target_label = str(adapter_dir) if adapter_dir else f"Base Model ({cfg.base_model})"
    console.print(f"[bold cyan]CrowdLoRA eval[/bold cyan] | target={target_label}")

    metrics = run_evaluation(
        config=cfg,
        adapter_dir=adapter_dir,
        eval_path=eval_file,
        allow_cpu=allow_cpu,
        update_metadata=bool(adapter_dir and update_metadata),
        config_dir=config_path.resolve().parent,
    )

    table = Table(title=f"Evaluation Summary ({target_label})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Eval Score (100/PPL, higher=better)", f"[bold green]{metrics.eval_score:.4f}[/bold green]")
    if metrics.base_eval_score is not None and metrics.score_delta is not None:
        table.add_row("Base Model Score", f"{metrics.base_eval_score:.4f}")
        gate_ok = metrics.score_delta > 0
        delta_style = "bold green" if gate_ok else "bold red"
        verdict = "PASS (Improved)" if gate_ok else "FAIL (Degraded / No Gain)"
        table.add_row("Delta vs Base", f"[{delta_style}]{metrics.score_delta:+.4f} ({verdict})[/{delta_style}]")
    table.add_row("Cross-Entropy Loss", f"{metrics.loss_total:.4f}")
    table.add_row("Perplexity", f"{metrics.perplexity:.4f}")
    for lang, sc in sorted(metrics.domain_scores.items()):
        table.add_row(f"Domain Score ({lang})", f"{sc:.4f}")
    console.print(table)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"eval_score": metrics.eval_score, **metrics.to_details_dict()}
        output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


@app.command()
def merge(
    submissions_dir: Annotated[
        Path,
        typer.Option("--submissions", "-s", help="Directory containing candidate submission folders"),
    ] = Path("submissions"),
    output_dir: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output directory for merged adapter"),
    ] = Path("work/merged_adapter"),
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
    method: Annotated[
        MergeMethod,
        typer.Option("--method", "-m", help="PEFT merge combination_type (linear, ties, dare_ties, dare_linear, svd)"),
    ] = "ties",
    density: Annotated[
        float,
        typer.Option("--density", help="Density parameter for ties / dare_ties / dare_linear"),
    ] = 0.5,
    quality_gate: Annotated[
        bool,
        typer.Option("--quality-gate/--no-quality-gate", help="Automatically exclude adapters worse than base model"),
    ] = True,
    baseline_score: Annotated[
        float | None,
        typer.Option("--baseline-score", help="Optional explicit base model eval score for lightweight quality gate"),
    ] = None,
    re_evaluate: Annotated[
        bool,
        typer.Option("--re-evaluate", help="Freshly evaluate base model and all candidates on shared benchmark"),
    ] = False,
    compare: Annotated[
        bool,
        typer.Option("--compare", help="Compare linear, ties, dare_ties, and dare_linear and pick the highest-scoring merge"),
    ] = False,
    eval_file: Annotated[
        Path | None,
        typer.Option("--eval-file", help="Optional override path to shared evaluation JSONL"),
    ] = None,
    report_out: Annotated[
        Path | None,
        typer.Option("--report-out", help="Optional path to save JSON merge comparison report"),
    ] = None,
    allow_cpu: Annotated[
        bool,
        typer.Option("--allow-cpu", help="Allow CPU execution when --re-evaluate or --compare is enabled"),
    ] = False,
) -> None:
    """メンテナ専用: 提出物を検証・品質ゲート選別し、PEFT add_weighted_adapterで重み付けマージする。"""
    cfg = load_config(config_path)
    candidates = discover_candidate_dirs(submissions_dir)
    if not candidates:
        console.print(f"[bold red]No candidate directories found in {submissions_dir}[/bold red]")
        raise typer.Exit(code=1)

    compare_list = list(DEFAULT_COMPARE_METHODS) if compare else None
    effective_report = report_out or (
        output_dir.with_name(f"{output_dir.name}_comparison.json") if compare else None
    )

    report = merge_submissions(
        config=cfg,
        candidate_dirs=candidates,
        output_dir=output_dir,
        method=method,
        density=density,
        baseline_eval_score=baseline_score,
        quality_gate=quality_gate,
        re_evaluate=re_evaluate,
        compare_methods=compare_list,
        eval_path=eval_file,
        allow_cpu=allow_cpu,
        comparison_report_path=effective_report,
    )

    cand_table = Table(title=f"Candidate Verification & Quality Gate -> {output_dir}")
    cand_table.add_column("Candidate", style="cyan")
    cand_table.add_column("Status")
    cand_table.add_column("Eval Score", justify="right")
    cand_table.add_column("Weight / Rejection Reason")
    for path, weight, sc in report.accepted:
        sc_text = f"{sc:.4f}" if sc is not None else "N/A"
        cand_table.add_row(path.name, "[bold green]ACCEPTED[/bold green]", sc_text, f"weight={weight:.4f}")
    for path, reason in report.rejected:
        cand_table.add_row(path.name, "[bold red]REJECTED[/bold red]", "-", reason)
    console.print(cand_table)

    if report.method_comparisons:
        cmp_table = Table(
            title=f"Merge Method Comparison (Base Score: {report.base_eval_score:.4f}, density={density})"
        )
        cmp_table.add_column("Method", style="cyan")
        cmp_table.add_column("Eval Score", justify="right")
        cmp_table.add_column("Delta vs Base", justify="right")
        cmp_table.add_column("Perplexity", justify="right")
        cmp_table.add_column("C++", justify="right")
        cmp_table.add_column("Python", justify="right")
        cmp_table.add_column("JA", justify="right")
        cmp_table.add_column("Selected")

        for item in sorted(report.method_comparisons, key=lambda x: x.eval_score, reverse=True):
            is_winner = item.method == report.method
            win_badge = "[bold green]★ BEST[/bold green]" if is_winner else ""
            delta_color = "green" if item.score_delta > 0 else "red"
            cmp_table.add_row(
                item.method,
                f"{item.eval_score:.4f}",
                f"[{delta_color}]{item.score_delta:+.4f}[/{delta_color}]",
                f"{item.perplexity:.4f}",
                f"{item.domain_scores.get('cpp', 0.0):.4f}",
                f"{item.domain_scores.get('python', 0.0):.4f}",
                f"{item.domain_scores.get('ja', 0.0):.4f}",
                win_badge,
            )
        console.print(cmp_table)
        if effective_report is not None:
            console.print(f"[cyan]Saved comparison report:[/cyan] {effective_report}")

    console.print(
        f"[bold green]Merged {len(report.accepted)} adapter(s) via '{report.method}'[/bold green] "
        f"(total_samples={report.total_samples}) -> {output_dir}"
    )


if __name__ == "__main__":
    app()
