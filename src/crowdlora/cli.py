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
from crowdlora.hardware import detect_hardware
from crowdlora.merge import (
    DEFAULT_COMPARE_METHODS,
    MergeMethod,
    discover_candidate_dirs,
    merge_submissions,
)
from crowdlora.rounds import (
    build_replay_dataset,
    fetch_open_submission_prs,
    generate_attribution_markdown,
    publish_round_release,
    unpack_submission_zips,
)
from crowdlora.runner import run_participant_pipeline
from crowdlora.schema import SubmissionMetadata
from crowdlora.submit import (
    SubmissionTransport,
    SubmissionUploadError,
    resolve_github_token,
    submit_artifact,
)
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
        typer.Option("--dry-run", help="Run full pipeline and create verified ZIP without sending"),
    ] = False,
    no_submit: Annotated[
        bool,
        typer.Option("--no-submit", help="Stop before submission step"),
    ] = False,
    via: Annotated[
        SubmissionTransport,
        typer.Option(
            "--via",
            help="Submission transport ('auto': GitHub if authed else anonymous Drive, 'github', or 'anonymous')",
        ),
    ] = "auto",
    allow_cpu_train: Annotated[
        bool,
        typer.Option("--allow-cpu-train", help="Force local CPU training instead of dataset-only mode"),
    ] = False,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", help="Optional max_steps override for testing"),
    ] = None,
) -> None:
    """参加者用の一括実行: GPU確認 → 初回同意 → collect → clean → train/eval → 自動提出。"""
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
            submit_via=via,
            allow_cpu_train=allow_cpu_train,
            max_steps_override=max_steps,
            console=console,
        )
    except ConsentDeclinedError as exc:
        console.print(f"[bold yellow]{exc}[/bold yellow]")
        raise typer.Exit(code=2) from None
    except SubmissionUploadError as exc:
        console.print(f"[bold red]送信エラー:[/bold red] {exc}")
        if exc.bundle_zip is not None:
            console.print(f"[cyan]検証済みローカルバックアップZIP:[/cyan] {exc.bundle_zip}")
        raise typer.Exit(code=1) from None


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
        typer.Option("--dry-run", help="Validate and write local ZIP without sending"),
    ] = False,
    via: Annotated[
        SubmissionTransport,
        typer.Option(
            "--via",
            help="Submission transport ('auto': GitHub if authed else anonymous Drive, 'github', or 'anonymous')",
        ),
    ] = "auto",
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Explicitly confirm opt-in consent without interactive prompt"),
    ] = False,
) -> None:
    """アダプター(safetensors)または洗浄済み公開データを自動提出する（GitHub PR またはアカウント不要の匿名 Drive 受付）。"""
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
            via=via,
            console=console,
        )
    except ConsentDeclinedError as exc:
        console.print(f"[bold yellow]{exc}[/bold yellow]")
        raise typer.Exit(code=2) from None
    except SubmissionVerificationError as exc:
        console.print(f"[bold red]提出前検証エラー (REJECTED):[/bold red] {exc}")
        raise typer.Exit(code=1) from None
    except SubmissionUploadError as exc:
        console.print(f"[bold red]送信エラー:[/bold red] {exc}")
        if exc.bundle_zip is not None:
            console.print(f"[cyan]検証済みローカルバックアップZIP:[/cyan] {exc.bundle_zip}")
        raise typer.Exit(code=1) from None

    if result.pr_url:
        console.print(f"[bold green]PR 作成成功:[/bold green] {result.pr_url}")
    elif result.transport == "anonymous":
        console.print(
            f"[bold green]匿名提出成功（アカウント不要）:[/bold green] "
            f"submission_id={result.submission_id}, receipt={result.receipt_id}"
        )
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
        typer.Option("--accept", help="未同意の場合に同意内容を表示して同意プロンプトを実行する"),
    ] = False,
    mode: Annotated[
        str,
        typer.Option("--mode", help="表示モード ('auto', 'train', 'collect_only')"),
    ] = "auto",
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="対話プロンプトなしで同意を記録する（--accept併用）"),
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

    if mode not in ("auto", "train", "collect_only"):
        console.print("[bold red]--mode は 'auto', 'train', 'collect_only' のいずれかを指定してください。[/bold red]")
        raise typer.Exit(code=1)

    resolved_mode = detect_hardware().recommended_mode if mode == "auto" else mode

    if accept:
        if has_valid_consent(cfg):
            console.print("[bold green]現在の設定に対する同意状態: 同意済み[/bold green]")
            return
        try:
            ensure_consent(cfg, mode=resolved_mode, assume_yes=yes, console=console)
        except ConsentDeclinedError as exc:
            console.print(f"[yellow]{exc}[/yellow]")
            raise typer.Exit(code=2) from None
        return

    render_consent_disclosure(cfg, mode=resolved_mode, console=console)
    if has_valid_consent(cfg):
        console.print("[bold green]現在の設定に対する同意状態: 同意済み[/bold green]")
    else:
        console.print("[bold yellow]現在の設定に対する同意状態: 未同意[/bold yellow]")


@app.command()
def verify(
    submission_dir: Annotated[
        Path,
        typer.Argument(help="Adapter or dataset submission directory (direct or Release pointer) to validate"),
    ],
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
    merged: Annotated[
        bool,
        typer.Option("--merged", help="Allow normalized PEFT merged lora_alpha=r scaling"),
    ] = False,
    expected_owner: Annotated[
        str | None,
        typer.Option("--expected-owner", help="Require pointer manifest asset_url to belong to this GitHub user"),
    ] = None,
) -> None:
    """提出物ディレクトリを検証する(ReleaseポインタSHA-256照合、safetensors限定、PII/スキーマ、config_hash一致)。"""
    cfg = load_config(config_path)
    is_dataset_dir = (submission_dir / "dataset.jsonl").is_file() or (
        submission_dir / "data_metadata.json"
    ).is_file()
    try:
        if is_dataset_dir:
            ds_res = verify_dataset_submission_dir(
                submission_dir,
                config=cfg,
                expected_owner=expected_owner,
            )
            mode_tag = "pointer->release" if ds_res.manifest else "direct"
            console.print(
                f"[bold green]ACCEPTED (dataset/{mode_tag}):[/bold green] {ds_res.path} "
                f"(records={ds_res.record_count}, licenses={ds_res.metadata.licenses})"
            )
        else:
            res = verify_submission_dir(
                submission_dir,
                config=cfg,
                allow_merged_alpha=merged,
                expected_owner=expected_owner,
            )
            mode_tag = "pointer->release" if res.manifest else "direct"
            score_str = f"{res.metadata.eval_score:.4f}" if res.metadata.eval_score is not None else "N/A"
            console.print(
                f"[bold green]ACCEPTED (adapter/{mode_tag}):[/bold green] {res.path} "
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
        typer.Option("--eval-file", "-e", help="Override path to evaluation JSONL (or set CROWDLORA_PRIVATE_EVAL_FILE)"),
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
        typer.Option("--quality-gate/--no-quality-gate", help="Automatically exclude adapters worse than reference"),
    ] = True,
    baseline_score: Annotated[
        float | None,
        typer.Option("--baseline-score", help="Optional explicit reference score when --trust-reported-scores is set"),
    ] = None,
    re_evaluate: Annotated[
        bool,
        typer.Option(
            "--re-evaluate",
            help="Force live re-evaluation (already enabled by default whenever --quality-gate is active)",
        ),
    ] = False,
    trust_reported_scores: Annotated[
        bool,
        typer.Option(
            "--trust-reported-scores",
            help="Opt out of default live re-evaluation and trust self-reported metadata.json scores (not recommended for public PRs)",
        ),
    ] = False,
    compare: Annotated[
        bool,
        typer.Option("--compare", help="Compare linear, ties, dare_ties, and dare_linear and pick the highest-scoring merge"),
    ] = False,
    eval_file: Annotated[
        Path | None,
        typer.Option(
            "--eval-file",
            help="Optional private/override evaluation JSONL path (also auto-reads CROWDLORA_PRIVATE_EVAL_FILE env var)",
        ),
    ] = None,
    report_out: Annotated[
        Path | None,
        typer.Option("--report-out", help="Optional path to save JSON merge comparison report"),
    ] = None,
    allow_cpu: Annotated[
        bool,
        typer.Option("--allow-cpu", help="Allow CPU execution for live evaluation"),
    ] = False,
) -> None:
    """メンテナ専用: 提出物を検証・実測再評価品質ゲートで選別し、PEFT add_weighted_adapterで重み付けマージする。"""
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
        trust_reported_scores=trust_reported_scores,
        compare_methods=compare_list,
        eval_path=eval_file,
        allow_cpu=allow_cpu,
        comparison_report_path=effective_report,
    )

    if report.eval_file_used:
        sha_short = (report.eval_set_sha256 or "")[:12]
        console.print(f"[cyan]Live eval set:[/cyan] {report.eval_file_used} (sha256={sha_short}...)")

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
        ref_label = (
            f"Parent Score: {report.parent_eval_score:.4f}"
            if report.parent_eval_score is not None
            else f"Base Score: {report.base_eval_score:.4f}"
        )
        cmp_table = Table(
            title=f"Merge Method Comparison ({ref_label}, origin={report.merge_origin}, density={density})"
        )
        cmp_table.add_column("Method", style="cyan")
        cmp_table.add_column("Eval Score", justify="right")
        cmp_table.add_column("Delta", justify="right")
        cmp_table.add_column("Perplexity", justify="right")
        cmp_table.add_column("C++", justify="right")
        cmp_table.add_column("Python", justify="right")
        cmp_table.add_column("JA", justify="right")
        cmp_table.add_column("Guard")
        cmp_table.add_column("Selected")

        for item in sorted(report.method_comparisons, key=lambda x: x.eval_score, reverse=True):
            is_winner = item.method == report.method
            win_badge = "[bold green]★ BEST[/bold green]" if is_winner else ""
            delta_color = "green" if item.score_delta > 0 else "red"
            guard_text = (
                "[green]OK[/green]"
                if item.domain_regression_ok
                else f"[yellow]WARN: {', '.join(item.regressed_domains)}[/yellow]"
            )
            cmp_table.add_row(
                item.method,
                f"{item.eval_score:.4f}",
                f"[{delta_color}]{item.score_delta:+.4f}[/{delta_color}]",
                f"{item.perplexity:.4f}",
                f"{item.domain_scores.get('cpp', 0.0):.4f}",
                f"{item.domain_scores.get('python', 0.0):.4f}",
                f"{item.domain_scores.get('ja', 0.0):.4f}",
                guard_text,
                win_badge,
            )
        console.print(cmp_table)
        if effective_report is not None:
            console.print(f"[cyan]Saved comparison report:[/cyan] {effective_report}")

    console.print(
        f"[bold green]Merged {len(report.accepted)} adapter(s) via '{report.method}' "
        f"(origin={report.merge_origin}, total_samples={report.total_samples})[/bold green] -> {output_dir}"
    )


@app.command(name="fetch-submissions")
def fetch_submissions_cmd(
    output_dir: Annotated[
        Path,
        typer.Option("--output", "-o", help="Local working directory to download open PR pointer manifests"),
    ] = Path("work/pr_submissions"),
    category: Annotated[
        str,
        typer.Option("--category", help="Submission category to fetch ('adapters' or 'datasets')"),
    ] = "adapters",
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
) -> None:
    """メンテナ専用: Open PR から軽量ポインタのみを一括取得する（mainを肥大化させない運用）。"""
    if category not in ("adapters", "datasets"):
        console.print("[bold red]--category は 'adapters' または 'datasets' を指定してください。[/bold red]")
        raise typer.Exit(code=1)

    cfg = load_config(config_path)
    token = resolve_github_token(interactive_login=False, console=console)
    items = fetch_open_submission_prs(
        config=cfg,
        output_dir=output_dir,
        category=category,  # type: ignore[arg-type]
        token=token,
    )
    table = Table(title=f"Fetched {len(items)} open PR submission(s) -> {output_dir}")
    table.add_column("PR #", justify="right", style="cyan")
    table.add_column("Author")
    table.add_column("Submission ID", style="green")
    table.add_column("Local Path")
    for it in items:
        table.add_row(f"#{it.pr_number}", it.pr_author, it.submission_id, str(it.local_dir))
    console.print(table)


@app.command(name="unpack-submissions")
def unpack_submissions_cmd(
    inbox_path: Annotated[
        Path,
        typer.Option(
            "--inbox",
            "-i",
            help="Directory (or single .zip) containing anonymous Google Drive / local submission ZIPs",
        ),
    ] = Path("work/drive_inbox"),
    output_dir: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output directory for verified adapters/ and datasets/"),
    ] = Path("work/drive_submissions"),
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
) -> None:
    """メンテナ専用: Google Drive 等で回収した匿名提出 ZIP 群を安全展開・厳格検証して振り分ける。"""
    cfg = load_config(config_path)
    report = unpack_submission_zips(config=cfg, inbox_path=inbox_path, output_dir=output_dir)

    table = Table(title=f"Unpacked & Verified Submissions -> {output_dir}")
    table.add_column("Submission", style="cyan")
    table.add_column("Category")
    table.add_column("Status")
    table.add_column("Details")
    for p in report.accepted_adapters:
        table.add_row(p.name, "adapter", "[bold green]ACCEPTED[/bold green]", str(p))
    for p in report.accepted_datasets:
        table.add_row(p.name, "dataset", "[bold green]ACCEPTED[/bold green]", str(p))
    for zp, reason in report.rejected:
        table.add_row(zp.name, "-", "[bold red]REJECTED[/bold red]", reason)
    console.print(table)

    console.print(
        f"[bold green]Accepted:[/bold green] adapters={len(report.accepted_adapters)}, "
        f"datasets={len(report.accepted_datasets)} | "
        f"[bold red]Rejected:[/bold red] {len(report.rejected)}"
    )


@app.command(name="build-replay")
def build_replay_cmd(
    submissions_dir: Annotated[
        Path,
        typer.Option("--submissions", "-s", help="Directory containing fetched dataset submissions"),
    ] = Path("work/pr_submissions"),
    output_path: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output deduplicated replay JSONL path"),
    ] = Path("work/replay.jsonl"),
    max_samples: Annotated[
        int | None,
        typer.Option("--max-samples", "-n", help="Optional maximum number of replay records to keep"),
    ] = None,
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
) -> None:
    """メンテナ専用: GPUなし環境のデータ提出を検証・参加者横断重複排除してリプレイJSONLを生成する。"""
    cfg = load_config(config_path)
    report = build_replay_dataset(
        config=cfg,
        submissions_root=submissions_dir,
        output_path=output_path,
        max_samples=max_samples,
    )
    table = Table(title=f"Replay Buffer Built -> {report.output_path}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Accepted dataset submissions", str(len(report.accepted_dirs)))
    table.add_row("Rejected dataset submissions", str(len(report.rejected)))
    table.add_row("Total verified records", str(report.total_records))
    table.add_row("Cross-participant duplicates removed", str(report.duplicates_removed))
    table.add_row("Unique replay records written", f"[bold green]{report.unique_records}[/bold green]")
    for lang, cnt in sorted(report.counts_by_lang.items()):
        table.add_row(f"Domain ({lang})", str(cnt))
    console.print(table)


@app.command()
def attribution(
    adapter_dir: Annotated[
        Path,
        typer.Argument(help="Adapter directory containing metadata.json"),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output path for ATTRIBUTION.md (prints to stdout if omitted)"),
    ] = None,
) -> None:
    """アダプターの metadata.json から帰属表示ドキュメント (ATTRIBUTION.md) を生成する。"""
    meta_path = adapter_dir / "metadata.json"
    if not meta_path.is_file():
        console.print(f"[bold red]metadata.json not found in {adapter_dir}[/bold red]")
        raise typer.Exit(code=1)
    meta = SubmissionMetadata.model_validate(json.loads(meta_path.read_text(encoding="utf-8")))
    md = generate_attribution_markdown(meta)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(md, encoding="utf-8")
        console.print(f"[bold green]Generated attribution file:[/bold green] {output}")
    else:
        console.print(md)


@app.command()
def release(
    adapter_dir: Annotated[
        Path,
        typer.Option("--adapter", "-a", help="Merged adapter directory to publish"),
    ] = Path("work/merged_adapter"),
    config_path: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to config.yaml"),
    ] = DEFAULT_CONFIG_PATH,
    rounds_dir: Annotated[
        Path,
        typer.Option("--rounds-dir", help="Directory to store lightweight round manifest JSON"),
    ] = Path("rounds"),
    bundle_dir: Annotated[
        Path,
        typer.Option("--bundle-dir", help="Local directory for release zip artifact"),
    ] = Path("work/releases"),
    publish: Annotated[
        bool,
        typer.Option("--publish/--dry-run", help="Upload ZIP asset to GitHub Releases or run locally only"),
    ] = True,
    bump_config: Annotated[
        bool,
        typer.Option("--bump-config", help="Automatically update config.yaml for next round (parent_delta)"),
    ] = False,
) -> None:
    """メンテナ専用: マージ済みアダプター(+ATTRIBUTION.md)を GitHub Releases へ公開し、次ラウンド用に config.yaml を更新する。"""
    cfg = load_config(config_path)
    token = resolve_github_token(interactive_login=publish, console=console) if publish else None
    res = publish_round_release(
        config=cfg,
        merged_adapter_dir=adapter_dir,
        config_path=config_path,
        rounds_dir=rounds_dir,
        bundle_dir=bundle_dir,
        publish=publish,
        bump_config=bump_config,
        token=token,
    )
    console.print(f"[bold green]Round {res.round_id} Release Ready ({res.release_tag})[/bold green]")
    console.print(f"  ZIP        : {res.bundle_zip}")
    console.print(f"  SHA-256    : {res.bundle_sha256}")
    console.print(f"  URL        : {res.asset_url or 'N/A'}")
    console.print(f"  Manifest   : {res.round_manifest_path}")
    if res.attribution_path:
        console.print(f"  Attribution: {res.attribution_path}")
    for note in res.notes:
        console.print(f"  [cyan]*[/cyan] {note}")


if __name__ == "__main__":
    app()
