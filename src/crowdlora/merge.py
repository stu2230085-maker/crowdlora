"""Maintainer-side verification, quality gate, weighting, and PEFT multi-method adapter merging."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from crowdlora.config import AppConfig
from crowdlora.evaluate import (
    EvalMetrics,
    evaluate_loaded_model,
    load_base_model_for_eval,
    load_eval_dataset,
    resolve_eval_path,
)
from crowdlora.schema import DataSourceSummary, SubmissionMetadata, utc_now_iso
from crowdlora.train import collect_library_versions
from crowdlora.verify import (
    SubmissionVerificationError,
    VerifiedSubmission,
    verify_submission_dir,
)

MergeMethod = Literal["linear", "ties", "dare_ties", "dare_linear", "svd"]
DEFAULT_COMPARE_METHODS: tuple[MergeMethod, ...] = ("linear", "ties", "dare_ties", "dare_linear")


@dataclass
class MethodEvalResult:
    method: MergeMethod
    eval_score: float
    score_delta: float
    perplexity: float
    domain_scores: dict[str, float]


@dataclass
class MergeReport:
    accepted: list[tuple[Path, float, float | None]] = field(default_factory=list)
    rejected: list[tuple[Path, str]] = field(default_factory=list)
    method: MergeMethod = "ties"
    output_dir: Path | None = None
    total_samples: int = 0
    base_eval_score: float | None = None
    merged_eval_score: float | None = None
    method_comparisons: list[MethodEvalResult] = field(default_factory=list)


def calibrated_peft_weights(weights: list[float], method: MergeMethod) -> list[float]:
    """Scale relative weights (sum=1.0) appropriately for each PEFT combination_type.

    PEFT's `disjoint_merge` (used by `ties` and `dare_ties`) divides by the count of
    sign-agreeing adapters (~K), whereas `linear`/`dare_linear` sums without dividing.
    Scaling by K for `ties`/`dare_ties` keeps update magnitude properly calibrated!
    """
    if method in ("ties", "dare_ties"):
        k = float(len(weights))
        return [w * k for w in weights]
    return list(weights)


def compute_adapter_weights(
    submissions: list[VerifiedSubmission],
    baseline_eval_score: float | None = None,
    quality_gate: bool = True,
) -> tuple[list[VerifiedSubmission], list[float], list[tuple[Path, str]]]:
    """Enforce quality gate (exclude adapters worse than base) and compute normalized weights.

    Weight combines sqrt(sample_count) with eval_score and improvement over base model.
    """
    eligible: list[VerifiedSubmission] = []
    ref_baselines: list[float | None] = []
    gated_out: list[tuple[Path, str]] = []

    for sub in submissions:
        details = sub.metadata.eval_details or {}
        ref_base = (
            baseline_eval_score
            if baseline_eval_score is not None
            else details.get("base_eval_score")
        )

        if quality_gate:
            if sub.metadata.eval_score is None:
                gated_out.append(
                    (
                        sub.path,
                        "Quality gate: missing eval_score (run `crowdlora eval --update-metadata` or `--re-evaluate`)",
                    )
                )
                continue
            if ref_base is None:
                gated_out.append(
                    (
                        sub.path,
                        "Quality gate: missing base_eval_score reference (pass `--baseline-score` or `--re-evaluate`)",
                    )
                )
                continue
            if sub.metadata.eval_score <= ref_base:
                gated_out.append(
                    (
                        sub.path,
                        f"Quality gate: eval_score ({sub.metadata.eval_score:.4f}) <= base ({ref_base:.4f})",
                    )
                )
                continue

        eligible.append(sub)
        ref_baselines.append(ref_base)

    if not eligible:
        return [], [], gated_out

    raw_weights: list[float] = []
    for sub, ref_base in zip(eligible, ref_baselines, strict=True):
        sample_factor = math.sqrt(max(1, sub.metadata.sample_count))
        if sub.metadata.eval_score is not None and ref_base is not None and ref_base > 0:
            rel_gain = max(0.0, (sub.metadata.eval_score - ref_base) / ref_base)
            score_factor = sub.metadata.eval_score * (1.0 + 5.0 * rel_gain)
        elif sub.metadata.eval_score is not None and sub.metadata.eval_score > 0:
            score_factor = float(sub.metadata.eval_score)
        else:
            score_factor = 1.0
        raw_weights.append(sample_factor * score_factor)

    total_w = sum(raw_weights)
    weights = [w / total_w for w in raw_weights]
    return eligible, weights, gated_out


def discover_candidate_dirs(submissions_root: Path) -> list[Path]:
    """Find candidate adapter directories under submissions_root."""
    if not submissions_root.is_dir():
        raise FileNotFoundError(f"Submissions directory not found: {submissions_root}")

    if (submissions_root / "metadata.json").is_file() or (submissions_root / "adapter_config.json").is_file():
        return [submissions_root]

    adapters_subdir = submissions_root / "adapters"
    if adapters_subdir.is_dir():
        return [
            p
            for p in sorted(adapters_subdir.iterdir())
            if p.is_dir() and not p.name.startswith(".")
        ]

    return [
        p
        for p in sorted(submissions_root.iterdir())
        if p.is_dir() and not p.name.startswith(".") and p.name != "datasets"
    ]


def _export_selected_adapter_and_metadata(
    peft_model: object,
    adapter_name: str,
    output_dir: Path,
    config: AppConfig,
    expected_hash: str,
    eligible: list[VerifiedSubmission],
    weights: list[float],
    merged_metrics: EvalMetrics | None = None,
) -> SubmissionMetadata:
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_path = Path(tmp_str)
        peft_model.save_pretrained(  # type: ignore[attr-defined]
            str(tmp_path),
            selected_adapters=[adapter_name],
            safe_serialization=True,
        )
        exported_sub = tmp_path / adapter_name if (tmp_path / adapter_name).is_dir() else tmp_path

        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for fname in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copy2(exported_sub / fname, output_dir / fname)

    merged_cfg_path = output_dir / "adapter_config.json"
    merged_cfg = json.loads(merged_cfg_path.read_text(encoding="utf-8"))
    merged_cfg["base_model_name_or_path"] = config.base_model
    merged_cfg_path.write_text(json.dumps(merged_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    agg_sources: dict[tuple[str, str], DataSourceSummary] = {}
    agg_licenses: set[str] = set()
    total_samples = 0
    weighted_eval = 0.0
    all_have_eval = True

    for sub, w in zip(eligible, weights, strict=True):
        total_samples += sub.metadata.sample_count
        agg_licenses.update(sub.metadata.licenses)
        if sub.metadata.eval_score is not None:
            weighted_eval += w * sub.metadata.eval_score
        else:
            all_have_eval = False
        for s in sub.metadata.sources:
            key = (s.source_name, s.license)
            if key not in agg_sources:
                agg_sources[key] = DataSourceSummary(
                    source_name=s.source_name,
                    license=s.license,
                    count=s.count,
                    example_urls=list(s.example_urls[:3]),
                )
            else:
                existing = agg_sources[key]
                urls = list(dict.fromkeys([*existing.example_urls, *s.example_urls]))[:3]
                agg_sources[key] = DataSourceSummary(
                    source_name=s.source_name,
                    license=s.license,
                    count=existing.count + s.count,
                    example_urls=urls,
                )

    final_eval_score: float | None
    final_eval_details: dict[str, float] | None = None
    if merged_metrics is not None:
        final_eval_score = merged_metrics.eval_score
        final_eval_details = merged_metrics.to_details_dict()
    elif all_have_eval:
        final_eval_score = round(weighted_eval, 6)
    else:
        final_eval_score = None

    merged_meta = SubmissionMetadata(
        config_hash=expected_hash,
        base_model=config.base_model,
        sample_count=total_samples,
        eval_score=final_eval_score,
        eval_details=final_eval_details,
        library_versions=collect_library_versions(),
        sources=list(agg_sources.values()),
        licenses=sorted(agg_licenses),
        created_at=utc_now_iso(),
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(merged_meta.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return merged_meta


def merge_submissions(
    config: AppConfig,
    candidate_dirs: list[Path],
    output_dir: Path,
    method: MergeMethod = "ties",
    density: float = 0.5,
    baseline_eval_score: float | None = None,
    quality_gate: bool = True,
    re_evaluate: bool = False,
    compare_methods: list[MergeMethod] | None = None,
    eval_path: Path | None = None,
    allow_cpu: bool = False,
    comparison_report_path: Path | None = None,
) -> MergeReport:
    """Verify candidates, enforce quality gate, and merge (or compare merge methods) via PEFT."""
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM

    report = MergeReport(method=method, output_dir=output_dir)
    verified: list[VerifiedSubmission] = []
    expected_hash = config.compute_hash()

    for cand in candidate_dirs:
        try:
            v = verify_submission_dir(cand, config=config, expected_config_hash=expected_hash)
            verified.append(v)
        except SubmissionVerificationError as exc:
            report.rejected.append((cand, str(exc)))

    if not verified:
        raise ValueError(
            f"No candidate submissions passed structural/security verification (rejected: {len(report.rejected)})."
        )

    need_live_eval = re_evaluate or bool(compare_methods)

    if not need_live_eval:
        eligible, weights, gated_out = compute_adapter_weights(
            verified,
            baseline_eval_score=baseline_eval_score,
            quality_gate=quality_gate,
        )
        report.rejected.extend(gated_out)
        if not eligible:
            raise ValueError(
                f"No valid submissions passed verification/quality gate (rejected: {len(report.rejected)})."
            )

        # Lightweight skeleton merge (no 3.5GB base weight download required!)
        model_cfg = AutoConfig.from_pretrained(config.base_model)
        skeleton_model = AutoModelForCausalLM.from_config(model_cfg, dtype=torch.float32)

        adapter_names: list[str] = []
        peft_model = PeftModel.from_pretrained(
            skeleton_model,
            str(eligible[0].path),
            adapter_name="cand_0",
            is_trainable=False,
        )
        adapter_names.append("cand_0")
        for idx, sub in enumerate(eligible[1:], start=1):
            name = f"cand_{idx}"
            peft_model.load_adapter(str(sub.path), adapter_name=name, is_trainable=False)
            adapter_names.append(name)

        merge_kwargs: dict[str, object] = {}
        if method in ("ties", "dare_ties", "dare_linear"):
            merge_kwargs["density"] = density

        torch.manual_seed(config.training.seed)
        peft_model.add_weighted_adapter(
            adapters=adapter_names,
            weights=calibrated_peft_weights(weights, method),
            adapter_name="merged",
            combination_type=method,
            **merge_kwargs,
        )

        merged_meta = _export_selected_adapter_and_metadata(
            peft_model=peft_model,
            adapter_name="merged",
            output_dir=output_dir,
            config=config,
            expected_hash=expected_hash,
            eligible=eligible,
            weights=weights,
        )
        report.total_samples = merged_meta.sample_count
        report.merged_eval_score = merged_meta.eval_score
        for sub, w in zip(eligible, weights, strict=True):
            report.accepted.append((sub.path, w, sub.metadata.eval_score))
        return report

    # Full live evaluation & optional multi-method comparison in a SINGLE base model load
    resolved_eval = resolve_eval_path(config, eval_path=eval_path)
    eval_records, eval_sha = load_eval_dataset(resolved_eval)
    base_model, tokenizer = load_base_model_for_eval(config, allow_cpu=allow_cpu)

    peft_model = PeftModel.from_pretrained(
        base_model,
        str(verified[0].path),
        adapter_name="raw_0",
        is_trainable=False,
    )
    for idx, sub in enumerate(verified[1:], start=1):
        peft_model.load_adapter(str(sub.path), adapter_name=f"raw_{idx}", is_trainable=False)
    peft_model.eval()

    with peft_model.disable_adapter():
        base_metrics = evaluate_loaded_model(
            model=peft_model,  # type: ignore[arg-type]
            tokenizer=tokenizer,
            records=eval_records,
            eval_set_sha256=eval_sha,
            max_seq_length=config.evaluation.max_seq_length,
            batch_size=config.evaluation.batch_size,
        )
    live_base_score = base_metrics.eval_score
    report.base_eval_score = live_base_score

    # Evaluate each candidate freshly so spoofed metadata scores cannot bypass the quality gate
    refreshed: list[VerifiedSubmission] = []
    name_by_path: dict[Path, str] = {}
    for idx, sub in enumerate(verified):
        raw_name = f"raw_{idx}"
        name_by_path[sub.path] = raw_name
        peft_model.set_adapter(raw_name)
        cand_m = evaluate_loaded_model(
            model=peft_model,  # type: ignore[arg-type]
            tokenizer=tokenizer,
            records=eval_records,
            eval_set_sha256=eval_sha,
            max_seq_length=config.evaluation.max_seq_length,
            batch_size=config.evaluation.batch_size,
        )
        cand_m.base_eval_score = live_base_score
        cand_m.score_delta = round(cand_m.eval_score - live_base_score, 6)
        new_meta = sub.metadata.model_copy(
            update={
                "eval_score": cand_m.eval_score,
                "eval_details": cand_m.to_details_dict(),
            }
        )
        refreshed.append(
            VerifiedSubmission(path=sub.path, metadata=new_meta, tensor_count=sub.tensor_count)
        )

    eligible, weights, gated_out = compute_adapter_weights(
        refreshed,
        baseline_eval_score=live_base_score,
        quality_gate=quality_gate,
    )
    report.rejected.extend(gated_out)
    if not eligible:
        raise ValueError(
            f"No valid submissions passed quality gate against base score {live_base_score:.4f} "
            f"(rejected: {len(report.rejected)})."
        )

    eligible_names = [name_by_path[sub.path] for sub in eligible]
    methods_to_run: list[MergeMethod] = (
        list(dict.fromkeys(compare_methods)) if compare_methods else [method]
    )

    best_method: MergeMethod = methods_to_run[0]
    best_metrics: EvalMetrics | None = None

    for m in methods_to_run:
        merged_name = f"merged_{m}"
        m_kwargs: dict[str, object] = {}
        if m in ("ties", "dare_ties", "dare_linear"):
            m_kwargs["density"] = density

        torch.manual_seed(config.training.seed)
        peft_model.add_weighted_adapter(
            adapters=eligible_names,
            weights=calibrated_peft_weights(weights, m),
            adapter_name=merged_name,
            combination_type=m,
            **m_kwargs,
        )
        peft_model.set_adapter(merged_name)
        m_metrics = evaluate_loaded_model(
            model=peft_model,  # type: ignore[arg-type]
            tokenizer=tokenizer,
            records=eval_records,
            eval_set_sha256=eval_sha,
            max_seq_length=config.evaluation.max_seq_length,
            batch_size=config.evaluation.batch_size,
        )
        m_metrics.base_eval_score = live_base_score
        m_metrics.score_delta = round(m_metrics.eval_score - live_base_score, 6)

        report.method_comparisons.append(
            MethodEvalResult(
                method=m,
                eval_score=m_metrics.eval_score,
                score_delta=m_metrics.score_delta,
                perplexity=m_metrics.perplexity,
                domain_scores=dict(m_metrics.domain_scores),
            )
        )
        if best_metrics is None or m_metrics.eval_score > best_metrics.eval_score:
            best_metrics = m_metrics
            best_method = m

    assert best_metrics is not None
    report.method = best_method
    report.merged_eval_score = best_metrics.eval_score

    merged_meta = _export_selected_adapter_and_metadata(
        peft_model=peft_model,
        adapter_name=f"merged_{best_method}",
        output_dir=output_dir,
        config=config,
        expected_hash=expected_hash,
        eligible=eligible,
        weights=weights,
        merged_metrics=best_metrics,
    )
    report.total_samples = merged_meta.sample_count
    for sub, w in zip(eligible, weights, strict=True):
        report.accepted.append((sub.path, w, sub.metadata.eval_score))

    if comparison_report_path is not None:
        comparison_report_path.parent.mkdir(parents=True, exist_ok=True)
        comparison_payload = {
            "base_model": config.base_model,
            "config_hash": expected_hash,
            "base_eval_score": live_base_score,
            "selected_best_method": best_method,
            "merged_eval_score": best_metrics.eval_score,
            "accepted_candidates": [
                {
                    "name": p.name,
                    "weight": round(w, 6),
                    "eval_score": sc,
                }
                for p, w, sc in report.accepted
            ],
            "rejected_candidates": [
                {"name": p.name, "reason": r} for p, r in report.rejected
            ],
            "method_comparisons": [
                {
                    "method": res.method,
                    "eval_score": res.eval_score,
                    "score_delta": res.score_delta,
                    "perplexity": res.perplexity,
                    "domain_scores": res.domain_scores,
                }
                for res in report.method_comparisons
            ],
            "created_at": utc_now_iso(),
        }
        comparison_report_path.write_text(
            json.dumps(comparison_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return report
