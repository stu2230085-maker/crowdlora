"""Shared evaluation benchmark runner (C++ / Python / Japanese) for CrowdLoRA."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from crowdlora.config import AppConfig
from crowdlora.schema import DatasetRecord, SubmissionMetadata
from crowdlora.verify import verify_submission_dir

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


@dataclass
class EvalMetrics:
    """Evaluation results on the shared held-out benchmark (higher eval_score is better)."""

    eval_score: float
    loss_total: float
    perplexity: float
    num_samples: int
    total_target_tokens: int
    eval_set_sha256: str
    domain_scores: dict[str, float] = field(default_factory=dict)
    domain_losses: dict[str, float] = field(default_factory=dict)
    domain_sample_losses: dict[str, list[float]] = field(default_factory=dict)
    base_eval_score: float | None = None
    score_delta: float | None = None

    def to_details_dict(self) -> dict[str, float]:
        details: dict[str, float] = {
            "loss_total": round(self.loss_total, 6),
            "perplexity": round(self.perplexity, 6),
            "num_samples": float(self.num_samples),
            "total_target_tokens": float(self.total_target_tokens),
        }
        if self.base_eval_score is not None:
            details["base_eval_score"] = round(self.base_eval_score, 6)
        if self.score_delta is not None:
            details["score_delta"] = round(self.score_delta, 6)
        for lang, sc in sorted(self.domain_scores.items()):
            details[f"score_{lang}"] = round(sc, 6)
        for lang, ls in sorted(self.domain_losses.items()):
            details[f"loss_{lang}"] = round(ls, 6)
        return details


def loss_to_score(loss: float) -> float:
    """Convert cross-entropy loss to bounded [0, 100] score (100 / perplexity)."""
    clamped = max(0.0, min(loss, 50.0))
    return 100.0 * math.exp(-clamped)


def resolve_eval_path(
    config: AppConfig,
    eval_path: Path | None = None,
    config_dir: Path | None = None,
    use_private_env: bool = True,
) -> Path:
    if eval_path is not None:
        return eval_path
    if use_private_env and config.evaluation.private_eval_env_var:
        env_val = os.environ.get(config.evaluation.private_eval_env_var, "").strip()
        if env_val:
            priv_path = Path(env_val)
            if not priv_path.is_file():
                raise FileNotFoundError(
                    f"Private evaluation file configured via {config.evaluation.private_eval_env_var} "
                    f"not found: {priv_path}"
                )
            return priv_path
    rel = Path(config.evaluation.eval_file)
    if rel.is_file():
        return rel
    if config_dir is not None and (config_dir / rel).is_file():
        return config_dir / rel
    repo_candidate = Path(__file__).resolve().parents[2] / rel
    if repo_candidate.is_file():
        return repo_candidate
    return rel


def load_eval_dataset(eval_file: Path) -> tuple[list[DatasetRecord], str]:
    if not eval_file.is_file():
        raise FileNotFoundError(f"Shared evaluation dataset not found: {eval_file}")

    raw_bytes = eval_file.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

    records: list[DatasetRecord] = []
    for line in raw_bytes.decode("utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(DatasetRecord.model_validate(json.loads(stripped)))

    if not records:
        raise ValueError(f"Evaluation dataset is empty: {eval_file}")
    return records, sha256_hex


def _format_and_mask_record(
    record: DatasetRecord,
    tokenizer: PreTrainedTokenizerBase,
    max_seq_length: int,
) -> tuple[list[int], list[int]]:
    """Tokenize conversation and mask non-assistant tokens with -100."""
    msg_dicts = [m.model_dump(mode="json") for m in record.messages]
    assistant_text = record.messages[-1].content

    if getattr(tokenizer, "chat_template", None):
        full_text = str(
            tokenizer.apply_chat_template(
                msg_dicts,
                tokenize=False,
                add_generation_prompt=False,
            )
        )
    else:
        full_text = "\n".join(f"{m.role}: {m.content}" for m in record.messages)

    idx = full_text.rfind(assistant_text)
    prefix_text = full_text[:idx] if idx > 0 else ""

    full_ids: list[int] = list(
        tokenizer.encode(full_text, add_special_tokens=False, truncation=True, max_length=max_seq_length)
    )
    prefix_ids: list[int] = (
        list(tokenizer.encode(prefix_text, add_special_tokens=False, truncation=True, max_length=max_seq_length))
        if prefix_text
        else []
    )

    # Ensure at least 1 unmasked target token even if prompt is near max_seq_length
    if len(full_ids) < 2:
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        full_ids = [*full_ids, eos_id]
    prompt_len = min(len(prefix_ids), len(full_ids) - 1)

    labels = [-100] * prompt_len + full_ids[prompt_len:]
    return full_ids, labels


def evaluate_loaded_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    records: list[DatasetRecord],
    eval_set_sha256: str,
    max_seq_length: int = 1024,
    batch_size: int = 2,
) -> EvalMetrics:
    """Compute exact assistant-token cross-entropy loss, perplexity, and domain scores."""
    import torch
    import torch.nn.functional as F

    was_training = model.training
    model.eval()

    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    total_nll = 0.0
    total_tokens = 0
    domain_nll: dict[str, float] = {}
    domain_tokens: dict[str, int] = {}
    domain_sample_losses: dict[str, list[float]] = {}

    tokenized = [_format_and_mask_record(rec, tokenizer, max_seq_length) for rec in records]

    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch_recs = records[start : start + batch_size]
            batch_toks = tokenized[start : start + batch_size]
            max_len = max(len(ids) for ids, _ in batch_toks)

            input_ids_rows: list[list[int]] = []
            attn_mask_rows: list[list[int]] = []
            labels_rows: list[list[int]] = []

            for ids, lbls in batch_toks:
                pad_len = max_len - len(ids)
                input_ids_rows.append(ids + [pad_id] * pad_len)
                attn_mask_rows.append([1] * len(ids) + [0] * pad_len)
                labels_rows.append(lbls + [-100] * pad_len)

            input_ids = torch.tensor(input_ids_rows, dtype=torch.long, device=device)
            attention_mask = torch.tensor(attn_mask_rows, dtype=torch.long, device=device)
            labels = torch.tensor(labels_rows, dtype=torch.long, device=device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits.float()

            # Autoregressive next-token shift
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            per_token_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shift_labels.size(0), shift_labels.size(1))

            valid_mask = shift_labels.ne(-100)
            for row_idx, rec in enumerate(batch_recs):
                row_tokens = int(valid_mask[row_idx].sum().item())
                if row_tokens == 0:
                    continue
                row_nll = float(per_token_loss[row_idx][valid_mask[row_idx]].sum().item())
                total_nll += row_nll
                total_tokens += row_tokens
                domain_nll[rec.lang] = domain_nll.get(rec.lang, 0.0) + row_nll
                domain_tokens[rec.lang] = domain_tokens.get(rec.lang, 0) + row_tokens
                domain_sample_losses.setdefault(rec.lang, []).append(row_nll / row_tokens)

    if was_training:
        model.train()

    if total_tokens == 0:
        raise RuntimeError("Evaluation produced 0 valid assistant target tokens")

    mean_loss = total_nll / total_tokens
    ppl = math.exp(min(mean_loss, 50.0))
    overall_score = loss_to_score(mean_loss)

    domain_losses = {
        lang: nll / domain_tokens[lang]
        for lang, nll in domain_nll.items()
        if domain_tokens.get(lang, 0) > 0
    }
    domain_scores = {lang: loss_to_score(ls) for lang, ls in domain_losses.items()}

    return EvalMetrics(
        eval_score=round(overall_score, 6),
        loss_total=round(mean_loss, 6),
        perplexity=round(ppl, 6),
        num_samples=len(records),
        total_target_tokens=total_tokens,
        eval_set_sha256=eval_set_sha256,
        domain_scores={k: round(v, 6) for k, v in domain_scores.items()},
        domain_losses={k: round(v, 6) for k, v in domain_losses.items()},
        domain_sample_losses=domain_sample_losses,
    )


def load_base_model_for_eval(
    config: AppConfig,
    allow_cpu: bool = False,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load base model + tokenizer once for deterministic evaluation."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    has_cuda = torch.cuda.is_available()
    if not has_cuda and not allow_cpu:
        raise RuntimeError(
            "CUDA GPU was not detected for evaluation. Use a GPU / Google Colab T4, "
            "or pass --allow-cpu for local CPU evaluation."
        )

    tokenizer = AutoTokenizer.from_pretrained(config.resolved_tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    native_bf16 = (
        has_cuda
        and torch.cuda.get_device_capability(0)[0] >= 8
        and bool(torch.cuda.is_bf16_supported())
    )
    model_kwargs: dict[str, object] = {}
    if has_cuda and config.training.quantization_4bit:
        from transformers import BitsAndBytesConfig

        compute_dtype: torch.dtype = torch.bfloat16 if native_bf16 else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.training.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=config.training.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["dtype"] = compute_dtype
        model_kwargs["device_map"] = "auto"
    elif has_cuda:
        model_kwargs["dtype"] = torch.bfloat16 if native_bf16 else torch.float16
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(config.base_model, **model_kwargs)
    model.eval()
    return model, tokenizer


def update_submission_metadata_eval(adapter_dir: Path, metrics: EvalMetrics) -> None:
    """Persist eval_score and eval_details into adapter_dir/metadata.json."""
    meta_path = adapter_dir / "metadata.json"
    if not meta_path.is_file():
        return
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    meta = SubmissionMetadata.model_validate(raw)
    updated = meta.model_copy(
        update={
            "eval_score": round(metrics.eval_score, 6),
            "eval_details": metrics.to_details_dict(),
        }
    )
    meta_path.write_text(
        json.dumps(updated.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_evaluation(
    config: AppConfig,
    adapter_dir: Path | None = None,
    eval_path: Path | None = None,
    allow_cpu: bool = False,
    update_metadata: bool = False,
    config_dir: Path | None = None,
) -> EvalMetrics:
    """Evaluate base model alone or compare adapter vs base model in a single model load."""
    from peft import PeftModel

    resolved_eval = resolve_eval_path(config, eval_path=eval_path, config_dir=config_dir)
    records, eval_sha = load_eval_dataset(resolved_eval)

    if adapter_dir is not None:
        # Enforce strict security check before loading any adapter weights!
        verify_submission_dir(adapter_dir, config=config, allow_merged_alpha=True)

    base_model, tokenizer = load_base_model_for_eval(config, allow_cpu=allow_cpu)

    if adapter_dir is None:
        return evaluate_loaded_model(
            model=base_model,
            tokenizer=tokenizer,
            records=records,
            eval_set_sha256=eval_sha,
            max_seq_length=config.evaluation.max_seq_length,
            batch_size=config.evaluation.batch_size,
        )

    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
    peft_model.eval()

    with peft_model.disable_adapter():
        base_metrics = evaluate_loaded_model(
            model=peft_model,  # type: ignore[arg-type]
            tokenizer=tokenizer,
            records=records,
            eval_set_sha256=eval_sha,
            max_seq_length=config.evaluation.max_seq_length,
            batch_size=config.evaluation.batch_size,
        )

    adapter_metrics = evaluate_loaded_model(
        model=peft_model,  # type: ignore[arg-type]
        tokenizer=tokenizer,
        records=records,
        eval_set_sha256=eval_sha,
        max_seq_length=config.evaluation.max_seq_length,
        batch_size=config.evaluation.batch_size,
    )
    adapter_metrics.base_eval_score = base_metrics.eval_score
    adapter_metrics.score_delta = round(adapter_metrics.eval_score - base_metrics.eval_score, 6)

    if update_metadata:
        update_submission_metadata_eval(adapter_dir, adapter_metrics)

    return adapter_metrics
