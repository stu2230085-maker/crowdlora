"""QLoRA training with fine-grained checkpoint auto-resume and metadata.json output."""

from __future__ import annotations

import importlib.metadata
import json
import platform
from pathlib import Path

from crowdlora import __version__
from crowdlora.config import AppConfig
from crowdlora.schema import (
    DatasetRecord,
    DataSourceSummary,
    SubmissionMetadata,
    utc_now_iso,
)


def _supports_native_bf16() -> bool:
    """Return True only on CUDA GPUs with native BF16 hardware (compute capability >= 8.0)."""
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8 and bool(torch.cuda.is_bf16_supported())


def collect_library_versions() -> dict[str, str]:
    versions: dict[str, str] = {
        "crowdlora": __version__,
        "python": platform.python_version(),
    }
    for pkg in (
        "torch",
        "transformers",
        "peft",
        "trl",
        "bitsandbytes",
        "datasets",
        "accelerate",
        "safetensors",
    ):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def summarize_dataset_records(records: list[DatasetRecord]) -> tuple[list[DataSourceSummary], list[str]]:
    by_source: dict[tuple[str, str], list[str]] = {}
    licenses: set[str] = set()
    for rec in records:
        key = (rec.source_name, rec.license)
        by_source.setdefault(key, [])
        if len(by_source[key]) < 3 and rec.source_url not in by_source[key]:
            by_source[key].append(rec.source_url)
        licenses.add(rec.license)

    counts: dict[tuple[str, str], int] = {}
    for rec in records:
        key = (rec.source_name, rec.license)
        counts[key] = counts.get(key, 0) + 1

    summaries = [
        DataSourceSummary(
            source_name=src_name,
            license=lic,
            count=counts[(src_name, lic)],
            example_urls=urls,
        )
        for (src_name, lic), urls in sorted(by_source.items())
    ]
    return summaries, sorted(licenses)


def load_validated_records(data_path: Path) -> list[DatasetRecord]:
    if not data_path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {data_path}")
    records: list[DatasetRecord] = []
    with data_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            records.append(DatasetRecord.model_validate(raw))
    if not records:
        raise ValueError(f"Training dataset is empty: {data_path}")
    return records


def run_training(
    config: AppConfig,
    data_path: Path,
    output_dir: Path,
    checkpoint_dir: Path | None = None,
    allow_cpu: bool = False,
    max_steps_override: int | None = None,
    run_eval: bool | None = None,
    eval_path: Path | None = None,
) -> Path:
    """Train a QLoRA adapter with checkpoint resume and write safetensors + metadata.json."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    has_cuda = torch.cuda.is_available()
    if not has_cuda and not allow_cpu:
        raise RuntimeError(
            "CUDA GPU was not detected. Use a CUDA GPU / Google Colab T4, "
            "or pass --allow-cpu for local CPU smoke testing."
        )

    records = load_validated_records(data_path)
    config_hash = config.compute_hash()

    default_ckpt_base = (
        Path("work") / "checkpoints"
        if not output_dir.is_absolute()
        else output_dir.parent.parent / "checkpoints"
    )
    ckpt_root = checkpoint_dir or (default_ckpt_base / output_dir.name)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    state_marker = ckpt_root / "crowdlora_train_state.json"

    # Auto-detect valid checkpoint matching current config_hash
    resume_checkpoint: str | None = None
    last_ckpt = get_last_checkpoint(str(ckpt_root))
    if last_ckpt is not None and state_marker.is_file():
        saved_state = json.loads(state_marker.read_text(encoding="utf-8"))
        if saved_state.get("config_hash") == config_hash:
            resume_checkpoint = last_ckpt

    state_marker.write_text(
        json.dumps({"config_hash": config_hash, "base_model": config.base_model}, indent=2),
        encoding="utf-8",
    )

    tokenizer = AutoTokenizer.from_pretrained(config.resolved_tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    native_bf16 = _supports_native_bf16()
    quantization_config = None
    model_kwargs: dict[str, object] = {}

    if has_cuda and config.training.quantization_4bit:
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if native_bf16 else torch.float16
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.training.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=config.training.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["quantization_config"] = quantization_config
        model_kwargs["dtype"] = compute_dtype
        model_kwargs["device_map"] = "auto"
    elif has_cuda:
        model_kwargs["dtype"] = torch.bfloat16 if native_bf16 else torch.float16
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(config.base_model, **model_kwargs)
    model.config.use_cache = False

    peft_config: LoraConfig | None = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        bias=config.lora.bias,
        task_type=config.lora.task_type,
        target_modules=list(config.lora.target_modules),
    )

    if config.round.parent_adapter_url:
        import tempfile

        from peft import PeftModel

        from crowdlora.rounds import prepare_warm_start_adapter, resolve_parent_adapter

        parent_cache = ckpt_root.parent / "parent_cache"
        parent_dir = resolve_parent_adapter(config, cache_dir=parent_cache)
        if parent_dir is not None:
            with tempfile.TemporaryDirectory() as ws_tmp:
                warm_dir = prepare_warm_start_adapter(parent_dir, config=config, dest_dir=Path(ws_tmp))
                model = PeftModel.from_pretrained(model, str(warm_dir), is_trainable=True)
            peft_config = None

    hf_dataset = Dataset.from_list(
        [{"messages": [m.model_dump(mode="json") for m in rec.messages]} for rec in records]
    )

    effective_max_steps = (
        max_steps_override if max_steps_override is not None else config.training.max_steps
    )
    use_bf16 = bool(has_cuda and native_bf16)
    use_fp16 = bool(has_cuda and not use_bf16)

    sft_args = SFTConfig(
        output_dir=str(ckpt_root),
        max_length=config.training.max_seq_length,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        num_train_epochs=config.training.num_train_epochs,
        max_steps=effective_max_steps,
        save_strategy="steps",
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,
        logging_steps=config.training.logging_steps,
        warmup_steps=config.training.warmup_ratio,
        lr_scheduler_type=config.training.lr_scheduler_type,
        seed=config.training.seed,
        bf16=use_bf16,
        fp16=use_fp16,
        use_cpu=not has_cuda,
        activation_checkpointing=has_cuda,
        optim="paged_adamw_8bit" if (has_cuda and config.training.quantization_4bit) else "adamw_torch",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=hf_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train(resume_from_checkpoint=resume_checkpoint)

    # Export clean adapter directory with ONLY safetensors + adapter_config.json + metadata.json
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(output_dir), safe_serialization=True)

    # Keep adapter_model.safetensors compact (<45MB, well under GitHub's 50MB warning limit)
    st_path = output_dir / "adapter_model.safetensors"
    if st_path.is_file() and st_path.stat().st_size > 45 * 1024 * 1024:
        from safetensors.torch import load_file, save_file

        tensors = load_file(str(st_path))
        compact = {
            k: (v.to(torch.bfloat16) if v.dtype == torch.float32 else v)
            for k, v in tensors.items()
        }
        save_file(compact, str(st_path))

    # Evaluate on shared benchmark using the already-loaded model in memory (zero extra model load!)
    eval_score_val: float | None = None
    eval_details_val: dict[str, float] | None = None
    should_eval = config.evaluation.eval_after_train if run_eval is None else run_eval
    if should_eval:
        from crowdlora.evaluate import (
            evaluate_loaded_model,
            load_eval_dataset,
            resolve_eval_path,
        )

        resolved_eval = resolve_eval_path(config, eval_path=eval_path)
        if resolved_eval.is_file():
            eval_records, eval_sha = load_eval_dataset(resolved_eval)
            with trainer.model.disable_adapter():
                base_m = evaluate_loaded_model(
                    model=trainer.model,
                    tokenizer=tokenizer,
                    records=eval_records,
                    eval_set_sha256=eval_sha,
                    max_seq_length=config.evaluation.max_seq_length,
                    batch_size=config.evaluation.batch_size,
                )
            adap_m = evaluate_loaded_model(
                model=trainer.model,
                tokenizer=tokenizer,
                records=eval_records,
                eval_set_sha256=eval_sha,
                max_seq_length=config.evaluation.max_seq_length,
                batch_size=config.evaluation.batch_size,
            )
            adap_m.base_eval_score = base_m.eval_score
            adap_m.score_delta = round(adap_m.eval_score - base_m.eval_score, 6)
            eval_score_val = adap_m.eval_score
            eval_details_val = adap_m.to_details_dict()

    # Try reading collection_seed if present alongside raw/cleaned dataset
    collection_seed: int | None = None
    for candidate_meta in (
        data_path.with_suffix(".collect_meta.json"),
        data_path.parent / "raw.collect_meta.json",
    ):
        if candidate_meta.is_file():
            try:
                collection_seed = json.loads(candidate_meta.read_text(encoding="utf-8")).get("collection_seed")
                break
            except (json.JSONDecodeError, OSError):
                collection_seed = None

    source_summaries, unique_licenses = summarize_dataset_records(records)
    metadata = SubmissionMetadata(
        config_hash=config_hash,
        base_model=config.base_model,
        sample_count=len(records),
        eval_score=eval_score_val,
        eval_details=eval_details_val,
        library_versions=collect_library_versions(),
        sources=source_summaries,
        licenses=unique_licenses,
        collection_seed=collection_seed,
        created_at=utc_now_iso(),
    )

    meta_path = output_dir / "metadata.json"
    meta_path.write_text(
        json.dumps(metadata.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return output_dir
