"""Configuration schema, loader, and deterministic config_hash computation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class LoraSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    r: int = Field(gt=0)
    lora_alpha: int = Field(gt=0)
    lora_dropout: float = Field(ge=0.0, lt=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list[str] = Field(min_length=1)


class TrainingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quantization_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True
    max_seq_length: int = Field(default=1024, gt=64)
    per_device_train_batch_size: int = Field(default=2, gt=0)
    gradient_accumulation_steps: int = Field(default=4, gt=0)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    num_train_epochs: float = Field(default=1.0, gt=0.0)
    max_steps: int = -1
    save_steps: int = Field(default=25, gt=0)
    save_total_limit: int = Field(default=3, gt=0)
    logging_steps: int = Field(default=5, gt=0)
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    lr_scheduler_type: str = "cosine"
    seed: int = 42


class CleaningSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_text_chars: int = Field(default=60, gt=0)
    max_text_chars: int = Field(default=16000, gt=0)
    pii_mode: Literal["redact", "drop"] = "redact"
    allowed_licenses: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_bounds(self) -> CleaningSettings:
        if self.min_text_chars >= self.max_text_chars:
            raise ValueError("min_text_chars must be smaller than max_text_chars")
        return self


class SourceEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    kind: Literal["hf_rows", "wikimedia_rest"]
    lang: Literal["cpp", "python", "ja"]
    license: str
    weight: float = Field(gt=0.0)

    # hf_rows fields
    dataset: str | None = None
    dataset_config: str | None = None
    split: str | None = None
    source_url_template: str | None = None

    # wikimedia_rest fields (RFC 9309 robots.txt compliant /api/rest_v1/)
    rest_base_url: str | None = None
    topics: list[str] | None = None

    @model_validator(mode="after")
    def _validate_kind_fields(self) -> SourceEntry:
        if self.kind == "hf_rows" and not (
            self.dataset and self.dataset_config and self.split and self.source_url_template
        ):
            raise ValueError(
                f"hf_rows source '{self.name}' requires dataset, dataset_config, split, source_url_template"
            )
        if self.kind == "wikimedia_rest" and not self.rest_base_url:
            raise ValueError(f"wikimedia_rest source '{self.name}' requires rest_base_url")
        return self


class EvaluationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    eval_file: str = "benchmarks/eval_set.jsonl"
    batch_size: int = Field(default=2, gt=0)
    max_seq_length: int = Field(default=1024, gt=64)
    eval_after_train: bool = True
    max_sample_count_cap: int = Field(default=200, gt=0)
    private_eval_env_var: str = "CROWDLORA_PRIVATE_EVAL_FILE"


class RoundSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int = Field(default=1, ge=1)
    parent_adapter_url: str | None = None
    parent_adapter_sha256: str | None = None
    parent_eval_score: float | None = None
    merge_origin: Literal["zero", "parent_delta"] = "zero"
    max_domain_regression_pct: float = Field(default=1.0, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _validate_parent_fields(self) -> RoundSettings:
        if (
            self.parent_adapter_url
            and not self.parent_adapter_sha256
            and (
                self.parent_adapter_url.startswith(("http://", "https://"))
                or self.parent_adapter_url.endswith(".zip")
            )
        ):
            raise ValueError(
                "round.parent_adapter_sha256 is required whenever round.parent_adapter_url is a URL or .zip"
            )
        if self.merge_origin == "parent_delta" and not self.parent_adapter_url:
            raise ValueError("round.merge_origin='parent_delta' requires round.parent_adapter_url")
        return self


class RepositorySettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    github_repo: str
    submissions_dir: str = "submissions"
    hf_repo: str | None = None
    anonymous_submit_url: str | None = None

    @model_validator(mode="after")
    def _validate_anonymous_url(self) -> RepositorySettings:
        if self.anonymous_submit_url is not None:
            url = self.anonymous_submit_url.strip()
            if not url:
                self.anonymous_submit_url = None
            elif not url.startswith("https://"):
                raise ValueError("repository.anonymous_submit_url must start with 'https://'")
            else:
                self.anonymous_submit_url = url
        return self


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_model: str = Field(min_length=1)
    tokenizer: str = "same_as_base_model"
    lora: LoraSettings
    training: TrainingSettings
    cleaning: CleaningSettings
    sources: list[SourceEntry] = Field(min_length=1)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    round: RoundSettings = Field(default_factory=RoundSettings)
    repository: RepositorySettings

    @property
    def resolved_tokenizer(self) -> str:
        if not self.tokenizer or self.tokenizer == "same_as_base_model":
            return self.base_model
        return self.tokenizer

    @model_validator(mode="after")
    def _validate_source_licenses(self) -> AppConfig:
        allowed = set(self.cleaning.allowed_licenses)
        for src in self.sources:
            if src.license not in allowed:
                raise ValueError(
                    f"Source '{src.name}' uses license '{src.license}' not in cleaning.allowed_licenses"
                )
        return self

    def compute_hash(self) -> str:
        """Compute cross-platform deterministic SHA-256 hash of normalized config."""
        payload = self.model_dump(mode="json")
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"sha256:{digest}"


DEFAULT_CONFIG_PATH = Path("config.yaml")


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> AppConfig:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Invalid YAML root in {cfg_path}: expected mapping")
    return AppConfig.model_validate(raw)
