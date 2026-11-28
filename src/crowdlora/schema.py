"""Data schemas for collected JSONL records and submission metadata.json."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message content must not be blank")
        return v


class DatasetRecord(BaseModel):
    """Single JSONL training record with mandatory source_url and license metadata."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    lang: Literal["cpp", "python", "ja"]
    messages: list[ChatMessage] = Field(min_length=2)
    source_url: str = Field(min_length=8)
    source_name: str = Field(min_length=1)
    license: str = Field(min_length=1)
    collected_at: str = Field(default_factory=utc_now_iso)

    @field_validator("source_url")
    @classmethod
    def _validate_http_url(cls, v: str) -> str:
        parsed = urlparse(v.strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"source_url must be a valid http(s) URL, got: {v!r}")
        return v.strip()

    @field_validator("license")
    @classmethod
    def _validate_license_non_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("license must not be blank")
        return cleaned

    @model_validator(mode="after")
    def _validate_conversation_turns(self) -> DatasetRecord:
        roles = [m.role for m in self.messages]
        if "user" not in roles or "assistant" not in roles:
            raise ValueError("messages must include at least one 'user' and one 'assistant' turn")
        if roles[-1] != "assistant":
            raise ValueError("last message in messages must be from 'assistant'")
        return self

    def assistant_text(self) -> str:
        return "\n".join(m.content for m in self.messages if m.role == "assistant")

    def full_text(self) -> str:
        return "\n".join(f"{m.role}: {m.content}" for m in self.messages)


class DataSourceSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_name: str
    license: str
    count: int = Field(gt=0)
    example_urls: list[str] = Field(default_factory=list)


class SubmissionMetadata(BaseModel):
    """Schema for metadata.json included with every submitted or merged adapter."""

    model_config = ConfigDict(extra="forbid")

    config_hash: str = Field(min_length=8)
    base_model: str = Field(min_length=1)
    sample_count: int = Field(gt=0)
    eval_score: float | None = None
    eval_details: dict[str, float] | None = None
    library_versions: dict[str, str]
    sources: list[DataSourceSummary] = Field(min_length=1)
    licenses: list[str] = Field(min_length=1)
    collection_seed: int | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class ReleaseAssetManifest(BaseModel):
    """Lightweight pointer committed to Git PRs; binary weights live in GitHub Releases."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    kind: Literal["adapter", "dataset"]
    submission_id: str = Field(min_length=1)
    asset_filename: Literal["adapter_model.safetensors", "dataset.jsonl"]
    asset_url: str = Field(min_length=16)
    asset_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    asset_size_bytes: int = Field(gt=0)
    release_tag: str = Field(min_length=1)
    config_hash: str = Field(min_length=8)
    created_at: str = Field(default_factory=utc_now_iso)

