"""Dataset validation, deduplication, length filtering, and PII/secret scrubbing."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from crowdlora.config import CleaningSettings
from crowdlora.schema import ChatMessage, DatasetRecord

# 47 Japanese prefectures for street address detection
_JP_PREFECTURES = (
    "北海道|青森県|岩手県|宮城県|秋田県|山形県|福島県|"
    "茨城県|栃木県|群馬県|埼玉県|千葉県|東京都|神奈川県|"
    "新潟県|富山県|石川県|福井県|山梨県|長野県|岐阜県|静岡県|愛知県|"
    "三重県|滋賀県|京都府|大阪府|兵庫県|奈良県|和歌山県|"
    "鳥取県|島根県|岡山県|広島県|山口県|"
    "徳島県|香川県|愛媛県|高知県|"
    "福岡県|佐賀県|長崎県|熊本県|大分県|宮崎県|鹿児島県|沖縄県"
)

EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}\b"
)

# Matches formatted Japanese & international phone numbers while avoiding bare C++/Python integer literals
PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+81[-\s]?\d{1,4}[-\s]?\d{1,4}[-\s]?\d{3,4}"
    r"|0\d{1,4}[-(ー－\s]\d{1,4}[-)ー－\s]\d{3,4}"
    r"|\(0\d{1,4}\)\s*\d{1,4}[-\s]\d{3,4}"
    r"|[０][０-９]{1,4}[ー－\-][０-９]{1,4}[ー－\-][０-９]{3,4}"
    r"|\+\d{1,3}[-\s]\(?\d{2,4}\)?[-\s]\d{3,4}[-\s]\d{3,4}"
    r")(?!\w)"
)

JP_POSTAL_RE = re.compile(r"〒\s*[0-9０-９]{3}[-ー－][0-9０-９]{4}")

JP_ADDRESS_RE = re.compile(
    rf"(?:{_JP_PREFECTURES})"
    r"[^\n\r、。，．,.;:()（）「」『』【】\s]{1,15}?[市区町村郡]"
    r"[^\n\r、。，．,.;:()（）「」『』【】\s]{1,25}?"
    r"(?:[0-9０-９一二三四五六七八九十]+(?:丁目|番地?|号)"
    r"(?:[0-9０-９一二三四五六七八九十\-ー－番地号の]*)"
    r"|[0-9０-９]{1,4}[-ー－][0-9０-９]{1,4}(?:[-ー－][0-9０-９]{1,4})?)"
)

EN_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Z][A-Za-z0-9.\s]{1,30}\s+"
    r"(?:Street|St\.|Avenue|Ave\.|Boulevard|Blvd\.|Road|Rd\.|Lane|Ln\.|Drive|Dr\.)"
    r"(?:\s*,?\s*(?:Apt\.?|Suite|Ste\.?|Unit|#)\s*[A-Za-z0-9-]+)?\b"
)

SECRET_TOKEN_RE = re.compile(
    r"(?:"
    r"ghp_[A-Za-z0-9]{30,}"
    r"|github_pat_[A-Za-z0-9_]{30,}"
    r"|hf_[A-Za-z0-9]{25,}"
    r"|sk-[A-Za-z0-9_-]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r")"
)


@dataclass
class CleanStats:
    total_input: int = 0
    kept: int = 0
    invalid_schema: int = 0
    disallowed_license: int = 0
    too_short_or_long: int = 0
    duplicates_removed: int = 0
    secrets_dropped: int = 0
    pii_records_touched: int = 0
    pii_hits_by_type: dict[str, int] = field(
        default_factory=lambda: {"email": 0, "phone": 0, "address": 0}
    )


def detect_pii(text: str) -> dict[str, int]:
    """Return counts of detected PII categories in text."""
    emails = len(EMAIL_RE.findall(text))
    phones = len(PHONE_RE.findall(text))
    addresses = (
        len(JP_POSTAL_RE.findall(text))
        + len(JP_ADDRESS_RE.findall(text))
        + len(EN_ADDRESS_RE.findall(text))
    )
    return {"email": emails, "phone": phones, "address": addresses}


def has_secret_token(text: str) -> bool:
    return bool(SECRET_TOKEN_RE.search(text))


def scrub_pii(text: str) -> tuple[str, dict[str, int]]:
    """Redact emails, phone numbers, and street addresses from text."""
    counts = {"email": 0, "phone": 0, "address": 0}

    text, n_postal = JP_POSTAL_RE.subn("[REDACTED_ADDRESS]", text)
    text, n_jp_addr = JP_ADDRESS_RE.subn("[REDACTED_ADDRESS]", text)
    text, n_en_addr = EN_ADDRESS_RE.subn("[REDACTED_ADDRESS]", text)
    counts["address"] = n_postal + n_jp_addr + n_en_addr

    text, n_email = EMAIL_RE.subn("[REDACTED_EMAIL]", text)
    counts["email"] = n_email

    text, n_phone = PHONE_RE.subn("[REDACTED_PHONE]", text)
    counts["phone"] = n_phone

    return text, counts


def _fingerprint(record: DatasetRecord) -> str:
    normalized = " ".join(
        f"{m.role}:{m.content.strip()}" for m in record.messages
    )
    normalized = re.sub(r"\s+", " ", normalized).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def clean_record_dict(
    raw: dict,
    settings: CleaningSettings,
    seen_hashes: set[str],
    stats: CleanStats,
) -> DatasetRecord | None:
    """Validate, filter, deduplicate, and PII-clean a single raw record dict."""
    try:
        record = DatasetRecord.model_validate(raw)
    except ValidationError:
        stats.invalid_schema += 1
        return None

    if record.license not in settings.allowed_licenses:
        stats.disallowed_license += 1
        return None

    combined = record.full_text()
    if has_secret_token(combined):
        stats.secrets_dropped += 1
        return None

    assistant_len = len(record.assistant_text().strip())
    total_len = sum(len(m.content.strip()) for m in record.messages)
    if assistant_len < settings.min_text_chars or total_len > settings.max_text_chars:
        stats.too_short_or_long += 1
        return None

    # PII check / redaction
    new_messages: list[ChatMessage] = []
    record_had_pii = False
    for msg in record.messages:
        scrubbed, counts = scrub_pii(msg.content)
        if sum(counts.values()) > 0:
            record_had_pii = True
            for k, v in counts.items():
                stats.pii_hits_by_type[k] += v
        new_messages.append(ChatMessage(role=msg.role, content=scrubbed))

    if record_had_pii:
        stats.pii_records_touched += 1
        if settings.pii_mode == "drop":
            return None
        record = record.model_copy(update={"messages": new_messages})

    fp = _fingerprint(record)
    if fp in seen_hashes:
        stats.duplicates_removed += 1
        return None
    seen_hashes.add(fp)

    stats.kept += 1
    return record


def clean_jsonl_file(
    input_path: Path,
    output_path: Path,
    settings: CleaningSettings,
) -> CleanStats:
    """Read raw JSONL, apply schema/license/length/dedup/PII pipeline, write cleaned JSONL."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")

    stats = CleanStats()
    seen_hashes: set[str] = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        input_path.open("r", encoding="utf-8") as fin,
        output_path.open("w", encoding="utf-8") as fout,
    ):
        for line in fin:
            stripped = line.strip()
            if not stripped:
                continue
            stats.total_input += 1
            try:
                raw = json.loads(stripped)
                if not isinstance(raw, dict):
                    stats.invalid_schema += 1
                    continue
            except json.JSONDecodeError:
                stats.invalid_schema += 1
                continue

            cleaned = clean_record_dict(raw, settings, seen_hashes, stats)
            if cleaned is not None:
                fout.write(json.dumps(cleaned.model_dump(mode="json"), ensure_ascii=False) + "\n")

    return stats
