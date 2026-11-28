"""Tests for JSONL schema validation, deduplication, length bounds, and PII/secret filtering."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from crowdlora.clean import clean_jsonl_file, detect_pii, scrub_pii
from crowdlora.config import CleaningSettings
from crowdlora.schema import DatasetRecord


def _valid_record_dict(**overrides: object) -> dict:
    base = {
        "id": "rec-1",
        "lang": "cpp",
        "messages": [
            {"role": "user", "content": "C++でベクターの要素を昇順ソートする方法を教えてください。"},
            {
                "role": "assistant",
                "content": (
                    "標準ライブラリの `std::sort` を使用します。\n"
                    "```cpp\n#include <algorithm>\n#include <vector>\n"
                    "int main() {\n    const int MOD = 1000000007;\n"
                    "    std::vector<int> v = {5, 1, 4, 2};\n"
                    "    std::sort(v.begin(), v.end());\n    return 0;\n}\n```"
                ),
            },
        ],
        "source_url": "https://ja.wikibooks.org/wiki/C%2B%2B",
        "source_name": "cpp_ja_wikibooks",
        "license": "CC-BY-SA-4.0",
    }
    base.update(overrides)
    return base


def test_schema_accepts_valid_record() -> None:
    rec = DatasetRecord.model_validate(_valid_record_dict())
    assert rec.lang == "cpp"
    assert rec.license == "CC-BY-SA-4.0"


@pytest.mark.parametrize(
    "bad_override",
    [
        {"source_url": ""},
        {"source_url": "file:///home/user/secret.txt"},
        {"source_url": "C:\\Users\\Alice\\Documents\\chat.jsonl"},
        {"license": ""},
        {"license": "   "},
        {"messages": [{"role": "user", "content": "assistantターンがない不正データ"}]},
        {"messages": [{"role": "user", "content": "   "}, {"role": "assistant", "content": "ok" * 40}]},
        {"extra_unexpected_field": "not_allowed"},
    ],
)
def test_schema_rejects_invalid_records(bad_override: dict) -> None:
    with pytest.raises(ValidationError):
        DatasetRecord.model_validate(_valid_record_dict(**bad_override))


def test_pii_scrubber_redacts_email_phone_and_addresses_while_keeping_code_constants() -> None:
    sample = (
        "連絡先は taro.yamada+dev@example.co.jp または 090-1234-5678（固定: 03-5555-6789 / ０８０ー１１１１ー２２２２）です。\n"
        "住所は 〒160-0023 東京都新宿区西新宿2-8-1 と 大阪府大阪市北区梅田1丁目2番3号、"
        "米国オフィスは 1600 Amphitheatre Rd., Suite 100 です。\n"
        "C++定数: const long long MOD = 1000000007; const int INF = 998244353;"
    )
    detected = detect_pii(sample)
    assert detected["email"] == 1
    assert detected["phone"] == 3
    assert detected["address"] >= 3

    scrubbed, counts = scrub_pii(sample)
    assert "taro.yamada+dev@example.co.jp" not in scrubbed
    assert "090-1234-5678" not in scrubbed
    assert "03-5555-6789" not in scrubbed
    assert "０８０ー１１１１ー２２２２" not in scrubbed
    assert "160-0023" not in scrubbed
    assert "東京都新宿区西新宿2-8-1" not in scrubbed
    assert "大阪府大阪市北区梅田1丁目2番3号" not in scrubbed
    assert "1600 Amphitheatre Rd." not in scrubbed
    assert "[REDACTED_EMAIL]" in scrubbed
    assert "[REDACTED_PHONE]" in scrubbed
    assert "[REDACTED_ADDRESS]" in scrubbed

    # Critical for C++ / Python training: integer constants must stay intact!
    assert "1000000007" in scrubbed
    assert "998244353" in scrubbed
    assert sum(counts.values()) >= 7


def test_clean_jsonl_pipeline_filters_dedups_pii_and_secrets(tmp_path: Path) -> None:
    settings = CleaningSettings(
        min_text_chars=60,
        max_text_chars=8000,
        pii_mode="redact",
        allowed_licenses=["CC-BY-4.0", "CC-BY-SA-4.0", "ODC-BY-4.0"],
    )

    good_1 = _valid_record_dict(id="good-1")
    duplicate_of_good_1 = _valid_record_dict(id="dup-1")
    too_short = _valid_record_dict(
        id="short-1",
        messages=[
            {"role": "user", "content": "短い質問"},
            {"role": "assistant", "content": "短すぎる回答"},
        ],
    )
    bad_license = _valid_record_dict(id="bad-lic", license="CC-BY-NC-4.0")
    pii_record = _valid_record_dict(
        id="with-pii",
        messages=[
            {"role": "user", "content": "Pythonの例外処理サンプルを教えてください。"},
            {
                "role": "assistant",
                "content": (
                    "担当者 admin@corp.example.jp (080-9876-5432, 東京都千代田区丸の内1-9-1) のサンプル:\n"
                    "```python\ntry:\n    result = 100 / 5\nexcept ZeroDivisionError:\n    result = 0\n```"
                ),
            },
        ],
    )
    leaked_token_record = _valid_record_dict(
        id="secret-leak",
        messages=[
            {"role": "user", "content": "API呼び出し例"},
            {
                "role": "assistant",
                "content": "以下のトークンは絶対に含めてはいけません: ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890abcd " + ("x" * 60),
            },
        ],
    )

    raw_path = tmp_path / "raw.jsonl"
    clean_path = tmp_path / "clean.jsonl"
    lines = [
        json.dumps(good_1, ensure_ascii=False),
        json.dumps(duplicate_of_good_1, ensure_ascii=False),
        json.dumps(too_short, ensure_ascii=False),
        json.dumps(bad_license, ensure_ascii=False),
        json.dumps(pii_record, ensure_ascii=False),
        json.dumps(leaked_token_record, ensure_ascii=False),
        "{corrupted json line",
    ]
    raw_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    stats = clean_jsonl_file(raw_path, clean_path, settings)
    assert stats.total_input == 7
    assert stats.invalid_schema == 1
    assert stats.disallowed_license == 1
    assert stats.too_short_or_long == 1
    assert stats.duplicates_removed == 1
    assert stats.secrets_dropped == 1
    assert stats.pii_records_touched == 1
    assert stats.kept == 2

    out_records = [
        DatasetRecord.model_validate(json.loads(line))
        for line in clean_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(out_records) == 2
    full_dump = clean_path.read_text(encoding="utf-8")
    assert "admin@corp.example.jp" not in full_dump
    assert "080-9876-5432" not in full_dump
    assert "東京都千代田区丸の内1-9-1" not in full_dump
    assert "ghp_" not in full_dump
