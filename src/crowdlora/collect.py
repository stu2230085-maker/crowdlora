"""Distributed randomized collection of C++, Python, and Japanese training data."""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from urllib.parse import quote

from crowdlora.config import AppConfig, SourceEntry
from crowdlora.robots import PoliteHttpClient
from crowdlora.schema import ChatMessage, DatasetRecord, utc_now_iso

HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"


def _strip_think_tags(text: str, max_think_chars: int = 800) -> str:
    """Keep concise reasoning or extract clean final answer if reasoning block is huge."""
    match = re.match(r"^\s*<think>(.*?)</think>\s*(.*)$", text, flags=re.DOTALL)
    if not match:
        return text.strip()
    think_body, answer_body = match.group(1).strip(), match.group(2).strip()
    if not answer_body:
        return text.strip()
    if len(think_body) > max_think_chars:
        return answer_body
    return f"<think>\n{think_body}\n</think>\n\n{answer_body}"


def _convert_hf_row(src: SourceEntry, row: dict, row_idx: int, max_chars: int) -> DatasetRecord | None:
    """Convert a source-specific HF row into a unified DatasetRecord."""
    ds = src.dataset or ""
    collected_at = utc_now_iso()

    if ds == "open-r1/codeforces-cots":
        problem = str(row.get("problem") or row.get("description") or "").strip()
        accepted = row.get("accepted_solutions") or []
        generation = str(row.get("generation") or "").strip()
        code_fence = "python" if src.lang == "python" else "cpp"
        sys_prompt = (
            "あなたはPythonとアルゴリズムに精通したプログラミングアシスタントです。"
            if src.lang == "python"
            else "あなたはC++とアルゴリズムに精通したプログラミングアシスタントです。"
        )
        answer = ""
        if generation and "```" in generation:
            answer = _strip_think_tags(generation)
        elif isinstance(accepted, list) and accepted:
            first_code = accepted[0].get("code") if isinstance(accepted[0], dict) else ""
            if first_code:
                editorial = str(row.get("editorial") or "").strip()
                prefix = f"{editorial[:1200]}\n\n" if editorial else ""
                answer = f"{prefix}```{code_fence}\n{str(first_code).strip()}\n```"
        if not problem or not answer:
            return None
        if len(problem) + len(answer) > max_chars:
            answer = answer[: max(200, max_chars - len(problem) - 200)]
        contest_id = row.get("contest_id")
        index = row.get("index")
        source_url = (
            f"https://huggingface.co/datasets/open-r1/codeforces-cots?row={row_idx}"
            if not (contest_id and index)
            else f"https://huggingface.co/datasets/open-r1/codeforces-cots/viewer/{src.dataset_config}/{src.split}?row={row_idx}"
        )
        return DatasetRecord(
            id=f"{src.name}:{row_idx}",
            lang=src.lang,
            messages=[
                ChatMessage(role="system", content=sys_prompt),
                ChatMessage(role="user", content=problem),
                ChatMessage(role="assistant", content=answer),
            ],
            source_url=source_url,
            source_name=src.name,
            license=src.license,
            collected_at=collected_at,
        )

    if ds == "nvidia/OpenCodeInstruct":
        prompt = str(row.get("input") or "").strip()
        output = str(row.get("output") or "").strip()
        if not prompt or not output:
            return None
        if len(prompt) + len(output) > max_chars:
            return None
        rec_id = str(row.get("id") or row_idx)
        return DatasetRecord(
            id=f"{src.name}:{rec_id}",
            lang="python",
            messages=[
                ChatMessage(
                    role="system",
                    content="あなたはPythonソフトウェア開発に精通したプログラミングアシスタントです。",
                ),
                ChatMessage(role="user", content=prompt),
                ChatMessage(role="assistant", content=output),
            ],
            source_url=f"https://huggingface.co/datasets/nvidia/OpenCodeInstruct/viewer/{src.dataset_config}/{src.split}?row={row_idx}",
            source_name=src.name,
            license=src.license,
            collected_at=collected_at,
        )

    if ds == "wikimedia/wikipedia":
        title = str(row.get("title") or "").strip()
        text = str(row.get("text") or "").strip()
        url = str(row.get("url") or "").strip()
        if not title or len(text) < 120 or not url.startswith("http"):
            return None
        # Keep informative opening paragraphs bounded to max_chars
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 30]
        excerpt = "\n\n".join(paragraphs[:4]).strip() or text[:2500].strip()
        excerpt = excerpt[: min(3000, max_chars - 300)]
        return DatasetRecord(
            id=f"{src.name}:{row.get('id', row_idx)}",
            lang="ja",
            messages=[
                ChatMessage(
                    role="system",
                    content="あなたは正確でわかりやすい日本語で解説する知識アシスタントです。",
                ),
                ChatMessage(role="user", content=f"「{title}」についてわかりやすく説明してください。"),
                ChatMessage(role="assistant", content=excerpt),
            ],
            source_url=url,
            source_name=src.name,
            license=src.license,
            collected_at=collected_at,
        )

    if ds == "llm-jp/llm-jp-instructions":
        prompt = str(row.get("text") or "").strip()
        output = str(row.get("output") or "").strip()
        if not prompt or not output:
            return None
        rec_id = str(row.get("ID") or row_idx)
        return DatasetRecord(
            id=f"{src.name}:{rec_id}",
            lang="ja",
            messages=[
                ChatMessage(
                    role="system",
                    content="あなたは丁寧で論理的な日本語アシスタントです。",
                ),
                ChatMessage(role="user", content=prompt),
                ChatMessage(role="assistant", content=output[: max_chars - len(prompt) - 200]),
            ],
            source_url=f"https://huggingface.co/datasets/llm-jp/llm-jp-instructions/viewer/{src.dataset_config}/{src.split}?row={row_idx}",
            source_name=src.name,
            license=src.license,
            collected_at=collected_at,
        )

    # Generic fallback for any additional hf_rows source added to config.yaml
    prompt = str(row.get("instruction") or row.get("input") or row.get("prompt") or row.get("question") or "").strip()
    output = str(row.get("output") or row.get("response") or row.get("solution") or row.get("text") or "").strip()
    if not prompt or not output:
        return None
    base_url = (src.source_url_template or f"https://huggingface.co/datasets/{ds}").rstrip("/")
    return DatasetRecord(
        id=f"{src.name}:{row_idx}",
        lang=src.lang,
        messages=[
            ChatMessage(role="user", content=prompt[: max_chars // 2]),
            ChatMessage(role="assistant", content=output[: max_chars // 2]),
        ],
        source_url=f"{base_url}?row={row_idx}",
        source_name=src.name,
        license=src.license,
        collected_at=collected_at,
    )


def _collect_from_hf_rows(
    client: PoliteHttpClient,
    src: SourceEntry,
    target_count: int,
    rng: random.Random,
    max_chars: int,
) -> list[DatasetRecord]:
    if target_count <= 0:
        return []

    # Probe dataset size first
    probe = client.get_json(
        f"{HF_DATASETS_SERVER}/rows",
        params={
            "dataset": src.dataset or "",
            "config": src.dataset_config or "",
            "split": src.split or "",
            "offset": 0,
            "length": 1,
        },
    )
    total_rows = int(probe.get("num_rows_total") or 1000)
    batch_len = min(100, max(target_count * 2, 10), total_rows)
    max_offset = max(0, total_rows - batch_len)
    start_offset = rng.randint(0, max_offset) if max_offset > 0 else 0

    data = client.get_json(
        f"{HF_DATASETS_SERVER}/rows",
        params={
            "dataset": src.dataset or "",
            "config": src.dataset_config or "",
            "split": src.split or "",
            "offset": start_offset,
            "length": batch_len,
        },
    )
    rows = data.get("rows") or []
    rng.shuffle(rows)

    records: list[DatasetRecord] = []
    for item in rows:
        if len(records) >= target_count:
            break
        row_idx = int(item.get("row_idx", start_offset))
        row_dict = item.get("row") or {}
        rec = _convert_hf_row(src, row_dict, row_idx=row_idx, max_chars=max_chars)
        if rec is not None:
            records.append(rec)
    return records


def _collect_from_wikimedia_rest(
    client: PoliteHttpClient,
    src: SourceEntry,
    target_count: int,
    rng: random.Random,
    max_chars: int,
) -> list[DatasetRecord]:
    if target_count <= 0 or not src.rest_base_url:
        return []

    base = src.rest_base_url.rstrip("/")
    topics = list(src.topics or [])
    rng.shuffle(topics)
    records: list[DatasetRecord] = []
    lang_label = "C++" if src.lang == "cpp" else ("Python" if src.lang == "python" else "日本語")

    max_attempts = len(topics) if topics else target_count * 3
    for idx in range(max_attempts):
        if len(records) >= target_count:
            break
        if topics:
            encoded = quote(topics[idx], safe="")
            endpoint = f"{base}/page/summary/{encoded}"
        else:
            endpoint = f"{base}/page/random/summary"

        data = client.get_json(endpoint)
        title = str(data.get("title") or "").strip()
        extract = str(data.get("extract") or "").strip()
        pageid = data.get("pageid")
        page_url = (
            data.get("content_urls", {}).get("desktop", {}).get("page")
            or f"https://ja.wikipedia.org/wiki/{quote(title.replace(' ', '_'), safe='/:')}"
        )
        if not title or len(extract) < 65 or not str(page_url).startswith("http"):
            continue

        trimmed = extract[: min(3000, max_chars - 300)].strip()
        user_q = (
            f"{lang_label}に関する「{title}」についてわかりやすく解説してください。"
            if src.lang in ("cpp", "python")
            else f"「{title}」についてわかりやすく説明してください。"
        )
        records.append(
            DatasetRecord(
                id=f"{src.name}:{pageid or title}",
                lang=src.lang,
                messages=[
                    ChatMessage(
                        role="system",
                        content=f"あなたは{lang_label}の知識を日本語で正確に解説するアシスタントです。",
                    ),
                    ChatMessage(role="user", content=user_q),
                    ChatMessage(role="assistant", content=trimmed),
                ],
                source_url=str(page_url),
                source_name=src.name,
                license=src.license,
                collected_at=utc_now_iso(),
            )
        )

    return records


def collect_dataset(
    config: AppConfig,
    output_path: Path,
    total_samples: int = 60,
    seed: int | None = None,
) -> tuple[int, int, dict[str, int]]:
    """Collect license-verified C++, Python, and Japanese records into JSONL.

    Returns (written_count, effective_seed, counts_by_source).
    """
    if total_samples <= 0:
        raise ValueError("total_samples must be > 0")

    effective_seed = seed if seed is not None else random.SystemRandom().randint(1, 2**31 - 1)
    rng = random.Random(effective_seed)

    total_weight = sum(s.weight for s in config.sources)
    collected: list[DatasetRecord] = []
    counts_by_source: dict[str, int] = {}

    with PoliteHttpClient(min_interval_sec=0.4) as client:
        for src in config.sources:
            quota = max(1, math.ceil(total_samples * (src.weight / total_weight)))
            if src.kind == "hf_rows":
                recs = _collect_from_hf_rows(
                    client, src, quota, rng=rng, max_chars=config.cleaning.max_text_chars
                )
            elif src.kind == "wikimedia_rest":
                recs = _collect_from_wikimedia_rest(
                    client, src, quota, rng=rng, max_chars=config.cleaning.max_text_chars
                )
            else:
                recs = []
            counts_by_source[src.name] = len(recs)
            collected.extend(recs)

    rng.shuffle(collected)
    collected = collected[:total_samples]

    # Recompute exact final counts after trimming to total_samples
    final_counts: dict[str, int] = {}
    for rec in collected:
        final_counts[rec.source_name] = final_counts.get(rec.source_name, 0) + 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fout:
        for rec in collected:
            fout.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")

    # Save collection seed sidecar so train can record seed in metadata.json
    manifest_path = output_path.with_suffix(".collect_meta.json")
    manifest_path.write_text(
        json.dumps(
            {
                "collection_seed": effective_seed,
                "written_count": len(collected),
                "counts_by_source": final_counts,
                "collected_at": utc_now_iso(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return len(collected), effective_seed, final_counts
