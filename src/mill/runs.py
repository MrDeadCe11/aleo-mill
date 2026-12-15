"""Append-only turn exhaust under data/runs/.

Mill writes Run records. Proof grades them later. No API keys, no full settings.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from mill.config import ROOT, Settings

RUNS_DIR = ROOT / "data" / "runs"


def new_run_id() -> str:
    return str(uuid4())


def stamp_for(settings: Settings) -> dict[str, Any]:
    return {
        "store_backend": settings.store_backend,
        "retrieval_backend": "embeddings",
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "llm_stages": list(settings.llm_stages),
        "llm_model": settings.llm_model if settings.llm_stages else None,
    }


def citations_from_contexts(contexts: list[dict]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int | None]] = set()
    for hit in contexts:
        meta = hit.get("metadata") or {}
        source = Path(str(meta.get("source") or "?")).name
        page = meta.get("page")
        page_i = int(page) if page is not None else None
        key = (source, page_i)
        if key in seen:
            continue
        seen.add(key)
        cite: dict[str, Any] = {"source": source}
        if page_i is not None:
            cite["page"] = page_i
        out.append(cite)
    return out


def append_run(record: dict[str, Any], directory: Path | None = None) -> Path:
    """Append one JSON object to data/runs/YYYYMMDD.jsonl. Returns the file path."""
    directory = directory or RUNS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    path = directory / f"{day}.jsonl"
    line = json.dumps(record, ensure_ascii=False, default=str)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    return path
