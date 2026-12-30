"""Append-only turn exhaust under `corpora/<id>/runs/`.

Mill writes Run records. Proof grades them later. No API keys, no full settings.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from mill.config import ROOT, Settings
from mill.stamp import index_stamp_for, stamp_for

RUNS_DIR = ROOT / "data" / "runs"

__all__ = [
    "RUNS_DIR",
    "append_run",
    "citations_from_contexts",
    "index_stamp_for",
    "new_run_id",
    "stamp_for",
]


def new_run_id() -> str:
    return str(uuid4())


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


def corpus_runs_directory(settings: Settings) -> Path:
    from grain.store.corpus import corpus_runs_dir, ensure_corpus_dir, resolve_corpus_id

    corpus_id = resolve_corpus_id(settings)
    return ensure_corpus_dir(corpus_runs_dir(Path(settings.lance_dir), corpus_id))


def append_run(
    record: dict[str, Any],
    directory: Path | None = None,
    settings: Settings | None = None,
) -> Path:
    """Append one JSON object to the corpus run log. Returns the file path."""
    if directory is None:
        if settings is None:
            raise RuntimeError("query logs require a bound corpus")
        directory = corpus_runs_directory(settings)
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    path = directory / f"{day}.jsonl"
    line = json.dumps(record, ensure_ascii=False, default=str)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    os.chmod(path, 0o600)
    return path
