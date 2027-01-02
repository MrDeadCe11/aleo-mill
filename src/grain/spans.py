"""Durable Span ids: content-addressed, locus-aware.

Turn-local E* aliases stay in the graph. Export and resolve use these ids.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


def normalize_source(source: str | Path) -> str:
    """Absolute path string used inside span_id and Chroma metadata."""
    return str(Path(source).resolve())


def span_id(source_key: str, page: int, ordinal: int, text: str) -> str:
    """sha256(source_key, page, ordinal, text) truncated to 16 hex chars (8 bytes)."""
    payload = f"{source_key}\n{int(page)}\n{int(ordinal)}\n{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def source_name(source: str | Path) -> str:
    return Path(str(source)).name


def to_span_ref(hit: dict, *, include_text: bool = False) -> dict[str, Any]:
    """Cheap flour handoff. Omit text unless include_text is set."""
    meta = hit.get("metadata") or {}
    source = meta.get("source") or hit.get("source") or "?"
    page = meta.get("page", hit.get("page"))
    score = hit.get("cosine")
    if score is None:
        score = hit.get("distance")
    out: dict[str, Any] = {
        "id": hit.get("id"),
        "source": source_name(source),
        "path": str(source),
        "score": score,
    }
    source_key = meta.get("source_key") or hit.get("source_key")
    if source_key:
        out["source_key"] = str(source_key)
    corpus_id = meta.get("corpus_id") or hit.get("corpus_id")
    if corpus_id:
        out["corpus_id"] = str(corpus_id)
    if page is not None:
        out["page"] = int(page)
    if include_text:
        out["text"] = hit.get("text") or hit.get("document") or ""
    return out


def to_span(hit: dict) -> dict[str, Any]:
    """Full Span from `resolve()`: text, headings, role. Query JSON stays SpanRef."""
    out = to_span_ref(hit, include_text=True)
    meta = hit.get("metadata") or {}
    raw = hit.get("headings")
    if raw is None:
        raw = meta.get("headings") or []
    headings: list[str] = []
    if isinstance(raw, str):
        if raw.strip():
            headings = [raw.strip()]
    else:
        try:
            headings = [str(item).strip() for item in raw if str(item).strip()]
        except TypeError:
            headings = []
    out["headings"] = headings
    role = meta.get("role") or hit.get("role")
    if role:
        out["role"] = str(role)
    if "expanded_text" in hit:
        out["expanded_text"] = str(hit.get("expanded_text") or "")
    if "expanded_ids" in hit:
        raw_ids = hit.get("expanded_ids") or []
        try:
            out["expanded_ids"] = [str(item) for item in raw_ids if str(item)]
        except TypeError:
            out["expanded_ids"] = []
    if "bbox" in hit:
        out["bbox"] = hit.get("bbox")
    else:
        out["bbox"] = None
    return out


def hits_to_span_refs(
    hits: list[dict],
    *,
    include_text: bool = False,
) -> list[dict[str, Any]]:
    return [to_span_ref(hit, include_text=include_text) for hit in hits]


def durable_ids_for(store: Any, short_ids: list[str]) -> list[str]:
    """Map turn-local E* handles to durable chunk/span ids (order preserved, deduped)."""
    out: list[str] = []
    seen: set[str] = set()
    spans = getattr(store, "spans", {}) or {}
    for sid in short_ids:
        span = spans.get(sid)
        if span is None:
            continue
        chunk_id = span.chunk_id
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        out.append(chunk_id)
    return out
