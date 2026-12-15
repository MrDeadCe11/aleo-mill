"""Hybrid retrieval: vector top-k + FTS top-k + bounded exact-token hits. No LLM."""

from __future__ import annotations

import re
from pathlib import Path

from grain.embeddings import LocalEmbeddings
from grain.store import SpanStore, open_store
from mill.config import Settings

# 1910.147 and 50-00-0. Replaced by the needles table + extractors in Step 2.
IDENTIFIERS = re.compile(r"\b\d{3,4}\.\d{1,4}\b|\b\d{2,7}-\d{2}-\d\b")


def retrieve(
    settings: Settings,
    question: str,
    *,
    k: int | None = None,
    embeddings: LocalEmbeddings | None = None,
    store: SpanStore | None = None,
) -> list[dict]:
    """Hybrid retrieval: vector top-k + FTS top-k + exact-token hits.

    Pass warmed `embeddings` / `store` from a Mill runtime to avoid reloading
    models or reopening index handles per call.
    """
    emb = embeddings if embeddings is not None else LocalEmbeddings(settings)
    active = store if store is not None else open_store(settings)

    n_results = k if k is not None else settings.top_k
    qvec = emb.embed_query(question)

    hits: list[dict] = []
    seen: set[str] = set()

    for hit in active.vector_search(qvec, k=n_results, min_cosine=settings.min_cosine):
        cid = hit["id"]
        if cid in seen:
            continue
        seen.add(cid)
        hits.append(hit)

    for hit in active.lexical_search(question, k=n_results):
        cid = hit["id"]
        if cid in seen:
            continue
        seen.add(cid)
        hits.append(hit)

    exact_limit = max(n_results * 3, 25)
    for token in IDENTIFIERS.findall(question):
        for hit in active.exact_search(token, limit=exact_limit):
            cid = hit["id"]
            if cid in seen:
                continue
            seen.add(cid)
            hits.append(hit)

    return hits


def passage_label(hit: dict) -> str:
    """Filename and page for one hit. `page` is already 1-based."""
    meta = hit.get("metadata") or {}
    name = Path(str(meta.get("source") or "?")).name
    page = meta.get("page")
    if page is None:
        return name
    return f"{name} p.{int(page)}"


def format_context(hits: list[dict]) -> str:
    blocks = []
    for i, hit in enumerate(hits, 1):
        blocks.append(f"[{i}] source={passage_label(hit)}\n{hit['text']}")
    return "\n\n".join(blocks)


def format_references(hits: list[dict]) -> str:
    """Every passage the answer was allowed to use, in retrieval order."""
    labels: list[str] = []
    for hit in hits:
        label = passage_label(hit)
        if label not in labels:
            labels.append(label)
    if not labels:
        return ""
    lines = "\n".join(f"- {label}" for label in labels)
    return f"\n\nReferences:\n{lines}"
