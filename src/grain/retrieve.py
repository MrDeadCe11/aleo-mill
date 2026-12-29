"""Hybrid retrieval: vector top-k + FTS top-k + needle lookup. No LLM."""

from __future__ import annotations

from pathlib import Path

from grain.embeddings import LocalEmbeddings
from grain.needles import (
    NeedleOverrides,
    keys_from_query_with_overrides,
    load_applied_phrases,
    load_overrides,
    overrides_path,
)
from grain.store import CorpusStore, SpanStore, open_store
from mill.config import Settings


def retrieve(
    settings: Settings,
    question: str,
    *,
    k: int | None = None,
    embeddings: LocalEmbeddings | None = None,
    store: SpanStore | None = None,
    needle_phrases: list[str] | None = None,
    needle_overrides: NeedleOverrides | None = None,
) -> list[dict]:
    """Hybrid retrieval: vector top-k + FTS top-k + indexed needle hits.

    Per-source diversity is applied later (after filter) so exact needle hits
    are not dropped by the raw retrieve merge order.

    Pass warmed `embeddings` / `store` / needle overrides from a Mill runtime
    to avoid reloading models, reopening indexes, or re-parsing YAML per call.
    """
    active = store if store is not None else open_store(settings)
    if isinstance(active, CorpusStore):
        active.rebind(settings)
    emb = embeddings if embeddings is not None else LocalEmbeddings(settings)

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

    phrases = (
        needle_phrases
        if needle_phrases is not None
        else load_applied_phrases(settings)
    )
    overrides = (
        needle_overrides
        if needle_overrides is not None
        else load_overrides(overrides_path(settings))
    )
    needle_keys = keys_from_query_with_overrides(
        question,
        phrases=phrases,
        overrides=overrides,
    )
    if needle_keys:
        needle_limit = max(n_results * 3, 25)
        by_id = {h["id"]: h for h in hits}
        for hit in active.needle_search(needle_keys, limit=needle_limit):
            cid = hit["id"]
            if cid in seen:
                # Exact needle match upgrades an earlier vector/FTS hit.
                prior = by_id.get(cid)
                if prior is not None:
                    prior["needle"] = True
                    prior["distance"] = None
                continue
            seen.add(cid)
            by_id[cid] = hit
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
        body = hit.get("expanded_text") or hit["text"]
        blocks.append(f"[{i}] source={passage_label(hit)}\n{body}")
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
