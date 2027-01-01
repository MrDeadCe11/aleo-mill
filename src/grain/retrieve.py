"""Hybrid retrieval: vector top-k + FTS top-k + needle lookup. No LLM."""

from __future__ import annotations

import inspect
from pathlib import Path

from grain.embeddings import LocalEmbeddings
from grain.needles import (
    NeedleOverrides,
    keys_from_query_with_overrides,
    load_applied_phrases,
    load_overrides,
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
    truncated: list[str] | None = None,
    hygiene=None,
) -> list[dict]:
    """Hybrid retrieval: vector top-k + FTS top-k + indexed needle hits.

    Per-source diversity is applied later (after filter) so exact needle hits
    are not dropped by the raw retrieve merge order.

    Pass warmed `embeddings` / `store` / needle overrides from a Mill runtime
    to avoid reloading models, reopening indexes, or re-parsing YAML per call.
    """
    if k is not None and int(k) < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    active = store if store is not None else open_store(settings)
    if isinstance(active, CorpusStore):
        active.rebind(settings)
    emb = embeddings if embeddings is not None else LocalEmbeddings(settings)

    n_results = k if k is not None else settings.top_k
    probe = n_results + 1 if truncated is not None else n_results
    qvec = emb.embed_query(question)

    hits: list[dict] = []
    seen: set[str] = set()
    by_id: dict[str, dict] = {}

    vector_hits = active.vector_search(
        qvec, k=probe, min_cosine=settings.min_cosine
    )
    if truncated is not None and len(vector_hits) > n_results:
        truncated.append("vector_k")
    for hit in vector_hits[:n_results]:
        cid = hit["id"]
        if cid in seen:
            continue
        seen.add(cid)
        by_id[cid] = hit
        hits.append(hit)

    lexical_hits = active.lexical_search(question, k=probe)
    if truncated is not None and len(lexical_hits) > n_results:
        truncated.append("lexical_k")
    for hit in lexical_hits[:n_results]:
        cid = hit["id"]
        if cid in seen:
            prior = by_id.get(cid)
            if prior is not None and hit.get("bm25") is not None:
                prior["bm25"] = hit["bm25"]
            continue
        seen.add(cid)
        by_id[cid] = hit
        hits.append(hit)

    phrases = (
        needle_phrases
        if needle_phrases is not None
        else load_applied_phrases(settings)
    )
    overrides = (
        needle_overrides
        if needle_overrides is not None
        else load_overrides(settings)
    )
    if hygiene is None:
        from grain.packs import hygiene_from_settings

        hygiene = hygiene_from_settings(settings)
    needle_keys = keys_from_query_with_overrides(
        question,
        phrases=phrases,
        overrides=overrides,
        hygiene=hygiene,
    )
    if needle_keys:
        needle_limit = max(n_results * settings.needle_limit_mult, settings.needle_limit_min)
        needle_hits = _needle_search(
            active, needle_keys, limit=needle_limit, truncated=truncated
        )
        for hit in needle_hits:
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


def _needle_search(store, keys, *, limit: int, truncated: list[str] | None):
    search = store.needle_search
    if truncated is None:
        return search(keys, limit=limit)
    try:
        params = inspect.signature(search).parameters
    except (TypeError, ValueError):
        params = {}
    accepts = "truncated" in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    if accepts:
        return search(keys, limit=limit, truncated=truncated)
    hits = search(keys, limit=limit + 1)
    if len(hits) > limit:
        truncated.append("needle_limit")
    return hits[:limit]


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
