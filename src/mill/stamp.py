"""Index and run stamps (no grain imports — safe for ingest to depend on)."""

from __future__ import annotations

from typing import Any

from mill.config import Settings

# Bump when normalize/role/header heuristics change chunk text or ids.
INDEX_HYGIENE_VERSION = "1"

# Bump when NFKC / de-hyphen / ligature rules change stored text.
INDEX_NORMALIZER_VERSION = "1"


def index_stamp_for(settings: Settings) -> dict[str, Any]:
    """Fields that invalidate on-disk vectors/chunks (ingest compares this)."""
    return {
        "store_backend": settings.store_backend,
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "collection_name": settings.collection_name,
        "hygiene_version": INDEX_HYGIENE_VERSION,
        "normalizer_version": INDEX_NORMALIZER_VERSION,
        "language_packs": list(settings.language_packs),
        "context_packs": list(settings.context_packs),
    }


def stamp_for(settings: Settings) -> dict[str, Any]:
    """Full Run exhaust stamp (includes query-path knobs that do not re-embed)."""
    return {
        **index_stamp_for(settings),
        "retrieval_backend": "embeddings",
        "reranker_model": settings.reranker_model,
        "llm_stages": list(settings.llm_stages),
        "llm_model": settings.llm_model if settings.llm_stages else None,
    }
