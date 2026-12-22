"""Index and run stamps (no grain imports — safe for ingest to depend on)."""

from __future__ import annotations

from typing import Any

from mill.config import Settings
from mill.version import INDEX_VERSION


def index_stamp_for(settings: Settings) -> dict[str, Any]:
    """Fields that invalidate on-disk vectors/chunks (ingest compares this)."""
    return {
        "store_backend": settings.store_backend,
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "collection_name": settings.collection_name,
        "index_version": INDEX_VERSION,
        "readers": list(getattr(settings, "readers", ()) or ()),
        "readers_disable": list(getattr(settings, "readers_disable", ()) or ()),
        "pdf_reader_fallback": getattr(settings, "pdf_reader_fallback", "pypdf"),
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
