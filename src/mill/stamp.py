"""Index and run stamps (no grain imports — safe for ingest to depend on)."""

from __future__ import annotations

from typing import Any

from mill.config import Settings, parse_pdf_reader_fallback
from mill.models import component_for_model, is_installed, load_components
from mill.version import INDEX_VERSION


# The first pinned sets are the models indexes were already built with. Stamping
# them would force a rebuild for identical models. Never add to this set.
_FIRST_PINS = frozenset(
    {
        "529aba921cb6362dbc816d73c7f7002865cb6f56c00df8a1176d3924e8e7bf43",  # embedding-minilm
        "a864fbe04464e9196a1a0727c7e2079a5b49bc84cb71a16728e5d7926578b78c",  # docling
        "07ad360bd3d6364ce099983d1ecbfe2d88d31f07e32862da076615c68a30ae42",  # marker
    }
)


def _changed_pins(settings: Settings, review_readers: frozenset[str]) -> dict[str, str]:
    """Pinned models behind this index that differ from the first pins."""
    allow, disabled = set(settings.readers or ()), set(settings.readers_disable or ())
    fallback = parse_pdf_reader_fallback(settings.pdf_reader_fallback)
    used = [
        c
        for c in load_components().values()
        if c.role == "reader" and (
            c.name in review_readers
            or (c.name not in disabled and (not allow or c.name in allow or c.name == fallback))
        )
    ]
    embedding = component_for_model(settings.embedding_model, "embedding")
    if embedding is not None:
        used.append(embedding)
    # An optional component that is not installed cannot have shaped the index.
    return {
        c.name: c.digest
        for c in used
        if c.digest not in _FIRST_PINS and (not c.optional or is_installed(c))
    }


def index_stamp_for(
    settings: Settings, *, review_readers: frozenset[str] = frozenset()
) -> dict[str, Any]:
    """Fields that invalidate on-disk vectors/chunks (ingest compares this)."""
    pins = _changed_pins(settings, review_readers)
    return {
        **({"model_pins": pins} if pins else {}),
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
