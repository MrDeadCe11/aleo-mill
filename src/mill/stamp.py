"""Index and run stamps (no grain imports — safe for ingest to depend on)."""

from __future__ import annotations

from typing import Any

from mill.config import Settings, parse_pdf_reader_fallback
from mill.models import component_for_model, is_installed, load_components
from mill.version import INDEX_VERSION


def _index_pins(settings: Settings, review_readers: frozenset[str]) -> dict[str, str]:
    """Pinned models that shape this index."""
    allow, disabled = set(settings.readers or ()), set(settings.readers_disable or ())
    fallback = parse_pdf_reader_fallback(settings.pdf_reader_fallback)
    used = [
        c
        for c in load_components().values()
        if c.role == "reader" and c.name not in disabled and (
            c.name in review_readers
            or (not allow or c.name in allow or c.name == fallback)
        )
    ]
    embedding = component_for_model(settings.embedding_model, "embedding")
    if embedding is not None:
        used.append(embedding)
    # An optional component that is not installed cannot have shaped the index.
    return {
        c.name: c.digest
        for c in used
        if not c.optional or is_installed(c)
    }


def index_stamp_for(
    settings: Settings, *, review_readers: frozenset[str] = frozenset()
) -> dict[str, Any]:
    """Fields that invalidate on-disk vectors/chunks (ingest compares this)."""
    return {
        "model_pins": _index_pins(settings, review_readers),
        "store_backend": settings.store_backend,
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "collection_name": settings.collection_name,
        "index_version": INDEX_VERSION,
        "readers": list(getattr(settings, "readers", ()) or ()),
        "readers_disable": list(getattr(settings, "readers_disable", ()) or ()),
        "pdf_reader_fallback": getattr(settings, "pdf_reader_fallback", "pypdf"),
        "pdf_reader_preference": list(
            getattr(settings, "pdf_reader_preference", ()) or ()
        ),
        "ocr_languages": getattr(settings, "ocr_languages", "eng"),
        "ocr_dpi": int(getattr(settings, "ocr_dpi", 200) or 200),
        "docling_artifacts_path": getattr(settings, "docling_artifacts_path", ""),
        "unstructured_strategy": getattr(settings, "unstructured_strategy", "auto"),
        "unstructured_languages": getattr(settings, "unstructured_languages", "eng"),
        "mineru_tier": getattr(settings, "mineru_tier", "standard"),
        "mineru_ocr_mode": getattr(settings, "mineru_ocr_mode", "auto"),
        "mineru_image_dir": getattr(settings, "mineru_image_dir", ""),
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
