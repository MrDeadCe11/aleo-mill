"""SpanStore seam and CorpusStore implementation (LanceDB spans + SQLite state).

All storage access flows through `SpanStore` so future local backends can be
registered in `open_store()` without touching `ingest`, `retrieve`, or `Mill`.
"""

from __future__ import annotations

from grain.store.manifest import (
    MANIFEST_STATUS_DUPLICATE,
    MANIFEST_STATUS_FAILED,
    MANIFEST_STATUS_OK,
    MANIFEST_STATUS_SKIPPED,
    FileManifest,
)
from grain.store.corpus import CorpusError, CorpusStore, init_corpus
from grain.store.store import SpanStore, open_store, open_store_for_write

__all__ = [
    "MANIFEST_STATUS_DUPLICATE",
    "MANIFEST_STATUS_FAILED",
    "MANIFEST_STATUS_OK",
    "MANIFEST_STATUS_SKIPPED",
    "CorpusError",
    "CorpusStore",
    "FileManifest",
    "SpanStore",
    "init_corpus",
    "open_store",
    "open_store_for_write",
]
