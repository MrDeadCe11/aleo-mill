"""SpanStore seam and LanceStore implementation (LanceDB + native FTS).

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
from grain.store.store import LanceStore, SpanStore, open_store

__all__ = [
    "MANIFEST_STATUS_DUPLICATE",
    "MANIFEST_STATUS_FAILED",
    "MANIFEST_STATUS_OK",
    "MANIFEST_STATUS_SKIPPED",
    "FileManifest",
    "LanceStore",
    "SpanStore",
    "open_store",
]
