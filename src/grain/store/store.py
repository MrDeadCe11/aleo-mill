"""SpanStore protocol and corpus open helpers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

from grain.needles.model import Needle
from grain.store.manifest import FileManifest
from mill.config import Settings


class SpanStore(Protocol):
    """Backend contract for persisted spans + files manifest + needles + meta.

    Manifest / needle / meta methods are grouped on one protocol for now; a
    future split is fine if the file grows past ~800 lines after helpers.
    """

    backend: str

    def count(self) -> int: ...

    def existing_ids(self, ids: Sequence[str]) -> set[str]: ...

    def ids_for_source(self, source: str) -> list[str]: ...

    def spans_for_source(self, source: str) -> list[dict[str, Any]]: ...

    def span_at(self, source: str, span_id: str) -> dict[str, Any] | None: ...

    def span_neighbors(
        self,
        source: str,
        locus: tuple[int, int, str],
        *,
        before: bool,
        limit: int,
    ) -> list[dict[str, Any]]: ...

    def list_sources(self) -> set[Path]: ...

    def get_manifest(self, source: str) -> FileManifest | None: ...

    def upsert_manifest(self, entry: FileManifest) -> None: ...

    def delete_manifest(self, source: str) -> None: ...

    def list_manifest(self) -> list[FileManifest]: ...

    def find_manifest_by_sha256(self, sha256: str) -> FileManifest | None: ...

    def manifests_for_sha256(self, sha256: str) -> list[FileManifest]: ...

    def read_stamp(self) -> str | None: ...

    def write_stamp(self, stamp: str) -> None: ...

    def upsert_needles(self, needles: Sequence[Needle]) -> int: ...

    def delete_needles_for_source(self, source: str) -> None: ...

    def delete_needles_for_ids(self, span_ids: Sequence[str]) -> None: ...

    def needle_search(
        self,
        keys: Sequence[str],
        *,
        limit: int = 50,
        truncated: list[str] | None = None,
    ) -> list[dict[str, Any]]: ...

    def clear_needles(self) -> None: ...

    def iter_spans(self) -> Iterable[dict[str, Any]]: ...

    def upsert(
        self,
        chunks: Sequence[dict[str, Any]],
        vectors: Sequence[list[float]],
    ) -> int: ...

    def delete_ids(self, ids: Sequence[str]) -> None: ...

    def delete_source(self, source: str) -> None: ...

    def rebuild(self) -> None: ...

    def vector_search(
        self,
        qvec: list[float],
        *,
        k: int,
        min_cosine: float,
    ) -> list[dict[str, Any]]: ...

    def lexical_search(self, query: str, *, k: int) -> list[dict[str, Any]]: ...

    def exact_search(self, token: str, *, limit: int = 50) -> list[dict[str, Any]]: ...

    def resolve(self, ids: Sequence[str]) -> list[dict[str, Any]]: ...

    def refresh_span_metadata(self, chunks: Sequence[dict[str, Any]]) -> set[str]: ...

    def commit_needles(self) -> None: ...

    def finalize_ingest(self) -> None: ...

    def checkout_latest(self) -> None: ...


def open_store(settings: Settings) -> SpanStore:
    """Open a bound corpus. Missing or incompatible indexes fail closed."""
    if settings.store_backend == "lance":
        from grain.store.corpus import open_corpus_store

        return open_corpus_store(settings, require_roots=False)
    raise ValueError(f"Unsupported store_backend={settings.store_backend!r}")


def open_store_for_write(settings: Settings, *, rebuild: bool = False) -> SpanStore:
    """Initialize an empty corpus when needed, then open it for writes."""
    if settings.store_backend == "lance":
        from grain.store.corpus import open_store_for_write as _open_write

        return _open_write(settings, rebuild=rebuild)
    raise ValueError(f"Unsupported store_backend={settings.store_backend!r}")
