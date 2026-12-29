"""SpanStore protocol and the LanceStore facade."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

import lancedb
from lancedb.index import FTS

from grain.needles.model import Needle
from grain.store.manifest import FileManifest, ManifestMixin
from grain.store.needles import NeedlesMixin
from grain.store.spans import SpansMixin
from grain.store.table import TableMixin, _sql_quote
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

    def needs_heading_backfill(self) -> bool: ...

    def refresh_span_metadata(self, chunks: Sequence[dict[str, Any]]) -> set[str]: ...

    def commit_needles(self) -> None: ...

    def finalize_ingest(self) -> None: ...

    def checkout_latest(self) -> None: ...


class LanceStore(SpansMixin, ManifestMixin, NeedlesMixin, TableMixin):
    """Embedded LanceDB store: Arrow vectors + native disk-backed FTS + files manifest."""

    backend = "lance"

    def __init__(self, path: Path, table_name: str) -> None:
        self.path = Path(path)
        self.table_name = table_name
        self.files_table_name = f"{table_name}__files"
        self.meta_table_name = f"{table_name}__meta"
        self.needles_table_name = f"{table_name}__needles"
        self._db: lancedb.DBConnection | None = None
        self._table: lancedb.table.Table | None = None
        self._files: lancedb.table.Table | None = None
        self._meta: lancedb.table.Table | None = None
        self._needles: lancedb.table.Table | None = None
        self._fts_ready = False
        self._span_writes = 0

    def delete_source(self, source: str) -> None:
        from grain.structure import delete_sidecars_for_source

        tbl = self._open_table()
        if tbl is not None:
            tbl.delete(f"source = {_sql_quote(source)}")
        self.delete_manifest(source)
        self.delete_needles_for_source(source)
        delete_sidecars_for_source(self.path, source)

    def rebuild(self) -> None:
        from grain.structure import delete_structure_sidecars

        db = self._connect()
        names = self._table_names()
        if self.table_name in names:
            db.drop_table(self.table_name)
        if self.files_table_name in names:
            db.drop_table(self.files_table_name)
        if self.meta_table_name in names:
            db.drop_table(self.meta_table_name)
        if self.needles_table_name in names:
            db.drop_table(self.needles_table_name)
        self._table = None
        self._files = None
        self._meta = None
        self._needles = None
        self._fts_ready = False
        self._span_writes = 0
        delete_structure_sidecars(self.path)

    def finalize_ingest(self) -> None:
        tbl = self._open_table()
        if tbl is not None and tbl.count_rows() > 0:
            self._optimize_table(tbl)
            self._table = None
            tbl = self._open_table()
        if tbl is not None and tbl.count_rows() > 0:
            tbl.create_index(
                "text",
                config=FTS(with_position=True, lower_case=True, remove_stop_words=True),
                replace=True,
            )
            self._fts_ready = True
            self._optimize_table(tbl)
        elif tbl is not None:
            self._prune_empty_table(tbl)
            self._fts_ready = False
        if tbl is not None:
            self._span_writes = 0
            self._table = None
        needles = self._open_needles()
        if needles is not None:
            if needles.count_rows() > 0:
                self._maybe_index_needles_key()
                self._optimize_table(needles)
            else:
                self._prune_empty_table(needles)
            self._needles = None
        files = self._open_files()
        if files is not None:
            self._optimize_table(files)
            self._files = None
        meta = self._open_meta()
        if meta is not None:
            self._optimize_table(meta)
            self._meta = None


def open_store(settings: Settings) -> SpanStore:
    """Open a bound corpus. Missing, legacy, or incompatible indexes fail closed."""
    if settings.store_backend == "lance":
        from grain.store.corpus import open_corpus_store

        return open_corpus_store(settings)
    raise ValueError(f"Unsupported store_backend={settings.store_backend!r}")


def open_store_for_write(settings: Settings, *, rebuild: bool = False) -> SpanStore:
    """Initialize an empty corpus when needed, then open it for writes."""
    if settings.store_backend == "lance":
        from grain.store.corpus import open_store_for_write as _open_write

        return _open_write(settings, rebuild=rebuild)
    raise ValueError(f"Unsupported store_backend={settings.store_backend!r}")
