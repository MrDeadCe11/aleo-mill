"""SpanStore seam and LanceStore implementation (LanceDB + native FTS).

All storage access flows through `SpanStore` so future local backends can be
registered in `open_store()` without touching `ingest`, `retrieve`, or `Mill`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import lancedb
from lancedb.index import FTS

from mill.config import ROOT, Settings

_SELECT_COLUMNS = ["id", "text", "source", "page", "ordinal"]
_IN_BATCH_SIZE = 500


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _resolve_source_path(raw: str) -> Path:
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _row_to_hit(
    row: dict[str, Any],
    *,
    distance: float | None = None,
    cosine: float | None = None,
    bm25: float | None = None,
) -> dict[str, Any]:
    hit: dict[str, Any] = {
        "id": str(row["id"]),
        "text": str(row.get("text") or ""),
        "metadata": {
            "source": str(row.get("source") or ""),
            "page": int(row.get("page", 0)),
            "ordinal": int(row.get("ordinal", 0)),
        },
        "distance": distance,
    }
    if cosine is not None:
        hit["cosine"] = cosine
    if bm25 is not None:
        hit["bm25"] = bm25
    return hit


class SpanStore(Protocol):
    """Backend contract for persisted spans (vectors + FTS + exact + resolve)."""

    backend: str

    def count(self) -> int: ...

    def existing_ids(self, ids: Sequence[str]) -> set[str]: ...

    def ids_for_source(self, source: str) -> list[str]: ...

    def list_sources(self) -> set[Path]: ...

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

    def finalize_ingest(self) -> None: ...


class LanceStore:
    """Embedded LanceDB store: Arrow vectors + native disk-backed FTS."""

    backend = "lance"

    def __init__(self, path: Path, table_name: str) -> None:
        self.path = Path(path)
        self.table_name = table_name
        self._db: lancedb.DBConnection | None = None
        self._table: lancedb.table.Table | None = None
        self._fts_ready = False

    def _connect(self) -> lancedb.DBConnection:
        if self._db is None:
            self.path.mkdir(parents=True, exist_ok=True)
            self._db = lancedb.connect(str(self.path))
        return self._db

    def _table_exists(self) -> bool:
        if not self.path.exists() and self._db is None:
            return False
        db = self._connect()
        listing = db.list_tables()
        names = listing.tables if hasattr(listing, "tables") else list(listing)
        return self.table_name in names

    def _open_table(self) -> lancedb.table.Table | None:
        if self._table is not None:
            return self._table
        if not self._table_exists():
            return None
        self._table = self._connect().open_table(self.table_name)
        return self._table

    def count(self) -> int:
        tbl = self._open_table()
        if tbl is None:
            return 0
        return int(tbl.count_rows())

    def existing_ids(self, ids: Sequence[str]) -> set[str]:
        tbl = self._open_table()
        if tbl is None or not ids:
            return set()
        found: set[str] = set()
        unique = list(dict.fromkeys(str(cid) for cid in ids))
        for start in range(0, len(unique), _IN_BATCH_SIZE):
            batch = unique[start : start + _IN_BATCH_SIZE]
            quoted = ", ".join(_sql_quote(cid) for cid in batch)
            rows = tbl.search().where(f"id IN ({quoted})").select(["id"]).to_list()
            found.update(str(r["id"]) for r in rows)
        return found

    def ids_for_source(self, source: str) -> list[str]:
        tbl = self._open_table()
        if tbl is None:
            return []
        rows = (
            tbl.search()
            .where(f"source = {_sql_quote(source)}")
            .select(["id"])
            .to_list()
        )
        return [str(r["id"]) for r in rows]

    def list_sources(self) -> set[Path]:
        tbl = self._open_table()
        if tbl is None or tbl.count_rows() == 0:
            return set()
        col = tbl.search().select(["source"]).to_arrow().column("source").to_pylist()
        return {_resolve_source_path(raw) for raw in col if raw}

    def upsert(
        self,
        chunks: Sequence[dict[str, Any]],
        vectors: Sequence[list[float]],
    ) -> int:
        if not chunks:
            return 0
        rows = [
            {
                "id": str(chunk["id"]),
                "text": str(chunk["chunk"]),
                "source": str(chunk["path"]),
                "page": int(chunk["page_number"]),
                "ordinal": int(chunk["ordinal"]),
                "vector": [float(x) for x in vec],
            }
            for chunk, vec in zip(chunks, vectors)
        ]
        tbl = self._open_table()
        if tbl is None:
            self._table = self._connect().create_table(self.table_name, data=rows)
            self._fts_ready = False
        else:
            (
                tbl.merge_insert("id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(rows)
            )
        return len(rows)

    def delete_ids(self, ids: Sequence[str]) -> None:
        tbl = self._open_table()
        if tbl is None or not ids:
            return
        unique = list(dict.fromkeys(str(cid) for cid in ids))
        for start in range(0, len(unique), _IN_BATCH_SIZE):
            batch = unique[start : start + _IN_BATCH_SIZE]
            quoted = ", ".join(_sql_quote(cid) for cid in batch)
            tbl.delete(f"id IN ({quoted})")

    def delete_source(self, source: str) -> None:
        tbl = self._open_table()
        if tbl is None:
            return
        tbl.delete(f"source = {_sql_quote(source)}")

    def rebuild(self) -> None:
        if self._table_exists():
            self._connect().drop_table(self.table_name)
        self._table = None
        self._fts_ready = False

    def finalize_ingest(self) -> None:
        tbl = self._open_table()
        if tbl is None or tbl.count_rows() == 0:
            return
        tbl.create_index(
            "text",
            config=FTS(with_position=True, lower_case=True, remove_stop_words=True),
            replace=True,
        )
        self._fts_ready = True

    def _ensure_fts(self, tbl: lancedb.table.Table) -> None:
        if self._fts_ready:
            return
        try:
            indices = tbl.list_indices()
            if any(
                getattr(idx, "index_type", "") == "FTS"
                or "text" in (getattr(idx, "columns", None) or [])
                for idx in indices
            ):
                self._fts_ready = True
                return
        except Exception:
            pass
        if tbl.count_rows() > 0:
            tbl.create_index(
                "text",
                config=FTS(with_position=True, lower_case=True, remove_stop_words=True),
                replace=True,
            )
            self._fts_ready = True

    def vector_search(
        self,
        qvec: list[float],
        *,
        k: int,
        min_cosine: float,
    ) -> list[dict[str, Any]]:
        tbl = self._open_table()
        if tbl is None or k <= 0 or tbl.count_rows() == 0:
            return []
        rows = (
            tbl.search(qvec)
            .metric("cosine")
            .select([*_SELECT_COLUMNS, "_distance"])
            .limit(k)
            .to_list()
        )
        hits: list[dict[str, Any]] = []
        for row in rows:
            text = row.get("text") or ""
            dist = row.get("_distance")
            if not text or dist is None:
                continue
            cosine = 1.0 - float(dist)
            if cosine < min_cosine:
                continue
            hits.append(_row_to_hit(row, distance=float(dist), cosine=cosine))
        return hits

    def lexical_search(self, query: str, *, k: int) -> list[dict[str, Any]]:
        tbl = self._open_table()
        if tbl is None or k <= 0 or not query.strip() or tbl.count_rows() == 0:
            return []
        self._ensure_fts(tbl)
        try:
            rows = (
                tbl.search(query, query_type="fts")
                .select([*_SELECT_COLUMNS, "_score"])
                .limit(k)
                .to_list()
            )
        except Exception:
            return []
        hits: list[dict[str, Any]] = []
        for row in rows:
            if not row.get("text"):
                continue
            score = row.get("_score")
            hits.append(
                _row_to_hit(
                    row,
                    distance=None,
                    bm25=float(score) if score is not None else 0.0,
                )
            )
        return hits

    def exact_search(self, token: str, *, limit: int = 50) -> list[dict[str, Any]]:
        tbl = self._open_table()
        if tbl is None or not token or limit <= 0 or tbl.count_rows() == 0:
            return []
        rows = (
            tbl.search()
            .where(f"strpos(text, {_sql_quote(token)}) > 0")
            .select(_SELECT_COLUMNS)
            .limit(limit)
            .to_list()
        )
        return [_row_to_hit(row, distance=None) for row in rows if row.get("text")]

    def resolve(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        tbl = self._open_table()
        if tbl is None or not ids:
            return []
        wanted = list(dict.fromkeys(str(cid) for cid in ids))
        by_id: dict[str, dict[str, Any]] = {}
        for start in range(0, len(wanted), _IN_BATCH_SIZE):
            batch = wanted[start : start + _IN_BATCH_SIZE]
            quoted = ", ".join(_sql_quote(cid) for cid in batch)
            rows = (
                tbl.search()
                .where(f"id IN ({quoted})")
                .select(_SELECT_COLUMNS)
                .to_list()
            )
            for row in rows:
                cid = str(row.get("id") or "")
                if cid and row.get("text"):
                    by_id[cid] = _row_to_hit(row, distance=None)
        return [by_id[cid] for cid in wanted if cid in by_id]


def open_store(settings: Settings) -> SpanStore:
    """Construct the active SpanStore for `settings.store_backend`."""
    if settings.store_backend == "lance":
        return LanceStore(settings.lance_dir, settings.collection_name)
    raise ValueError(f"Unsupported store_backend={settings.store_backend!r}")
