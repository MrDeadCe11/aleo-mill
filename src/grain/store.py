"""SpanStore seam and LanceStore implementation (LanceDB + native FTS).

All storage access flows through `SpanStore` so future local backends can be
registered in `open_store()` without touching `ingest`, `retrieve`, or `Mill`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Protocol
import warnings

import lancedb
from lancedb.index import FTS

from grain.needles.model import Needle
from mill.config import ROOT, Settings

_SELECT_COLUMNS = ["id", "text", "source", "page", "ordinal", "role", "headings"]
_MANIFEST_COLUMNS = [
    "source",
    "sha256",
    "mtime",
    "size",
    "chunk_count",
    "doc_date",
    "status",
    "duplicate_of",
    "stamp",
    "error",
    "reader",
    "fallback_from",
    "review_tags",
]
_NEEDLE_COLUMNS = [
    "id",
    "key",
    "raw",
    "kind",
    "span_id",
    "source",
    "is_alt",
    "confidence",
]
_IN_BATCH_SIZE = 500


def _manifest_select(tbl: lancedb.table.Table) -> list[str]:
    names = set(tbl.schema.names)
    cols = [c for c in _MANIFEST_COLUMNS if c in names]
    return cols or ["source"]

MANIFEST_STATUS_OK = "ok"
MANIFEST_STATUS_FAILED = "failed"
MANIFEST_STATUS_DUPLICATE = "duplicate"
MANIFEST_STATUS_SKIPPED = "skipped"


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _span_schema(rows: Sequence[dict[str, Any]]):
    import pyarrow as pa

    dim = len(rows[0]["vector"]) if rows else 1
    return pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("text", pa.string()),
            pa.field("source", pa.string()),
            pa.field("page", pa.int64()),
            pa.field("ordinal", pa.int64()),
            pa.field("role", pa.string()),
            pa.field("headings", pa.list_(pa.string())),
            pa.field("vector", pa.list_(pa.float32(), dim)),
        ]
    )


def _resolve_source_path(raw: str) -> Path:
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _normalize_headings(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        return [text] if text else []
    try:
        items = list(raw)
    except TypeError:
        return []
    out: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if text:
            out.append(text)
    return out


def _row_to_hit(
    row: dict[str, Any],
    *,
    distance: float | None = None,
    cosine: float | None = None,
    bm25: float | None = None,
) -> dict[str, Any]:
    headings = _normalize_headings(row.get("headings"))
    hit: dict[str, Any] = {
        "id": str(row["id"]),
        "text": str(row.get("text") or ""),
        "headings": headings,
        "metadata": {
            "source": str(row.get("source") or ""),
            "page": int(row.get("page", 0)),
            "ordinal": int(row.get("ordinal", 0)),
            "role": str(row.get("role") or "body"),
            "headings": headings,
        },
        "distance": distance,
    }
    if cosine is not None:
        hit["cosine"] = cosine
    if bm25 is not None:
        hit["bm25"] = bm25
    return hit


@dataclass(frozen=True)
class FileManifest:
    """Per-source ingest ledger: skip unchanged files; record failures/duplicates."""

    source: str
    sha256: str
    mtime: float
    size: int
    chunk_count: int = 0
    doc_date: str = ""
    status: str = MANIFEST_STATUS_OK
    duplicate_of: str = ""
    stamp: str = ""
    error: str = ""
    reader: str = ""
    fallback_from: str = ""
    review_tags: str = ""

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> FileManifest:
        return cls(
            source=str(row.get("source") or ""),
            sha256=str(row.get("sha256") or ""),
            mtime=float(row.get("mtime") or 0.0),
            size=int(row.get("size") or 0),
            chunk_count=int(row.get("chunk_count") or 0),
            doc_date=str(row.get("doc_date") or ""),
            status=str(row.get("status") or MANIFEST_STATUS_OK),
            duplicate_of=str(row.get("duplicate_of") or ""),
            stamp=str(row.get("stamp") or ""),
            error=str(row.get("error") or ""),
            reader=str(row.get("reader") or ""),
            fallback_from=str(row.get("fallback_from") or ""),
            review_tags=str(row.get("review_tags") or ""),
        )

    def to_row(self) -> dict[str, Any]:
        return asdict(self)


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

    def spans_have_headings(self) -> bool: ...

    def ensure_span_columns(self) -> None: ...

    def refresh_span_metadata(self, chunks: Sequence[dict[str, Any]]) -> set[str]: ...

    def index_needles_key(self) -> None: ...

    def finalize_ingest(self) -> None: ...

    def checkout_latest(self) -> None: ...


class LanceStore:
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

    def _connect(self) -> lancedb.DBConnection:
        if self._db is None:
            self.path.mkdir(parents=True, exist_ok=True)
            self._db = lancedb.connect(str(self.path))
        return self._db

    def _table_names(self) -> set[str]:
        if not self.path.exists() and self._db is None:
            return set()
        listing = self._connect().list_tables()
        names = listing.tables if hasattr(listing, "tables") else list(listing)
        return set(names)

    def _table_exists(self) -> bool:
        return self.table_name in self._table_names()

    def _files_table_exists(self) -> bool:
        return self.files_table_name in self._table_names()

    def _meta_table_exists(self) -> bool:
        return self.meta_table_name in self._table_names()

    def _needles_table_exists(self) -> bool:
        return self.needles_table_name in self._table_names()

    def checkout_latest(self) -> None:
        """Point cached table handles at the newest Lance versions."""
        for attr in ("_table", "_files", "_meta", "_needles"):
            tbl = getattr(self, attr)
            if tbl is None:
                continue
            try:
                tbl.checkout_latest()
            except Exception:
                setattr(self, attr, None)

    def _open_table(self) -> lancedb.table.Table | None:
        if self._table is not None:
            return self._table
        if not self._table_exists():
            return None
        self._table = self._connect().open_table(self.table_name)
        return self._table

    def _open_files(self) -> lancedb.table.Table | None:
        if self._files is not None:
            return self._files
        if not self._files_table_exists():
            return None
        self._files = self._connect().open_table(self.files_table_name)
        return self._files

    def _open_meta(self) -> lancedb.table.Table | None:
        if self._meta is not None:
            return self._meta
        if not self._meta_table_exists():
            return None
        self._meta = self._connect().open_table(self.meta_table_name)
        return self._meta

    def _open_needles(self) -> lancedb.table.Table | None:
        if self._needles is not None:
            return self._needles
        if not self._needles_table_exists():
            return None
        self._needles = self._connect().open_table(self.needles_table_name)
        return self._needles

    def _span_select(self, tbl: lancedb.table.Table) -> list[str]:
        names = set(tbl.schema.names)
        cols = [c for c in _SELECT_COLUMNS if c in names]
        return cols or ["id", "text", "source", "page", "ordinal"]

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

    def spans_for_source(self, source: str) -> list[dict[str, Any]]:
        """Full spans for one source, ordered by page then ordinal."""
        tbl = self._open_table()
        if tbl is None or not source:
            return []
        keys = [source]
        try:
            from grain.spans import normalize_source

            norm = normalize_source(source)
            if norm not in keys:
                keys.append(norm)
        except Exception:
            pass
        rows: list[dict[str, Any]] = []
        select_cols = self._span_select(tbl)
        seen: set[str] = set()
        for key in keys:
            found = (
                tbl.search()
                .where(f"source = {_sql_quote(key)}")
                .select(select_cols)
                .to_list()
            )
            for row in found:
                cid = str(row.get("id") or "")
                if not cid or cid in seen or not row.get("text"):
                    continue
                seen.add(cid)
                rows.append(row)
            if rows:
                break
        hits = [_row_to_hit(row, distance=None) for row in rows]
        hits.sort(
            key=lambda hit: (
                int((hit.get("metadata") or {}).get("page") or 0),
                int((hit.get("metadata") or {}).get("ordinal") or 0),
                str(hit.get("id") or ""),
            )
        )
        return hits

    def list_sources(self) -> set[Path]:
        """Covered sources from the files manifest (ok + duplicate).

        Falls back to scanning span rows when no manifest table exists yet.
        """
        files = self._open_files()
        if files is not None:
            if files.count_rows() == 0:
                return set()
            rows = files.search().select(["source", "status"]).to_list()
            return {
                _resolve_source_path(str(row["source"]))
                for row in rows
                if row.get("source")
                and str(row.get("status") or "")
                in {MANIFEST_STATUS_OK, MANIFEST_STATUS_DUPLICATE}
            }
        tbl = self._open_table()
        if tbl is None or tbl.count_rows() == 0:
            return set()
        col = tbl.search().select(["source"]).to_arrow().column("source").to_pylist()
        return {_resolve_source_path(raw) for raw in col if raw}

    def get_manifest(self, source: str) -> FileManifest | None:
        tbl = self._open_files()
        if tbl is None:
            return None
        rows = (
            tbl.search()
            .where(f"source = {_sql_quote(source)}")
            .select(_manifest_select(tbl))
            .limit(1)
            .to_list()
        )
        if not rows:
            return None
        return FileManifest.from_row(rows[0])

    def _ensure_manifest_columns(self, tbl: lancedb.table.Table) -> lancedb.table.Table:
        missing = [name for name in _MANIFEST_COLUMNS if name not in set(tbl.schema.names)]
        if not missing:
            return tbl
        defaults = {
            "chunk_count": "0",
            "mtime": "0.0",
            "size": "0",
        }
        transforms = {name: defaults.get(name, "''") for name in missing}
        try:
            tbl.add_columns(transforms)
        except Exception:
            return tbl
        self._files = None
        opened = self._open_files()
        return opened if opened is not None else tbl

    def upsert_manifest(self, entry: FileManifest) -> None:
        row = entry.to_row()
        tbl = self._open_files()
        if tbl is None:
            self._files = self._connect().create_table(self.files_table_name, data=[row])
            return
        tbl = self._ensure_manifest_columns(tbl)
        names = set(tbl.schema.names)
        row = {k: v for k, v in row.items() if k in names}
        (
            tbl.merge_insert("source")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute([row])
        )

    def delete_manifest(self, source: str) -> None:
        tbl = self._open_files()
        if tbl is None:
            return
        tbl.delete(f"source = {_sql_quote(source)}")

    def list_manifest(self) -> list[FileManifest]:
        tbl = self._open_files()
        if tbl is None or tbl.count_rows() == 0:
            return []
        rows = tbl.search().select(_manifest_select(tbl)).to_list()
        return [FileManifest.from_row(row) for row in rows if row.get("source")]

    def find_manifest_by_sha256(self, sha256: str) -> FileManifest | None:
        """First ok manifest row with this content hash (canonical duplicate target)."""
        if not sha256:
            return None
        tbl = self._open_files()
        if tbl is None:
            return None
        rows = (
            tbl.search()
            .where(
                f"sha256 = {_sql_quote(sha256)} AND status = {_sql_quote(MANIFEST_STATUS_OK)}"
            )
            .select(_manifest_select(tbl))
            .limit(1)
            .to_list()
        )
        if not rows:
            return None
        return FileManifest.from_row(rows[0])

    def read_stamp(self) -> str | None:
        tbl = self._open_meta()
        if tbl is None:
            return None
        rows = (
            tbl.search()
            .where(f"key = {_sql_quote('stamp')}")
            .select(["value"])
            .limit(1)
            .to_list()
        )
        if not rows:
            return None
        value = rows[0].get("value")
        return str(value) if value else None

    def write_stamp(self, stamp: str) -> None:
        row = {"key": "stamp", "value": str(stamp)}
        tbl = self._open_meta()
        if tbl is None:
            self._meta = self._connect().create_table(self.meta_table_name, data=[row])
            return
        (
            tbl.merge_insert("key")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute([row])
        )

    def _merge_insert_rows(
        self,
        table_attr: str,
        table_name: str,
        key: str,
        rows: list[dict[str, Any]],
    ) -> int:
        """Create table or merge_insert on `key`. Returns row count written."""
        if not rows:
            return 0
        tbl = getattr(self, table_attr)
        if tbl is None:
            opener = {
                "_table": self._open_table,
                "_files": self._open_files,
                "_meta": self._open_meta,
                "_needles": self._open_needles,
            }.get(table_attr)
            if opener is not None:
                opener()
            tbl = getattr(self, table_attr)
        if tbl is None:
            created = self._connect().create_table(table_name, data=rows)
            setattr(self, table_attr, created)
            return len(rows)
        (
            tbl.merge_insert(key)
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(rows)
        )
        return len(rows)

    def upsert_needles(self, needles: Sequence[Needle]) -> int:
        if not needles:
            return 0
        rows = [needle.to_row() for needle in needles if needle.key and needle.span_id]
        if not rows:
            return 0
        # Dedup by row id within the batch.
        by_id = {str(row["id"]): row for row in rows}
        rows = list(by_id.values())
        written = self._merge_insert_rows(
            "_needles", self.needles_table_name, "id", rows
        )
        return written

    def _optimize_table(self, tbl: lancedb.table.Table | None) -> None:
        if tbl is None:
            return
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                tbl.optimize(
                    cleanup_older_than=timedelta(0),
                    delete_unverified=True,
                )
            return
        except Exception:
            pass
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                tbl.optimize(cleanup_older_than=timedelta(0))
            return
        except Exception:
            pass
        try:
            tbl.compact_files()
        except Exception:
            pass

    def _note_span_write(self, tbl: lancedb.table.Table | None) -> None:
        self._span_writes += 1
        if self._span_writes >= 200 and tbl is not None:
            self._optimize_table(tbl)
            self._span_writes = 0
            self._table = None

    def index_needles_key(self) -> None:
        self._maybe_index_needles_key()
        needles = self._open_needles()
        if needles is not None:
            self._optimize_table(needles)
            self._needles = None

    def _maybe_index_needles_key(self) -> None:
        """Best-effort BTree index on needles.key (ignore if unsupported)."""
        tbl = self._open_needles()
        if tbl is None:
            return
        try:
            from lancedb.index import BTree

            tbl.create_index("key", config=BTree(), replace=True)
        except Exception:
            pass

    def delete_needles_for_source(self, source: str) -> None:
        tbl = self._open_needles()
        if tbl is None:
            return
        tbl.delete(f"source = {_sql_quote(source)}")

    def delete_needles_for_ids(self, span_ids: Sequence[str]) -> None:
        tbl = self._open_needles()
        if tbl is None or not span_ids:
            return
        unique = list(dict.fromkeys(str(cid) for cid in span_ids))
        for start in range(0, len(unique), _IN_BATCH_SIZE):
            batch = unique[start : start + _IN_BATCH_SIZE]
            quoted = ", ".join(_sql_quote(cid) for cid in batch)
            tbl.delete(f"span_id IN ({quoted})")

    def needle_search(
        self,
        keys: Sequence[str],
        *,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Resolve spans for matching needle keys (order follows first key hit)."""
        tbl = self._open_needles()
        if tbl is None or not keys or limit <= 0:
            return []
        unique_keys = list(dict.fromkeys(str(k) for k in keys if k))
        if not unique_keys:
            return []
        span_ids: list[str] = []
        seen: set[str] = set()
        for start in range(0, len(unique_keys), _IN_BATCH_SIZE):
            batch = unique_keys[start : start + _IN_BATCH_SIZE]
            quoted = ", ".join(_sql_quote(key) for key in batch)
            rows = (
                tbl.search()
                .where(f"key IN ({quoted})")
                .select(_NEEDLE_COLUMNS)
                .limit(max(limit * 4, 50))
                .to_list()
            )
            # Prefer canonical text hits before OCR alts.
            rows.sort(key=lambda row: (bool(row.get("is_alt")), str(row.get("key") or "")))
            for row in rows:
                sid = str(row.get("span_id") or "")
                if not sid or sid in seen:
                    continue
                seen.add(sid)
                span_ids.append(sid)
                if len(span_ids) >= limit:
                    break
            if len(span_ids) >= limit:
                break
        if not span_ids:
            return []
        hits = self.resolve(span_ids[:limit])
        # Exact identifier match: no vector distance; keep high for filter.
        for hit in hits:
            hit["distance"] = None
            hit.setdefault("needle", True)
        return hits

    def clear_needles(self) -> None:
        if self._needles_table_exists():
            self._connect().drop_table(self.needles_table_name)
        self._needles = None

    def iter_spans(self) -> Iterable[dict[str, Any]]:
        """Yield span rows needed for needle discover/apply (no vectors)."""
        tbl = self._open_table()
        if tbl is None or tbl.count_rows() == 0:
            return
        cols = [
            c
            for c in ("id", "text", "source", "page", "ordinal", "role", "headings")
            if c in set(tbl.schema.names)
        ]
        if "id" not in cols or "text" not in cols:
            return
        for batch in tbl.search().select(cols).to_batches():
            yield from batch.to_pylist()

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
                "role": str(chunk.get("role") or "body"),
                "headings": _normalize_headings(chunk.get("headings")),
                "vector": [float(x) for x in vec],
            }
            for chunk, vec in zip(chunks, vectors)
        ]
        tbl = self._open_table()
        if tbl is None:
            self._table = self._connect().create_table(
                self.table_name, data=rows, schema=_span_schema(rows)
            )
            self._fts_ready = False
        else:
            tbl = self._ensure_span_columns(tbl)
            (
                tbl.merge_insert("id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(rows)
            )
            self._fts_ready = False
            self._note_span_write(tbl)
        return len(rows)

    def spans_have_headings(self) -> bool:
        tbl = self._open_table()
        if tbl is None:
            return True
        return "headings" in set(tbl.schema.names)

    def ensure_span_columns(self) -> None:
        tbl = self._open_table()
        if tbl is not None:
            self._ensure_span_columns(tbl)

    def refresh_span_metadata(self, chunks: Sequence[dict[str, Any]]) -> set[str]:
        """Return existing IDs and update their changed role/headings, without vectors."""
        tbl = self._open_table()
        if tbl is None or not chunks:
            return set()
        tbl = self._ensure_span_columns(tbl)
        desired = {
            str(chunk["id"]): (
                str(chunk.get("role") or "body"),
                tuple(_normalize_headings(chunk.get("headings"))),
            )
            for chunk in chunks
        }
        ids = list(desired)
        found: set[str] = set()
        grouped: dict[tuple[str, tuple[str, ...]], list[str]] = {}
        for start in range(0, len(ids), _IN_BATCH_SIZE):
            batch = ids[start : start + _IN_BATCH_SIZE]
            quoted = ", ".join(_sql_quote(cid) for cid in batch)
            rows = (
                tbl.search()
                .where(f"id IN ({quoted})")
                .select(["id", "role", "headings"])
                .to_list()
            )
            for row in rows:
                cid = str(row["id"])
                found.add(cid)
                prior = (
                    str(row.get("role") or "body"),
                    tuple(_normalize_headings(row.get("headings"))),
                )
                if prior != desired[cid]:
                    grouped.setdefault(desired[cid], []).append(cid)
        for (role, headings), changed in grouped.items():
            for start in range(0, len(changed), _IN_BATCH_SIZE):
                batch = changed[start : start + _IN_BATCH_SIZE]
                quoted = ", ".join(_sql_quote(cid) for cid in batch)
                tbl.update(
                    where=f"id IN ({quoted})",
                    values={"role": role, "headings": list(headings)},
                )
                self._note_span_write(tbl)
        return found

    def _ensure_span_columns(self, tbl: lancedb.table.Table) -> lancedb.table.Table:
        names = set(tbl.schema.names)
        transforms: dict[str, str] = {}
        if "role" not in names:
            transforms["role"] = "'body'"
        if "headings" not in names:
            # Lance SQL can't cast directly to a list. Slice a typed list to empty.
            transforms["headings"] = "array_slice(make_array(CAST('' AS STRING)), 1, 0)"
        if not transforms:
            return tbl
        tbl.add_columns(transforms)
        self._table = None
        opened = self._open_table()
        return opened if opened is not None else tbl

    def delete_ids(self, ids: Sequence[str]) -> None:
        tbl = self._open_table()
        if tbl is None or not ids:
            self.delete_needles_for_ids(ids)
            return
        unique = list(dict.fromkeys(str(cid) for cid in ids))
        for start in range(0, len(unique), _IN_BATCH_SIZE):
            batch = unique[start : start + _IN_BATCH_SIZE]
            quoted = ", ".join(_sql_quote(cid) for cid in batch)
            tbl.delete(f"id IN ({quoted})")
        self.delete_needles_for_ids(unique)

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

    def _prune_empty_table(self, tbl: lancedb.table.Table) -> None:
        # Even with no rows, the latest version can still reference old index
        # files. Drop their metadata before optimizing away prior versions.
        for index in tbl.list_indices():
            tbl.drop_index(index.name)
        self._optimize_table(tbl)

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
            .select([*self._span_select(tbl), "_distance"])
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
                .select([*self._span_select(tbl), "_score"])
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
            .select(self._span_select(tbl))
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
        select_cols = self._span_select(tbl)
        for start in range(0, len(wanted), _IN_BATCH_SIZE):
            batch = wanted[start : start + _IN_BATCH_SIZE]
            quoted = ", ".join(_sql_quote(cid) for cid in batch)
            rows = (
                tbl.search()
                .where(f"id IN ({quoted})")
                .select(select_cols)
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
