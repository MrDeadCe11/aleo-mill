"""Lance `spans` table: schema, reads, writes, and search."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any
import warnings

import lancedb

from grain.store.table import _IN_BATCH_SIZE, _sql_quote


def span_schema(dim: int, *, identity: str = "source"):
    """Explicit Lance `spans` schema. `dim` is the embedding width, not inferred later."""
    import pyarrow as pa

    width = int(dim)
    if width <= 0:
        raise ValueError(f"span vector dimension must be positive, got {dim!r}")
    if identity not in {"source", "source_key"}:
        raise ValueError(f"unsupported span identity column {identity!r}")
    return pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("text", pa.string()),
            pa.field(identity, pa.string()),
            pa.field("page", pa.int64()),
            pa.field("ordinal", pa.int64()),
            pa.field("role", pa.string()),
            pa.field("headings", pa.list_(pa.string())),
            pa.field("vector", pa.list_(pa.float32(), width)),
        ]
    )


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


def lance_source_keys(tbl: lancedb.table.Table) -> set[str]:
    """Independently enumerate `source_key` values from the Lance spans table."""
    if "source_key" not in set(tbl.schema.names):
        return set()
    keys: set[str] = set()
    for batch in tbl.search().select(["source_key"]).to_batches():
        for value in batch.column("source_key").to_pylist():
            key = str(value or "")
            if key:
                keys.add(key)
    return keys


def lance_select_columns(tbl: lancedb.table.Table, identity: str) -> list[str]:
    names = set(tbl.schema.names)
    cols = [
        c
        for c in ("id", "text", identity, "page", "ordinal", "role", "headings")
        if c in names
    ]
    return cols or ["id", "text", identity, "page", "ordinal"]


def table_has_fts(tbl: lancedb.table.Table) -> bool:
    """True when the spans table already has an FTS index. Never builds one."""
    try:
        indices = tbl.list_indices()
    except Exception:
        return False
    return any(
        getattr(idx, "index_type", "") == "FTS"
        or "text" in (getattr(idx, "columns", None) or [])
        for idx in indices
    )


def add_span_rows(tbl: lancedb.table.Table, rows: Sequence[dict[str, Any]], schema) -> None:
    """Append bounded Arrow batches. One Lance version per call, not per row."""
    import pyarrow as pa

    from grain.store.lifecycle import REBUILD_BATCH_SIZE

    if not rows:
        return
    batches = (
        pa.RecordBatch.from_pylist(list(rows[start : start + REBUILD_BATCH_SIZE]), schema=schema)
        for start in range(0, len(rows), REBUILD_BATCH_SIZE)
    )
    tbl.add(pa.RecordBatchReader.from_batches(schema, batches))


def lance_existing_ids(tbl: lancedb.table.Table, ids: Sequence[str]) -> set[str]:
    found: set[str] = set()
    unique = list(dict.fromkeys(str(cid) for cid in ids))
    for start in range(0, len(unique), _IN_BATCH_SIZE):
        batch = unique[start : start + _IN_BATCH_SIZE]
        quoted = ", ".join(_sql_quote(cid) for cid in batch)
        rows = tbl.search().where(f"id IN ({quoted})").select(["id"]).to_list()
        found.update(str(r["id"]) for r in rows)
    return found


def lance_ids_where(tbl: lancedb.table.Table, column: str, value: str) -> list[str]:
    rows = (
        tbl.search()
        .where(f"{column} = {_sql_quote(value)}")
        .select(["id"])
        .to_list()
    )
    return [str(r["id"]) for r in rows]


def lance_rows_where(
    tbl: lancedb.table.Table,
    column: str,
    value: str,
    select: Sequence[str],
) -> list[dict[str, Any]]:
    return (
        tbl.search()
        .where(f"{column} = {_sql_quote(value)}")
        .select(list(select))
        .to_list()
    )


def lance_vector_rows(
    tbl: lancedb.table.Table,
    qvec: list[float],
    *,
    k: int,
    select: Sequence[str],
) -> list[dict[str, Any]]:
    return (
        tbl.search(qvec)
        .metric("cosine")
        .select([*select, "_distance"])
        .limit(k)
        .to_list()
    )


def lance_fts_rows(
    tbl: lancedb.table.Table,
    query: str,
    *,
    k: int,
    select: Sequence[str],
) -> list[dict[str, Any]]:
    return (
        tbl.search(query, query_type="fts")
        .select([*select, "_score"])
        .limit(k)
        .to_list()
    )


def lance_exact_rows(
    tbl: lancedb.table.Table,
    token: str,
    *,
    limit: int,
    select: Sequence[str],
) -> list[dict[str, Any]]:
    return (
        tbl.search()
        .where(f"strpos(text, {_sql_quote(token)}) > 0")
        .select(list(select))
        .limit(limit)
        .to_list()
    )


def lance_rows_for_ids(
    tbl: lancedb.table.Table,
    ids: Sequence[str],
    select: Sequence[str],
) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    wanted = list(dict.fromkeys(str(cid) for cid in ids))
    for start in range(0, len(wanted), _IN_BATCH_SIZE):
        batch = wanted[start : start + _IN_BATCH_SIZE]
        quoted = ", ".join(_sql_quote(cid) for cid in batch)
        rows = (
            tbl.search()
            .where(f"id IN ({quoted})")
            .select(list(select))
            .to_list()
        )
        for row in rows:
            cid = str(row.get("id") or "")
            if cid and row.get("text"):
                by_id[cid] = row
    return by_id


def lance_delete_ids(tbl: lancedb.table.Table, ids: Sequence[str]) -> None:
    unique = list(dict.fromkeys(str(cid) for cid in ids))
    for start in range(0, len(unique), _IN_BATCH_SIZE):
        batch = unique[start : start + _IN_BATCH_SIZE]
        quoted = ", ".join(_sql_quote(cid) for cid in batch)
        tbl.delete(f"id IN ({quoted})")


class SpansMixin:
    def _span_select(self, tbl: lancedb.table.Table) -> list[str]:
        return lance_select_columns(tbl, "source")

    def count(self) -> int:
        tbl = self._open_table()
        if tbl is None:
            return 0
        return int(tbl.count_rows())

    def existing_ids(self, ids: Sequence[str]) -> set[str]:
        tbl = self._open_table()
        if tbl is None or not ids:
            return set()
        return lance_existing_ids(tbl, ids)

    def ids_for_source(self, source: str) -> list[str]:
        tbl = self._open_table()
        if tbl is None:
            return []
        return lance_ids_where(tbl, "source", source)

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
            found = lance_rows_where(tbl, "source", key, select_cols)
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

    def _note_span_write(self, tbl: lancedb.table.Table | None) -> None:
        self._span_writes += 1
        if self._span_writes >= 200 and tbl is not None:
            self._optimize_table(tbl)
            self._span_writes = 0
            self._table = None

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
        if len(chunks) != len(vectors):
            raise ValueError("expected one vector per span")
        if not chunks:
            return 0
        widths = {len(vector) for vector in vectors}
        if len(widths) != 1 or 0 in widths:
            raise ValueError("span vectors must have one common positive dimension")
        (dim,) = widths
        tbl = self._open_table()
        if tbl is not None and tbl.schema.field("vector").type.list_size != dim:
            raise ValueError("span vector dimension does not match the stored schema")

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
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        if tbl is None:
            self._table = self._connect().create_table(
                self.table_name, data=rows, schema=span_schema(dim)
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

    def needs_heading_backfill(self) -> bool:
        """True when stored spans lack headings and files must be re-read.

        Adds missing `role`/`headings` columns on existing Lance tables. Empty
        stores do not need a backfill.
        """
        tbl = self._open_table()
        if tbl is None or tbl.count_rows() == 0:
            return False
        missing = "headings" not in set(tbl.schema.names)
        self._ensure_span_columns(tbl)
        return missing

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
        lance_delete_ids(tbl, ids)
        self.delete_needles_for_ids(ids)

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
        rows = lance_vector_rows(tbl, qvec, k=k, select=self._span_select(tbl))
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
        if not table_has_fts(tbl):
            warnings.warn(
                "span FTS index is missing; using vector and needle search",
                RuntimeWarning,
                stacklevel=2,
            )
            return []
        try:
            rows = lance_fts_rows(tbl, query, k=k, select=self._span_select(tbl))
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
        rows = lance_exact_rows(
            tbl, token, limit=limit, select=self._span_select(tbl)
        )
        return [_row_to_hit(row, distance=None) for row in rows if row.get("text")]

    def resolve(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        tbl = self._open_table()
        if tbl is None or not ids:
            return []
        wanted = list(dict.fromkeys(str(cid) for cid in ids))
        rows = lance_rows_for_ids(tbl, wanted, self._span_select(tbl))
        return [
            _row_to_hit(rows[cid], distance=None) for cid in wanted if cid in rows
        ]
