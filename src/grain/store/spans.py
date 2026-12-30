"""Lance `spans` table: schema, reads, writes, and search."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import lancedb

from grain.store.table import _IN_BATCH_SIZE, _sql_quote


def span_schema(dim: int):
    """Explicit Lance `spans` schema. `dim` is the embedding width, not inferred later."""
    import pyarrow as pa

    width = int(dim)
    if width <= 0:
        raise ValueError(f"span vector dimension must be positive, got {dim!r}")
    return pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("text", pa.string()),
            pa.field("source_key", pa.string()),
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


def lance_select_columns(tbl: lancedb.table.Table, identity: str = "source_key") -> list[str]:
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
