"""Needle table reads and writes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from grain.needles.model import Needle
from grain.store.table import _IN_BATCH_SIZE, _sql_quote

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


def sqlite_needle_source_keys(con) -> set[str]:
    """Independently enumerate needle `source_key` values from `state.db`."""
    rows = con.execute("SELECT DISTINCT source_key FROM needles").fetchall()
    return {str(row[0]) for row in rows if row and row[0]}


class NeedlesMixin:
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

    def commit_needles(self) -> None:
        """Finish a needle write batch: index `key` and compact the table."""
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
