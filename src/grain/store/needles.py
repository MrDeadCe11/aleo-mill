"""SQLite needle helpers for `state.db`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def needle_fetch_limit(limit: int, *, mult: int, minimum: int) -> int:
    """Rows to read from the needle index before unique-span truncation."""
    return max(int(limit) * int(mult), int(minimum))


def sqlite_needle_source_keys(con) -> set[str]:
    """Independently enumerate needle `source_key` values from `state.db`."""
    rows = con.execute("SELECT DISTINCT source_key FROM needles").fetchall()
    return {str(row[0]) for row in rows if row and row[0]}


def replace_sqlite_needles(
    con,
    rows: Sequence[dict[str, Any]],
    phrases: Sequence[str],
) -> int:
    """Replace `needles` and `needle_phrases` on an open SQLite connection.

    The caller owns the transaction. This does not touch Lance.
    """
    con.execute("DELETE FROM needles")
    con.execute("DELETE FROM needle_phrases")
    written = 0
    seen: set[str] = set()
    for row in rows:
        row_id = str(row.get("id") or "")
        if not row_id or row_id in seen:
            continue
        seen.add(row_id)
        con.execute(
            "INSERT INTO needles ("
            "id, key, raw, kind, span_id, source_key, is_alt, confidence"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                row_id,
                str(row.get("key") or ""),
                str(row.get("raw") or ""),
                str(row.get("kind") or "custom"),
                str(row.get("span_id") or ""),
                str(row.get("source_key") or ""),
                1 if row.get("is_alt") else 0,
                float(row.get("confidence") or 1.0),
            ),
        )
        written += 1
    for key in phrases:
        text = str(key or "").strip()
        if text:
            con.execute("INSERT INTO needle_phrases (key) VALUES (?)", (text,))
    return written
