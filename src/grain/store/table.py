"""Shared Lance table helpers."""

from __future__ import annotations

_IN_BATCH_SIZE = 500


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"
