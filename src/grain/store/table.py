"""Shared Lance table helpers: index health, compaction, and version pruning."""

from __future__ import annotations

import warnings
from datetime import timedelta
from typing import Any

_IN_BATCH_SIZE = 500

SPAN_INDEXES = (("text", "FTS"), ("id", "BTREE"), ("source_key", "BTREE"))
COMPACT_SMALL_FRAGMENTS = 16
COMPACT_DELETED_FRACTION = 0.1
# Lance `optimize()` always runs cleanup. A century keeps every version.
_KEEP_ALL_VERSIONS = timedelta(days=36500)
_MATERIALIZE_ALL = {
    "materialize_deletions": True,
    "materialize_deletions_threshold": 0.0,
    "compaction_mode": "reencode",
}
# Lance has no prune-only call. These limits leave compaction nothing to plan.
_NO_COMPACTION = {
    "target_rows_per_fragment": 1,
    "materialize_deletions": False,
    "max_source_bytes": 1,
}
# Lance cleanup never removes a tagged version.
_PIN_TAG = "mill-published"


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _stat(stats: Any, name: str) -> Any:
    return stats.get(name) if isinstance(stats, dict) else getattr(stats, name, None)


def table_shape(tbl) -> tuple[int, int, int]:
    """Return `(live rows, deleted rows still on disk, small fragments)`."""
    stats = tbl.stats()
    fragments = _stat(stats, "fragment_stats") or {}
    return (
        int(_stat(stats, "num_rows") or 0),
        int(_stat(stats, "num_deleted_rows") or 0),
        int(_stat(fragments, "num_small_fragments") or 0),
    )


def indexes_healthy(tbl) -> bool:
    """True when every span index exists and covers all rows. Errors propagate."""
    indices = list(tbl.list_indices())
    if int(tbl.count_rows()) == 0:
        return not indices
    for column, kind in SPAN_INDEXES:
        match = next(
            (
                idx
                for idx in indices
                if column in list(idx.columns or [])
                and str(idx.index_type or "").upper() == kind
            ),
            None,
        )
        if match is None:
            return False
        unindexed = getattr(match, "num_unindexed_rows", None)
        if unindexed is None:
            stats = tbl.index_stats(match.name)
            if stats is None:
                return False
            unindexed = _stat(stats, "num_unindexed_rows")
        if int(unindexed or 0) > 0:
            return False
    return True


def build_indexes(tbl) -> None:
    """Rebuild FTS and scalar indexes from live rows, or drop them when empty."""
    from lancedb.index import FTS, BTree

    if int(tbl.count_rows()) == 0:
        for idx in tbl.list_indices():
            tbl.drop_index(idx.name)
        return
    tbl.create_index(
        "text",
        config=FTS(with_position=True, lower_case=True, remove_stop_words=True),
        replace=True,
    )
    for column, kind in SPAN_INDEXES:
        if kind == "BTREE":
            tbl.create_index(column, config=BTree(), replace=True)


def needs_compaction(tbl) -> bool:
    rows, deleted, small = table_shape(tbl)
    if rows == 0:
        return False
    if small >= COMPACT_SMALL_FRAGMENTS:
        return True
    return deleted > 0 and deleted / (rows + deleted) >= COMPACT_DELETED_FRACTION


def compact_table(tbl) -> None:
    """Rewrite fragments without deleted rows. Keeps every older version."""
    tbl.optimize(
        cleanup_older_than=_KEEP_ALL_VERSIONS,
        compaction_options=dict(_MATERIALIZE_ALL),
    )


def _cleanup(tbl, older_than: timedelta, options: dict | None = None) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        tbl.optimize(
            cleanup_older_than=older_than,
            delete_unverified=True,
            compaction_options=options,
        )


def compact_and_prune(tbl) -> None:
    """Compact and drop every older version in one call. Staged tables only."""
    _cleanup(tbl, timedelta(0))


def release_pinned_version(tbl) -> None:
    if _PIN_TAG in tbl.tags.list():
        tbl.tags.delete(_PIN_TAG)


def prune_versions(tbl, older_than: timedelta | None = None) -> None:
    """Drop versions created before `older_than` ago, or all but the latest.

    The current head is the rollback target, so it survives even if Lance
    writes a new version during cleanup.
    """
    release_pinned_version(tbl)
    tbl.tags.create(_PIN_TAG, int(tbl.version))
    try:
        _cleanup(
            tbl,
            older_than if older_than is not None else timedelta(0),
            dict(_NO_COMPACTION),
        )
    finally:
        release_pinned_version(tbl)


def list_versions(tbl) -> list[tuple[int, float]]:
    """Return `(version, creation epoch seconds)` oldest first."""
    return sorted(
        (int(item["version"]), float(item["timestamp"].timestamp()))
        for item in tbl.list_versions()
    )
