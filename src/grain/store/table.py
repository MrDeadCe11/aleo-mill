"""Shared Lance table helpers for the store mixins."""

from __future__ import annotations

from datetime import timedelta
from typing import Any
import warnings

import lancedb

_IN_BATCH_SIZE = 500


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class TableMixin:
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

    def _prune_empty_table(self, tbl: lancedb.table.Table) -> None:
        # Even with no rows, the latest version can still reference old index
        # files. Drop their metadata before optimizing away prior versions.
        for index in tbl.list_indices():
            tbl.drop_index(index.name)
        self._optimize_table(tbl)
