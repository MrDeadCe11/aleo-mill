"""Files manifest and meta stamp, including the span-source fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lancedb

from grain.store.table import _sql_quote
from mill.config import ROOT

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

MANIFEST_STATUS_OK = "ok"
MANIFEST_STATUS_FAILED = "failed"
MANIFEST_STATUS_DUPLICATE = "duplicate"
MANIFEST_STATUS_SKIPPED = "skipped"


def _manifest_select(tbl: lancedb.table.Table) -> list[str]:
    names = set(tbl.schema.names)
    cols = [c for c in _MANIFEST_COLUMNS if c in names]
    return cols or ["source"]


def _resolve_source_path(raw: str) -> Path:
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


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


class ManifestMixin:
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

    def manifests_for_sha256(self, sha256: str) -> list[FileManifest]:
        """All manifest rows with this content hash. Legacy files table lookup."""
        if not sha256:
            return []
        tbl = self._open_files()
        if tbl is None:
            return []
        rows = (
            tbl.search()
            .where(f"sha256 = {_sql_quote(sha256)}")
            .select(_manifest_select(tbl))
            .to_list()
        )
        return [FileManifest.from_row(row) for row in rows if row.get("source")]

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
