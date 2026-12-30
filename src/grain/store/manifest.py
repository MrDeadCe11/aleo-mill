"""Document manifest rows stored in `state.db`."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

MANIFEST_STATUS_OK = "ok"
MANIFEST_STATUS_FAILED = "failed"
MANIFEST_STATUS_DUPLICATE = "duplicate"
MANIFEST_STATUS_SKIPPED = "skipped"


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
