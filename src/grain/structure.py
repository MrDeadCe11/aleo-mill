"""Active Mill structure sidecars for the indexed reader (Phase 5).

Bakeoff shadows stay under ``structure/<reader_id>/``. The active sidecar for a
source is ``structure/<digest>.json`` and holds Mill JSON only.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from grain.readers.base import MillDocument
from grain.readers.codec import document_from_dict, document_to_dict
from grain.spans import normalize_source
from mill.config import Settings


def structure_root(settings: Settings) -> Path:
    return Path(settings.lance_dir) / "structure"


def structure_root_for(lance_dir: Path) -> Path:
    return Path(lance_dir) / "structure"


def source_digest(source: str | Path) -> str:
    """Stable 16-hex digest of the normalized source path."""
    norm = normalize_source(source)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def active_sidecar_path(settings: Settings, source: str | Path) -> Path:
    return active_sidecar_path_for(settings.lance_dir, source)


def active_sidecar_path_for(lance_dir: Path, source: str | Path) -> Path:
    return structure_root_for(lance_dir) / f"{source_digest(source)}.json"


_STALE_TMP_AGE_S = 3600


def atomic_write_text(dest: Path, body: str) -> None:
    """Write `body` to `dest` via a sibling temp file and `os.replace`.

    The temp file is removed unless `os.replace` succeeds, including on
    interrupt. A leftover `.{stem}.*.tmp` from a killed process is swept later.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest.parent),
        prefix=f".{dest.stem}.",
        suffix=".tmp",
    )
    replaced = False
    try:
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8")
        except Exception:
            os.close(fd)
            raise
        with fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dest)
        replaced = True
    finally:
        if not replaced:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass


def drop_stale_write_temps(
    root: Path,
    *,
    max_age_s: float = _STALE_TMP_AGE_S,
) -> int:
    """Remove leftover atomic-write temps under `root` older than `max_age_s`."""
    if not root.is_dir():
        return 0
    cutoff = time.time() - max(0.0, float(max_age_s))
    removed = 0
    for path in root.rglob(".*.tmp"):
        if not path.is_file():
            continue
        try:
            if path.stat().st_mtime > cutoff:
                continue
            path.unlink()
        except OSError:
            continue
        removed += 1
    return removed


def read_active_sidecar_payload(settings: Settings, source: str | Path) -> dict[str, Any]:
    """Read active sidecar state for ingest; unusable sidecars require a fresh read."""
    path = active_sidecar_path(settings, source)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get("source") != normalize_source(source):
        return {}
    items = raw.get("items")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        return {}
    return raw


def write_active_sidecar(
    settings: Settings,
    doc: MillDocument,
    *,
    review_prefer: str = "",
    review_tags: tuple[str, ...] | list[str] = (),
    review_notes: str = "",
    page_prefers: dict[int, str] | dict[str, str] | None = None,
    span_metadata_synced: bool = False,
) -> Path:
    """Atomically write Mill JSON for the reader flour that was indexed."""
    dest = active_sidecar_path(settings, doc.source)
    payload: dict[str, Any] = document_to_dict(doc)
    if span_metadata_synced:
        payload["span_metadata_synced"] = True
    tags = [str(tag).strip() for tag in review_tags if str(tag).strip()]
    if review_prefer:
        payload["review_prefer"] = review_prefer
    if tags:
        payload["review_tags"] = tags
    if review_notes.strip():
        payload["review_notes"] = review_notes.strip()
    if page_prefers:
        payload["page_prefers"] = {
            str(page): str(reader).strip().lower()
            for page, reader in sorted(
                ((int(p), str(r)) for p, r in page_prefers.items()),
                key=lambda item: item[0],
            )
            if str(reader).strip()
        }
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    atomic_write_text(dest, body)
    return dest


def load_active_sidecar(settings: Settings, source: str | Path) -> MillDocument | None:
    path = active_sidecar_path(settings, source)
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    return document_from_dict(raw)


def delete_sidecars_for_source(lance_dir: Path, source: str | Path) -> int:
    """Drop the active sidecar and bakeoff shadows for `source`. Return files removed."""
    root = structure_root_for(lance_dir)
    if not root.is_dir():
        return 0
    digest = source_digest(source)
    removed = 0
    active = root / f"{digest}.json"
    if active.is_file():
        active.unlink()
        removed += 1
    for shadow in root.glob(f"*/*-{digest}.json"):
        if shadow.is_file():
            shadow.unlink()
            removed += 1
    return removed


def delete_active_sidecars(lance_dir: Path) -> int:
    """Remove active ``structure/<digest>.json`` files. Leave bakeoff reader dirs."""
    root = structure_root_for(lance_dir)
    if not root.is_dir():
        return 0
    removed = 0
    for path in root.glob("*.json"):
        if path.is_file():
            path.unlink()
            removed += 1
    return removed


def delete_structure_sidecars(lance_dir: Path) -> int:
    """Remove active sidecars and bakeoff shadows. Used when the index is wiped."""
    root = structure_root_for(lance_dir)
    if not root.is_dir():
        return 0
    removed = delete_active_sidecars(lance_dir)
    for reader_dir in list(root.iterdir()):
        if not reader_dir.is_dir():
            continue
        for path in reader_dir.glob("*.json"):
            if path.is_file():
                path.unlink()
                removed += 1
        try:
            next(reader_dir.iterdir())
        except StopIteration:
            reader_dir.rmdir()
    return removed


def ok_sidecar_coverage(
    settings: Settings,
    store,
) -> tuple[list[Path], list[Path]]:
    """Active sidecars for manifest rows with status ok."""
    sources = [
        Path(entry.source)
        for entry in store.list_manifest()
        if entry.status == "ok"
    ]
    return sidecar_coverage(settings, sources)


def sidecar_coverage(
    settings: Settings,
    sources: list[Path] | tuple[Path, ...],
) -> tuple[list[Path], list[Path]]:
    """Return `(present, missing)` active sidecars for the given sources."""
    present: list[Path] = []
    missing: list[Path] = []
    for source in sources:
        path = Path(source)
        if active_sidecar_path(settings, path).is_file():
            present.append(path)
        else:
            missing.append(path)
    return present, missing


def drop_orphan_active_sidecars(
    settings: Settings,
    keep_sources: list[Path] | tuple[Path, ...] | set[Path],
) -> int:
    """Reconcile against a complete scan; an empty keep set removes all sidecars."""
    root = structure_root(settings)
    if not root.is_dir():
        return 0
    keep = {normalize_source(path) for path in keep_sources}
    keep_digests = {source_digest(path) for path in keep_sources}
    removed = 0
    for path in root.glob("*.json"):
        if not path.is_file():
            continue
        if path.stem in keep_digests:
            continue
        source = ""
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                source = str(raw.get("source") or "")
        except (OSError, json.JSONDecodeError):
            source = ""
        if source and normalize_source(source) in keep:
            continue
        path.unlink()
        removed += 1
    for reader_dir in root.iterdir():
        if not reader_dir.is_dir():
            continue
        for path in reader_dir.glob("*.json"):
            if not path.is_file():
                continue
            if any(path.stem.endswith(f"-{digest}") for digest in keep_digests):
                continue
            path.unlink()
            removed += 1
    return removed
