"""Corpus identity, `source_key` mapping, and the SQLite + Lance CorpusStore.

New corpora keep only `spans` in LanceDB. Documents, needles, stamps and roots
live in `corpora/<id>/state.db`. Host paths are resolved at OS boundaries.
A missing registry or `state.db` fails closed.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
import warnings

import lancedb

from grain.needles.model import Needle, normalize_needle
from grain.store.lifecycle import (
    DEFAULT_CLEANUP_GRACE_MIN,
    DEFAULT_REBUILD_HEADROOM_BYTES,
    RebuildError,
    disk_preflight,
    drop_generation,
    ensure_generation,
    fsync_tree,
    generation_root,
    is_disk_full,
    mark_retired,
    record_retirement,
    spans_generation_dir,
    start_retirement_clock,
    sweep_generations,
)
from grain.store.locking import WriterBusyError, corpus_writer_lock
from grain.store.manifest import (
    MANIFEST_STATUS_DUPLICATE,
    MANIFEST_STATUS_OK,
    FileManifest,
)
from grain.store.spans import (
    _normalize_headings,
    add_span_rows,
    lance_delete_ids,
    lance_exact_rows,
    lance_existing_ids,
    lance_fts_rows,
    lance_ids_where,
    lance_neighbor_rows,
    lance_rows_for_ids,
    lance_rows_where,
    lance_scan,
    lance_select_columns,
    lance_source_keys,
    lance_vector_rows,
    span_locus,
    span_schema,
    table_has_fts,
)
from grain.store.needles import (
    needle_fetch_limit,
    replace_sqlite_needles,
    sqlite_needle_source_keys,
)
from grain.store.sqlite import (
    STATE_USER_VERSION,
    OutdatedSchemaError,
    SchemaError,
    open_state_db,
    open_state_db_existing,
    read_active_state,
    read_pending_ops,
    user_version,
)
from grain.store.table import (
    _IN_BATCH_SIZE,
    _sql_quote,
    build_indexes,
    compact_and_prune,
    compact_table,
    indexes_healthy,
    needs_compaction,
    release_pinned_version,
)
from mill.config import Settings, parse_corpus_roots, require_local_lance_dir
from mill.stamp import index_stamp_for
from mill.version import INDEX_VERSION

DEFAULT_ROOT_ID = "default"
REGISTRY_SCHEMA_VERSION = 1
_ROOT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_CORPUS_ID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)


class CorpusError(RuntimeError):
    """Non-sensitive corpus binding or identity failure."""


class CorpusNotInitialized(CorpusError):
    """No bound corpus exists yet for this collection."""


class SavepointError(CorpusError):
    """One source's writes could not be undone; the whole session must abort."""


class StampMismatchError(CorpusError):
    """A valid index was built with different settings."""


def corpora_dir(lance_dir: Path) -> Path:
    return Path(lance_dir) / "corpora"


def registry_path(lance_dir: Path) -> Path:
    return corpora_dir(lance_dir) / "registry.json"


def corpus_dir(lance_dir: Path, corpus_id: str) -> Path:
    _require_corpus_id(corpus_id)
    return corpora_dir(lance_dir) / corpus_id


def state_db_path(lance_dir: Path, corpus_id: str) -> Path:
    return corpus_dir(lance_dir, corpus_id) / "state.db"


def _spans_gen_from_disk(lance_dir: Path, corpus_id: str) -> int:
    db = state_db_path(lance_dir, corpus_id)
    if not db.is_file() or db.is_symlink():
        return 1
    con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT spans_gen FROM active_state WHERE one = 1"
        ).fetchone()
    except sqlite3.Error:
        return 1
    finally:
        con.close()
    if row is None:
        return 1
    gen = int(row[0])
    return gen if gen >= 1 else 1


def spans_lance_dir(lance_dir: Path, corpus_id: str) -> Path:
    """Published Lance directory for the live span generation."""
    return spans_generation_dir(
        corpus_dir(lance_dir, corpus_id),
        _spans_gen_from_disk(lance_dir, corpus_id),
    )


def parse_cache_dir(lance_dir: Path, corpus_id: str) -> Path:
    return corpus_dir(lance_dir, corpus_id) / "parse_cache"


def compare_cache_dir(lance_dir: Path, corpus_id: str) -> Path:
    return corpus_dir(lance_dir, corpus_id) / "compare_cache"


def reports_dir(lance_dir: Path, corpus_id: str) -> Path:
    return corpus_dir(lance_dir, corpus_id) / "reports"


def corpus_tmp_dir(lance_dir: Path, corpus_id: str) -> Path:
    return corpus_dir(lance_dir, corpus_id) / "tmp"


def corpus_runs_dir(lance_dir: Path, corpus_id: str) -> Path:
    return corpus_dir(lance_dir, corpus_id) / "runs"


PRIVATE_FILE_MODE = 0o600
PRIVATE_DIR_MODE = 0o700
PRIVATE_UMASK = 0o077


def apply_private_umask() -> None:
    os.umask(PRIVATE_UMASK)


def ensure_corpus_dir(path: Path, *, mode: int = 0o700) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, mode)
    return path


def chmod_owner_only(path: Path) -> None:
    """Set owner-only mode on a regular file or directory. Skip missing paths."""
    if path.is_symlink() or not path.exists():
        return
    mode = PRIVATE_DIR_MODE if path.is_dir() else PRIVATE_FILE_MODE
    os.chmod(path, mode)


def chmod_private_tree(root: Path) -> None:
    """Apply owner-only modes to `root` and descendants. Skip symlinks."""
    for path in iter_private_paths(root):
        chmod_owner_only(path)


def _mode_bits(path: Path) -> int:
    return path.stat().st_mode & 0o777


def iter_private_paths(root: Path) -> Iterator[Path]:
    """Yield `root` and its descendants without following symlinks."""
    if root.is_symlink() or not root.exists():
        return
    yield root
    if not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        kept: list[str] = []
        for name in dirnames:
            child = base / name
            if child.is_symlink():
                continue
            kept.append(name)
            yield child
        dirnames[:] = kept
        for name in filenames:
            child = base / name
            if child.is_symlink():
                continue
            yield child


def permission_issues(paths: Iterable[Path]) -> list[tuple[Path, int, int]]:
    """Return `(path, actual, expected)` for modes that are not owner-only."""
    issues: list[tuple[Path, int, int]] = []
    seen: set[Path] = set()
    for path in paths:
        key = Path(path)
        if key in seen or key.is_symlink() or not key.exists():
            continue
        seen.add(key)
        actual = _mode_bits(key)
        expected = PRIVATE_DIR_MODE if key.is_dir() else PRIVATE_FILE_MODE
        if actual & 0o077:
            issues.append((key, actual, expected))
    return issues


def check_private_permissions(
    settings: Settings,
    *,
    dotenv_path: Path | None = None,
    fix: bool = False,
) -> list[tuple[Path, int, int]]:
    """Report corpus-state, export, and `.env` modes. Repair only when `fix`."""
    targets: list[Path] = []
    lance = Path(settings.lance_dir)
    if lance.exists() and not lance.is_symlink():
        targets.extend(iter_private_paths(lance))
    env_path = Path(dotenv_path) if dotenv_path is not None else None
    if env_path is not None and env_path.exists() and not env_path.is_symlink():
        targets.append(env_path)
    issues = permission_issues(targets)
    if not fix:
        return issues
    for path, _actual, _expected in issues:
        chmod_owner_only(path)
    return permission_issues(targets)


def bound_corpus_id(settings: Settings) -> str | None:
    """Return the corpus id when bound, else None. Does not create a corpus."""
    try:
        return resolve_corpus_id(settings)
    except CorpusNotInitialized:
        return None


def ensure_corpus(settings: Settings) -> str:
    """Return the bound corpus id, initializing an empty corpus when needed."""
    existing = bound_corpus_id(settings)
    if existing is not None:
        return existing
    for path in configured_roots(settings).values():
        _root_available(path)
    return init_corpus(settings)


def bound_corpus_roots(settings: Settings) -> dict[str, Path]:
    """Return bound `corpus_roots` when a corpus exists, else configured roots."""
    lance_dir = getattr(settings, "lance_dir", None)
    if lance_dir is None:
        return configured_roots(settings)
    try:
        corpus_id = resolve_corpus_id(settings)
    except (CorpusError, AttributeError, TypeError, OSError):
        return configured_roots(settings)
    con = open_state_db_existing(state_db_path(Path(lance_dir), corpus_id))
    try:
        return _read_roots(con)
    finally:
        con.close()


@contextmanager
def open_corpus_state(
    settings: Settings, *, write: bool = False
) -> Iterator[sqlite3.Connection]:
    """Open the bound `state.db`. Writers initialize an empty corpus first."""
    corpus_id = ensure_corpus(settings) if write else resolve_corpus_id(settings)
    con = open_state_db_existing(state_db_path(Path(settings.lance_dir), corpus_id))
    try:
        yield con
    finally:
        con.close()


def lookup_document_cache_hint(
    lance_dir: Path, corpus_id: str, source_key: str, sha256: str | None
) -> tuple[str, str]:
    """Return `(parse_cache_key, reader)` for a source, else for its content hash."""
    try:
        con = open_state_db_existing(state_db_path(Path(lance_dir), corpus_id))
    except Exception:
        return "", ""
    try:
        row = None
        if source_key:
            row = con.execute(
                "SELECT parse_cache_key, reader FROM documents WHERE source_key = ?",
                (source_key,),
            ).fetchone()
        if row is None and sha256:
            row = con.execute(
                "SELECT parse_cache_key, reader FROM documents "
                "WHERE sha256 = ? AND parse_cache_key != '' LIMIT 1",
                (sha256,),
            ).fetchone()
    except Exception:
        return "", ""
    finally:
        con.close()
    if row is None:
        return "", ""
    return str(row[0] or ""), str(row[1] or "").strip().lower()


def has_live_document_sha256(
    lance_dir: Path, corpus_id: str, sha256: str, *, exclude_key: str = ""
) -> bool:
    """True when a live document other than `exclude_key` uses `sha256`.

    Unreadable state counts as live so callers keep the cache.
    """
    db_path = state_db_path(Path(lance_dir), corpus_id)
    if not db_path.is_file():
        return False
    try:
        con = open_state_db_existing(db_path)
    except Exception:
        return True
    try:
        row = con.execute(
            "SELECT 1 FROM documents WHERE sha256 = ? AND source_key != ? "
            "AND status IN (?, ?) LIMIT 1",
            (sha256, exclude_key, MANIFEST_STATUS_OK, MANIFEST_STATUS_DUPLICATE),
        ).fetchone()
    except Exception:
        return True
    finally:
        con.close()
    return row is not None


def review_source_key(
    source: str | Path,
    settings: Settings,
    *,
    raw_docs_dir: Path | None = None,
) -> str:
    """Map a review key or host path to `source_key`."""
    text = str(source or "").strip()
    if not text:
        raise CorpusError("source key is invalid")
    roots = configured_roots(settings)
    if raw_docs_dir is not None:
        roots = {**roots, DEFAULT_ROOT_ID: Path(raw_docs_dir)}
    if ":" in text and not Path(text).is_absolute():
        try:
            root_id, rel = parse_source_key(text)
        except CorpusError:
            root_id, rel = "", ""
        if root_id:
            if root_id not in roots:
                raise CorpusError("corpus root is not bound")
            return make_source_key(root_id, rel)
    candidate = Path(text)
    base = Path(raw_docs_dir) if raw_docs_dir is not None else Path(settings.raw_docs_dir)
    host = candidate if candidate.is_absolute() else (base / text)
    try:
        return path_to_source_key(host, roots)
    except CorpusError:
        return make_source_key(
            DEFAULT_ROOT_ID, normalize_rel_path(text.replace("\\", "/"))
        )


def source_key_review_label(source_key: str) -> str:
    root_id, rel = parse_source_key(source_key)
    if root_id == DEFAULT_ROOT_ID:
        return rel
    return make_source_key(root_id, rel)


def _require_corpus_id(corpus_id: str) -> str:
    value = str(corpus_id or "").strip().lower()
    if not _CORPUS_ID_RE.fullmatch(value):
        raise CorpusError("corpus id is invalid")
    return value


def _require_root_id(root_id: str) -> str:
    value = str(root_id or "").strip()
    if not _ROOT_ID_RE.fullmatch(value):
        raise CorpusError("root id is invalid")
    return value


def normalize_rel_path(rel: str) -> str:
    """POSIX relative path with no absolute, `..`, empty, or NUL segments."""
    text = str(rel or "")
    if not text or "\0" in text:
        raise CorpusError("relative path is invalid")
    if text.startswith("/") or Path(text).is_absolute():
        raise CorpusError("relative path is invalid")
    parts: list[str] = []
    for part in text.replace("\\", "/").split("/"):
        if part in {"", "."}:
            continue
        if part == ".." or "\0" in part:
            raise CorpusError("relative path is invalid")
        parts.append(part)
    if not parts:
        raise CorpusError("relative path is invalid")
    return "/".join(parts)


def make_source_key(root_id: str, rel_path: str) -> str:
    return f"{_require_root_id(root_id)}:{normalize_rel_path(rel_path)}"


def parse_source_key(source_key: str) -> tuple[str, str]:
    text = str(source_key or "")
    if "\0" in text or ":" not in text:
        raise CorpusError("source key is invalid")
    root_id, rel = text.split(":", 1)
    return _require_root_id(root_id), normalize_rel_path(rel)


def _resolve_root_path(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        from mill.config import ROOT

        path = ROOT / path
    return path


def format_corpus_roots_setting(roots: dict[str, Path]) -> str:
    return ",".join(
        f"{root_id}={Path(path)}" for root_id, path in sorted(roots.items())
    )


def configured_roots(settings: Settings) -> dict[str, Path]:
    """Return configured corpus roots. Unset CORPUS_ROOTS binds RAW_DOCS_DIR as default."""
    raw = str(getattr(settings, "corpus_roots", "") or "").strip()
    if not raw:
        roots = {DEFAULT_ROOT_ID: Path(settings.raw_docs_dir)}
    else:
        try:
            pairs = parse_corpus_roots(raw)
        except ValueError as exc:
            raise CorpusError(str(exc)) from exc
        roots = {root_id: _resolve_root_path(path) for root_id, path in pairs}
    _validate_root_map(roots)
    return roots


def _validate_root_map(roots: dict[str, Path]) -> None:
    resolved: dict[str, Path] = {}
    for root_id, path in roots.items():
        _require_root_id(root_id)
        candidate = Path(path)
        if candidate.is_symlink():
            try:
                target = candidate.resolve(strict=False)
            except OSError as exc:
                raise CorpusError("corpus root symlink is invalid") from exc
            if target.exists() and not target.is_dir():
                raise CorpusError("corpus root symlink escapes configured roots")
        try:
            resolved[root_id] = candidate.resolve(strict=False)
        except OSError as exc:
            raise CorpusError("corpus root path is invalid") from exc
    ids = list(resolved)
    for index, left_id in enumerate(ids):
        left = resolved[left_id]
        for right_id in ids[index + 1 :]:
            right = resolved[right_id]
            if left == right:
                raise CorpusError("corpus roots overlap")
            if _is_relative_to(left, right) or _is_relative_to(right, left):
                raise CorpusError("corpus roots overlap")


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _root_for_path(path: str | Path, roots: dict[str, Path]) -> tuple[str, Path, Path]:
    candidate = Path(path)
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise CorpusError("path is outside the corpus root") from exc
    matches: list[tuple[int, str, Path, Path]] = []
    for root_id, root in roots.items():
        try:
            root_resolved = Path(root).resolve(strict=False)
            rel = resolved.relative_to(root_resolved)
        except (OSError, ValueError):
            continue
        if ".." in rel.parts:
            continue
        matches.append((len(root_resolved.parts), root_id, root_resolved, rel))
    if not matches:
        raise CorpusError("path is outside the corpus root")
    matches.sort(reverse=True)
    _depth, root_id, root_resolved, rel = matches[0]
    return root_id, root_resolved, rel


def path_to_source_key(
    path: str | Path,
    roots: dict[str, Path],
    *,
    root_id: str | None = None,
) -> str:
    """Map a host path to `source_key` through the bound corpus roots."""
    if root_id is not None:
        root_id = _require_root_id(root_id)
        if root_id not in roots:
            raise CorpusError("corpus root is not bound")
        root = Path(roots[root_id])
        try:
            root_resolved = root.resolve(strict=False)
        except OSError as exc:
            raise CorpusError("corpus root is unavailable") from exc
        candidate = Path(path)
        try:
            resolved = candidate.resolve(strict=False)
            rel = resolved.relative_to(root_resolved)
        except (OSError, ValueError) as exc:
            raise CorpusError("path is outside the corpus root") from exc
        if ".." in rel.parts:
            raise CorpusError("path is outside the corpus root")
        if candidate.is_symlink() or resolved != candidate:
            contained = resolved
            try:
                contained.relative_to(root_resolved)
            except ValueError as exc:
                raise CorpusError("path is outside the corpus root") from exc
        return make_source_key(root_id, rel.as_posix())
    found_id, _root, rel = _root_for_path(path, roots)
    return make_source_key(found_id, rel.as_posix())


def source_key_to_path(
    source_key: str, roots: dict[str, Path], *, require_available: bool = True
) -> Path:
    """Resolve `source_key` to a host path through the bound corpus root."""
    root_id, rel = parse_source_key(source_key)
    if root_id not in roots:
        raise CorpusError("corpus root is not bound")
    root = Path(roots[root_id])
    try:
        root_resolved = root.resolve(strict=require_available)
    except OSError as exc:
        raise CorpusError("corpus root is unavailable") from exc
    if require_available and not root_resolved.is_dir():
        raise CorpusError("corpus root is unavailable")
    candidate = (root_resolved / rel).resolve(strict=False)
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise CorpusError("path is outside the corpus root") from exc
    return candidate


def source_key_for_path(path: str | Path, raw_docs_dir: Path) -> str:
    return path_to_source_key(path, {DEFAULT_ROOT_ID: Path(raw_docs_dir)})


def source_key_for_settings(path: str | Path, settings: Settings) -> str:
    return path_to_source_key(path, configured_roots(settings))


def canonicalize_source_key(source_key: str, roots: dict[str, Path]) -> str:
    """Return a normalized key whose root is bound and still contained."""
    root_id, rel = parse_source_key(source_key)
    canonical = make_source_key(root_id, rel)
    source_key_to_path(canonical, roots, require_available=False)
    return canonical


def _reject_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise CorpusError(f"{label} is a symlink")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink(path, "registry")
    body = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".registry.", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        os.chmod(path, 0o600)
    except Exception:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


def load_registry(lance_dir: Path) -> dict[str, Any] | None:
    path = registry_path(lance_dir)
    _reject_symlink(path, "registry")
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CorpusError("corpus registry is unreadable") from exc
    if not isinstance(payload, dict):
        raise CorpusError("corpus registry is invalid")
    try:
        version = int(payload.get("schema_version"))
    except (TypeError, ValueError) as exc:
        raise CorpusError("corpus registry schema is invalid") from exc
    if version != REGISTRY_SCHEMA_VERSION:
        raise CorpusError("corpus registry schema is unsupported")
    collections = payload.get("collections")
    if not isinstance(collections, dict) or not collections:
        raise CorpusError("corpus registry is invalid")
    cleaned: dict[str, str] = {}
    for name, corpus_id in collections.items():
        key = str(name or "").strip()
        if not key:
            raise CorpusError("corpus registry is invalid")
        cleaned[key] = _require_corpus_id(str(corpus_id))
    return {"schema_version": version, "collections": cleaned}


def resolve_corpus_id(settings: Settings) -> str:
    """Return the bound corpus id or raise a non-sensitive diagnostic."""
    lance_dir = Path(settings.lance_dir)
    collection = str(settings.collection_name or "").strip()
    if not collection:
        raise CorpusError("collection name is missing")
    requested = str(getattr(settings, "corpus_id", "") or "").strip().lower()
    registry = load_registry(lance_dir)
    mapped = None
    if registry is not None:
        mapped = registry["collections"].get(collection)
        if mapped is None and not requested:
            raise CorpusError("collection is not registered")
        if mapped is not None and requested and mapped != requested:
            raise CorpusError("corpus binding is ambiguous")
    if requested:
        corpus_id = _require_corpus_id(requested)
    elif mapped:
        corpus_id = mapped
    else:
        raise CorpusNotInitialized("corpus is not initialized")
    db_path = state_db_path(lance_dir, corpus_id)
    if not db_path.is_file():
        raise CorpusError("corpus state is missing")
    return corpus_id


def _root_available(path: Path) -> Path:
    try:
        resolved = Path(path).resolve(strict=True)
    except OSError as exc:
        raise CorpusError("corpus root is unavailable") from exc
    if not resolved.is_dir():
        raise CorpusError("corpus root is unavailable")
    return resolved


def root_identity(path: Path) -> tuple[int, int] | None:
    """Return `(st_dev, st_ino)` for a live root, or None when it cannot be statted."""
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    if not Path(path).is_dir():
        return None
    return int(stat.st_dev), int(stat.st_ino)


def _read_roots(con: sqlite3.Connection) -> dict[str, Path]:
    rows = con.execute("SELECT root_id, path FROM corpus_roots").fetchall()
    roots: dict[str, Path] = {}
    for root_id, path in rows:
        roots[str(root_id)] = Path(str(path))
    if not roots:
        raise CorpusError("corpus root is missing")
    return roots


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def mount_sentinel_for(path: Path) -> str:
    """Return the mountpoint that currently hosts `path`, or ''."""
    try:
        resolved = Path(path).resolve(strict=False)
    except OSError:
        return ""
    current = resolved
    while True:
        try:
            if os.path.ismount(current):
                return str(current)
        except OSError:
            return ""
        if current.parent == current:
            return str(current)
        current = current.parent


def _root_row_values(root_id: str, path: Path) -> tuple:
    identity = root_identity(path)
    device_id, inode = identity if identity is not None else (0, 0)
    status = "ok" if identity is not None else "unavailable"
    return (
        root_id,
        str(Path(path).resolve(strict=False)),
        int(device_id),
        int(inode),
        _utc_now() if identity is not None else "",
        status,
        mount_sentinel_for(path),
    )


def _insert_root(con: sqlite3.Connection, root_id: str, path: Path) -> None:
    con.execute(
        "INSERT INTO corpus_roots ("
        "root_id, path, device_id, inode, last_seen_utc, status, mount_sentinel"
        ") VALUES (?, ?, ?, ?, ?, ?, ?)",
        _root_row_values(root_id, path),
    )


def refresh_root_metadata(con: sqlite3.Connection, roots: dict[str, Path]) -> None:
    """Record live mount identity for bound roots. Missing roots stay unavailable."""
    recorded = recorded_root_rows(con)
    for root_id, path in roots.items():
        identity = root_identity(path)
        previous = recorded.get(root_id) or {}
        previous_id = (
            int(previous.get("device_id") or 0),
            int(previous.get("inode") or 0),
        )
        if identity is None:
            if str(previous.get("status") or "") != "unavailable":
                con.execute(
                    "UPDATE corpus_roots SET status = ? WHERE root_id = ?",
                    ("unavailable", root_id),
                )
            continue
        if previous_id != (0, 0) and identity != previous_id:
            if str(previous.get("status") or "") != "unavailable":
                con.execute(
                    "UPDATE corpus_roots SET status = ? WHERE root_id = ?",
                    ("unavailable", root_id),
                )
            continue
        device_id, inode = identity
        sentinel = mount_sentinel_for(path)
        if (
            previous_id == (int(device_id), int(inode))
            and str(previous.get("status") or "") == "ok"
            and str(previous.get("mount_sentinel") or "") == sentinel
            and str(previous.get("last_seen_utc") or "")
        ):
            continue
        con.execute(
            "UPDATE corpus_roots SET device_id = ?, inode = ?, last_seen_utc = ?, "
            "status = ?, mount_sentinel = ? WHERE root_id = ?",
            (
                int(device_id),
                int(inode),
                _utc_now(),
                "ok",
                sentinel,
                root_id,
            ),
        )


def recorded_root_rows(con: sqlite3.Connection) -> dict[str, dict[str, object]]:
    rows = con.execute(
        "SELECT root_id, path, device_id, inode, last_seen_utc, status, mount_sentinel "
        "FROM corpus_roots"
    ).fetchall()
    out: dict[str, dict[str, object]] = {}
    for root_id, path, device_id, inode, last_seen, status, sentinel in rows:
        out[str(root_id)] = {
            "path": Path(str(path)),
            "device_id": int(device_id or 0),
            "inode": int(inode or 0),
            "last_seen_utc": str(last_seen or ""),
            "status": str(status or ""),
            "mount_sentinel": str(sentinel or ""),
        }
    return out


def corpus_stamp(settings: Settings, review=None) -> dict[str, Any]:
    """Use the same file/page reader choices on open and on targeted ingest."""
    if review is None:
        from grain.readers.review import load_review

        review = load_review(settings)
    disabled = set(getattr(settings, "readers_disable", ()) or ())
    readers = frozenset(
        name
        for entry in review.files.values()
        if not entry.skip_index
        for name in (entry.prefer, *(page.prefer for page in entry.pages.values()))
        if name and name not in disabled
    )
    return index_stamp_for(settings, review_readers=readers)


def _verify_stamp(
    settings: Settings,
    stamp: object,
    *,
    published: bool,
    model: str,
    allow_drift: bool = False,
) -> None:
    text = str(stamp or "").strip()
    if not text:
        if published:
            raise CorpusError("index stamp is missing")
        return
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CorpusError("index stamp is invalid") from exc
    expected = corpus_stamp(settings)
    if (
        not isinstance(parsed, dict)
        or parsed.get("embedding_model") != model
        or parsed.get("collection_name") != settings.collection_name
        or parsed.get("index_version") != INDEX_VERSION
        or parsed.get("store_backend") != settings.store_backend
        or parsed.keys() != expected.keys()
        or not isinstance(parsed.get("model_pins"), dict)
    ):
        raise CorpusError("index stamp is invalid")
    if not allow_drift and json.dumps(parsed, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise StampMismatchError("index stamp is invalid")


def _publication_state(con: sqlite3.Connection) -> tuple[int, int, int]:
    docs = int(con.execute("SELECT count(*) FROM documents").fetchone()[0])
    needles = int(con.execute("SELECT count(*) FROM needles").fetchone()[0])
    row = con.execute(
        "SELECT spans_lance_version FROM active_state WHERE one = 1"
    ).fetchone()
    if row is None:
        raise CorpusError("corpus state is missing")
    return docs, needles, int(row[0])


def _verify_binding(
    settings: Settings,
    corpus_id: str,
    con: sqlite3.Connection,
    *,
    allow_drift: bool = False,
    staging: Path | None = None,
    require_roots: bool = True,
) -> dict[str, Path]:
    version = user_version(con)
    if version != STATE_USER_VERSION:
        raise CorpusError("corpus schema version is unsupported")
    model, dim, stamp, roots = _verify_identity(
        settings,
        corpus_id,
        con,
        allow_drift=allow_drift,
        require_roots=require_roots,
    )
    dim_i = int(dim)
    docs, needles, recorded = _publication_state(con)
    if dim_i < 0 or recorded < 0:
        raise CorpusError("corpus state is invalid")
    published = bool(dim_i or recorded or needles or con.execute(
        "SELECT 1 FROM documents WHERE chunk_count > 0 LIMIT 1"
    ).fetchone())
    lance = staging or _published_path(settings, corpus_id, con)
    if not lance.is_dir() or lance.is_symlink():
        raise CorpusError("span table is missing")
    table = None
    span_count = 0
    lance_version = 0
    pending = read_pending_ops(con) if staging is None else None
    if lance.exists():
        db = lancedb.connect(str(lance))
        listing = db.list_tables()
        names = set(listing.tables if hasattr(listing, "tables") else list(listing))
        if "spans" in names:
            table = db.open_table("spans")
            lance_version = int(table.version)
            unpublished_first = pending is not None and recorded <= 0
            if pending is not None:
                if pending != (_active_spans_gen(con), recorded):
                    raise CorpusError("pending write does not match active state")
                if recorded > 0:
                    versions = {int(item["version"]) for item in table.list_versions()}
                    if recorded not in versions:
                        raise CorpusError("span table version does not match")
                    table.checkout(recorded)
                    lance_version = recorded
            if not unpublished_first:
                span_count = int(table.count_rows())
                schema_dim = table.schema.field("vector").type.list_size
                if dim_i <= 0 or int(schema_dim) != dim_i:
                    raise CorpusError("embedding dimension does not match")
                if "source_key" not in set(table.schema.names):
                    raise CorpusError("span identity is incompatible")
            else:
                span_count = 0
    if table is None and published:
        # Rebuild and incremental batches create the spans table on first flush.
        if staging is None and not (pending is not None and recorded <= 0):
            raise CorpusError("span table is missing")
    if staging is None:
        if pending is not None:
            if pending != (_active_spans_gen(con), recorded):
                raise CorpusError("pending write does not match active state")
            if table is None and recorded > 0:
                raise CorpusError("span table is missing")
        else:
            if recorded > 0 and lance_version != recorded:
                raise CorpusError("span table version does not match")
            if table is not None and span_count > 0 and recorded == 0:
                raise CorpusError("span table is unpublished")
        _verify_stamp(
            settings,
            stamp,
            published=published or bool(docs),
            model=str(model),
            allow_drift=allow_drift,
        )
    return {root_id: Path(path) for root_id, path in roots.items()}


def _verify_identity(
    settings: Settings,
    corpus_id: str,
    con: sqlite3.Connection,
    *,
    allow_drift: bool = False,
    require_roots: bool = True,
) -> tuple[Any, Any, Any, dict[str, Path]]:
    """Check identity columns present in every schema version."""
    row = con.execute(
        "SELECT corpus_id, collection, embedding_model, embedding_dim, index_version, stamp "
        "FROM corpus_meta WHERE one = 1"
    ).fetchone()
    if row is None:
        raise CorpusError("corpus metadata is missing")
    stored_id, collection, model, dim, index_version, stamp = row
    if str(stored_id) != corpus_id:
        raise CorpusError("corpus id does not match")
    if str(collection) != str(settings.collection_name):
        raise CorpusError("collection does not match")
    if str(index_version) != str(INDEX_VERSION):
        raise CorpusError("index version does not match")
    if not allow_drift and str(model) != str(settings.embedding_model):
        raise StampMismatchError("embedding model does not match; re-run with --rebuild")
    roots = _read_roots(con)
    configured = configured_roots(settings)
    for root_id, stored in roots.items():
        if root_id not in configured:
            raise CorpusError("indexed corpus root is not configured")
        stored_path = Path(stored)
        configured_path = Path(configured[root_id])
        try:
            stored_resolved = stored_path.resolve(strict=False)
            configured_resolved = configured_path.resolve(strict=False)
        except OSError as exc:
            raise CorpusError("corpus root does not match") from exc
        if stored_resolved != configured_resolved:
            raise CorpusError("corpus root does not match")
        if require_roots:
            try:
                _root_available(stored_path)
            except CorpusError:
                # Offline roots stay bound; scan isolation handles availability.
                pass
    for root_id in configured:
        if root_id not in roots:
            raise CorpusError("configured corpus root is not bound")
    return model, dim, stamp, roots


def _active_spans_gen(con: sqlite3.Connection) -> int:
    try:
        _revision, gen, _version = read_active_state(con)
    except SchemaError as exc:
        raise CorpusError("corpus state is missing") from exc
    if gen < 1:
        raise CorpusError("corpus state is invalid")
    return gen


def _published_path(settings: Settings, corpus_id: str, con: sqlite3.Connection) -> Path:
    try:
        _revision, gen, _version = read_active_state(con)
    except SchemaError as exc:
        raise CorpusError("corpus state is missing") from exc
    return spans_generation_dir(corpus_dir(settings.lance_dir, corpus_id), gen)


def _sync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_lance(path: Path) -> None:
    """Any traversal or sync failure aborts publication."""
    fsync_tree(path)


def init_corpus(settings: Settings, *, rebuild: bool = False) -> str:
    """Create an empty bound corpus. Refuses existing bindings."""
    if settings.store_backend != "lance":
        raise CorpusError(f"unsupported store backend {settings.store_backend!r}")
    lance_dir = Path(settings.lance_dir)
    try:
        require_local_lance_dir(lance_dir)
    except ValueError as exc:
        raise CorpusError(str(exc)) from exc
    collection = str(settings.collection_name or "").strip()
    if not collection:
        raise CorpusError("collection name is missing")
    roots = configured_roots(settings)
    for path in roots.values():
        _root_available(path)
    requested = str(getattr(settings, "corpus_id", "") or "").strip().lower()
    registry = load_registry(lance_dir)
    parent = corpora_dir(lance_dir)
    if registry is None and parent.exists() and any(parent.iterdir()):
        if requested and state_db_path(lance_dir, _require_corpus_id(requested)).is_file():
            return _validate_existing(settings, requested, rebuild=rebuild)
        raise CorpusError("corpus registry is missing")
    if registry is not None and collection in registry["collections"]:
        existing = registry["collections"][collection]
        if requested and requested != existing:
            raise CorpusError("corpus binding is ambiguous")
        return _validate_existing(settings, existing, rebuild=rebuild)
    corpus_id = _require_corpus_id(requested) if requested else str(uuid.uuid4())
    target = corpus_dir(lance_dir, corpus_id)
    if target.exists():
        raise CorpusError("corpus id is already present")
    ensure_corpus_dir(Path(lance_dir))
    ensure_corpus_dir(parent)
    target.mkdir(parents=True, exist_ok=False)
    try:
        os.chmod(target, 0o700)
        con = open_state_db(state_db_path(lance_dir, corpus_id))
        try:
            con.execute("BEGIN IMMEDIATE")
            con.execute(
                "INSERT INTO corpus_meta ("
                "one, corpus_id, collection, embedding_model, embedding_dim, "
                "index_version, stamp) VALUES (1, ?, ?, ?, 0, ?, '')",
                (
                    corpus_id,
                    collection,
                    settings.embedding_model,
                    str(INDEX_VERSION),
                ),
            )
            for root_id, path in roots.items():
                _insert_root(con, root_id, path)
            con.execute(
                "INSERT INTO active_state (one, revision, spans_gen, spans_lance_version) "
                "VALUES (1, 0, 1, 0)"
            )
            con.execute("COMMIT")
        except Exception:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()
        ensure_generation(corpus_dir(lance_dir, corpus_id), 1)
        collections = dict(registry["collections"]) if registry is not None else {}
        collections[collection] = corpus_id
        _atomic_write_json(
            registry_path(lance_dir),
            {"schema_version": REGISTRY_SCHEMA_VERSION, "collections": collections},
        )
    except Exception:
        # Leave a partial directory only if the registry was not published.
        raise
    return corpus_id


def _validate_existing(settings: Settings, corpus_id: str, *, rebuild: bool) -> str:
    # `init_corpus` is a writer entry point, so an outdated schema migrates here.
    store = open_corpus_store(settings, rebuild=rebuild, writable=True)
    try:
        if store.corpus_id != corpus_id:
            raise CorpusError("corpus binding is ambiguous")
        return corpus_id
    finally:
        store.close()


def open_store_for_write(settings: Settings, *, rebuild: bool = False) -> CorpusStore:
    """Writer entry: initialize an empty corpus when none is bound, then open."""
    try:
        resolve_corpus_id(settings)
    except CorpusNotInitialized:
        init_corpus(settings)
    return open_corpus_store(settings, rebuild=rebuild, writable=True)


def open_corpus_store(
    settings: Settings,
    *,
    rebuild: bool = False,
    require_roots: bool = True,
    writable: bool = False,
) -> CorpusStore:
    try:
        require_local_lance_dir(Path(settings.lance_dir))
    except ValueError as exc:
        raise CorpusError(str(exc)) from exc
    corpus_id = resolve_corpus_id(settings)
    db_path = state_db_path(settings.lance_dir, corpus_id)

    def check_identity(outdated: sqlite3.Connection) -> None:
        _verify_identity(
            settings,
            corpus_id,
            outdated,
            allow_drift=rebuild,
            require_roots=require_roots,
        )

    try:
        try:
            con = open_state_db_existing(db_path, check_same_thread=False)
        except OutdatedSchemaError:
            if not writable:
                raise
            # Only outdated schemas take the lock, which is not reentrant.
            with corpus_writer_lock(corpus_dir(settings.lance_dir, corpus_id)):
                con = open_state_db_existing(
                    db_path,
                    check_same_thread=False,
                    allow_migrate=True,
                    before_migrate=check_identity,
                )
    except WriterBusyError as exc:
        raise CorpusError("corpus writer is busy") from exc
    except OutdatedSchemaError as exc:
        raise CorpusError(
            "corpus schema is outdated; run `aleo-mill ingest` to upgrade it"
        ) from exc
    except (SchemaError, sqlite3.Error) as exc:
        raise CorpusError("corpus schema version is unsupported") from exc
    try:
        roots = _verify_binding(
            settings, corpus_id, con, allow_drift=rebuild, require_roots=require_roots
        )
        if writable:
            try:
                with corpus_writer_lock(corpus_dir(settings.lance_dir, corpus_id)):
                    refresh_root_metadata(con, roots)
            except WriterBusyError:
                # Another writer owns the corpus; identity refresh waits.
                pass
        return CorpusStore(
            settings,
            corpus_id,
            con,
            roots,
            require_roots=require_roots,
            writable=writable,
        )
    except Exception:
        con.close()
        raise


def _row_to_hit(
    row: dict[str, Any],
    source: str,
    *,
    distance: float | None = None,
    cosine: float | None = None,
    bm25: float | None = None,
    corpus_id: str = "",
) -> dict[str, Any]:
    headings = _normalize_headings(row.get("headings"))
    hit: dict[str, Any] = {
        "id": str(row["id"]),
        "text": str(row.get("text") or ""),
        "headings": headings,
        "metadata": {
            "source": source,
            "source_key": str(row.get("source_key") or ""),
            "corpus_id": corpus_id,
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


class CorpusStore:
    """SpanStore for a bound corpus: Lance spans + SQLite documents/needles/meta."""

    backend = "lance"

    def __init__(
        self,
        settings: Settings,
        corpus_id: str,
        con: sqlite3.Connection,
        roots: dict[str, Path],
        require_roots: bool = True,
        writable: bool = False,
    ) -> None:
        self.settings = settings
        self.corpus_id = corpus_id
        self.path = _published_path(settings, corpus_id, con)
        self.table_name = "spans"
        self._con = con
        self._roots = roots
        self._require_roots = require_roots
        self._writable = writable
        recorded = recorded_root_rows(con)
        self._root_identities = {}
        for root_id, path in roots.items():
            row = recorded.get(root_id) or {}
            device_id = int(row.get("device_id") or 0)
            inode = int(row.get("inode") or 0)
            if device_id or inode:
                self._root_identities[root_id] = (device_id, inode)
            else:
                identity = root_identity(path)
                if identity is not None:
                    self._root_identities[root_id] = identity
        self._staging: Path | None = None
        self._allow_drift = False
        self._rebuild = False
        self._incremental = False
        self._publish_gen: int | None = None
        self._rebuild_rows: list[dict[str, Any]] = []
        self._rebuild_dim = 0
        self._span_deletes: set[str] = set()
        self._deferred_cache_hashes: set[str] = set()
        self._lock = threading.RLock()
        self._db: lancedb.DBConnection | None = None
        self._table: lancedb.table.Table | None = None
        self._fts_ready = False
        self._span_writes = 0
        self._revision, self._spans_gen, self._spans_lance_version = read_active_state(con)
        self._writer_owner: int | None = None
        self._pending_armed = False
        self._session_version = 0
        self._session_revision = 0
        self._session_changes = 0

    def _read_revision(self) -> int:
        row = self._con.execute(
            "SELECT revision FROM active_state WHERE one = 1"
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def _corpus_root(self) -> Path:
        return corpus_dir(self.settings.lance_dir, self.corpus_id)

    def _grace_min(self) -> int:
        return int(
            getattr(self.settings, "lance_cleanup_grace_min", DEFAULT_CLEANUP_GRACE_MIN)
        )

    def _rebuild_headroom(self) -> int:
        return int(
            getattr(
                self.settings,
                "lance_rebuild_headroom_bytes",
                DEFAULT_REBUILD_HEADROOM_BYTES,
            )
        )

    def _disk_full(self, error: BaseException) -> None:
        if is_disk_full(error):
            raise CorpusError("disk exhausted during rebuild") from error

    def _claim_writer(self) -> None:
        self._writer_owner = threading.get_ident()

    def _release_writer(self) -> None:
        if self._writer_owner == threading.get_ident():
            self._writer_owner = None

    def _owns_writer(self) -> bool:
        return self._writer_owner == threading.get_ident()

    def _buffering(self) -> bool:
        return self._rebuild or self._incremental

    def _recover_pending(self) -> None:
        """Restore an unpublished Lance write. Does not bump the logical revision."""
        pending = read_pending_ops(self._con)
        if pending is None:
            return
        _revision, gen, version = read_active_state(self._con)
        if pending != (gen, version):
            raise CorpusError("pending write does not match active state")
        self.path = spans_generation_dir(self._corpus_root(), gen)
        self._db = self._table = None
        tbl = self._open_head_table()
        try:
            if version <= 0:
                if tbl is not None:
                    self._connect().drop_table(self.table_name)
                    self._table = None
            elif tbl is None:
                raise CorpusError("span table is missing")
            else:
                release_pinned_version(tbl)
                if int(tbl.version) != version:
                    tbl.restore(version)
                    self._table = None
                chmod_private_tree(generation_root(self._corpus_root(), gen))
            _fsync_lance(generation_root(self._corpus_root(), gen))
        except Exception as exc:
            self._disk_full(exc)
            raise
        tbl = self._open_head_table()
        published = 0 if tbl is None else int(tbl.version)
        self._con.execute("BEGIN IMMEDIATE")
        try:
            self._con.execute(
                "UPDATE active_state SET spans_lance_version = ? WHERE one = 1",
                (published,),
            )
            self._con.execute("DELETE FROM pending_ops")
            self._con.execute("COMMIT")
        except Exception:
            if self._con.in_transaction:
                self._con.execute("ROLLBACK")
            raise
        self._db = self._table = None
        if version > 0 and published != version:
            record_retirement(generation_root(self._corpus_root(), gen), published)

    def _arm_write(self) -> None:
        """Durably record `pending_ops` before the first write of a session."""
        if not self._incremental or self._pending_armed:
            return
        if self._con.total_changes != self._session_changes:
            raise CorpusError("incremental write started before recovery was armed")
        # The transaction is still empty, so ending it writes nothing.
        self._con.execute("ROLLBACK")
        self._con.execute(
            "INSERT INTO pending_ops "
            "(one, spans_gen, committed_lance_version) VALUES (1, ?, ?)",
            (self._spans_gen, self._session_version),
        )
        self._pending_armed = True
        self._con.execute("BEGIN IMMEDIATE")

    def _write(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        self._arm_write()
        return self._con.execute(sql, params)

    def _exists(self, sql: str, params: Sequence[Any] = ()) -> bool:
        return self._con.execute(sql, params).fetchone() is not None

    @contextmanager
    def source_savepoint(self, source: str) -> Iterator[None]:
        """Undo one source's writes inside an ingest session when the body raises."""
        if self._staging is None:
            raise CorpusError("savepoint requires an ingest session")
        key = self._key_for(source)
        tables = ("documents", "needles")
        saved = {
            table: self._con.execute(
                f"SELECT * FROM {table} WHERE source_key = ?", (key,)
            ).fetchall()
            for table in tables
        }
        changes = self._con.total_changes
        revision = self._read_revision()
        dim = self._con.execute(
            "SELECT embedding_dim FROM corpus_meta WHERE one = 1"
        ).fetchone()[0]
        buffered = [dict(row) for row in self._rebuild_rows]
        deletes = set(self._span_deletes)
        buffered_dim = self._rebuild_dim
        tbl = self._open_table()
        version = 0 if tbl is None else int(tbl.version)
        try:
            yield
        except Exception:
            if not self._con.in_transaction:
                raise SavepointError("ingest transaction was lost")
            try:
                # `tbl` may be stale after a failed flush, so read the head.
                self._db = self._table = None
                head = self._open_head_table()
                if head is not None and int(head.version) != version:
                    if version:
                        head.restore(version)
                    else:
                        self._connect().drop_table(self.table_name)
                    self._db = self._table = None
                self._rebuild_rows = buffered
                self._span_deletes = deletes
                self._rebuild_dim = buffered_dim
                if self._con.total_changes != changes:
                    for table in reversed(tables):
                        self._write(f"DELETE FROM {table} WHERE source_key = ?", (key,))
                    for table in tables:
                        for row in saved[table]:
                            marks = ", ".join("?" for _ in row)
                            self._write(
                                f"INSERT INTO {table} VALUES ({marks})", tuple(row)
                            )
                    self._write(
                        "UPDATE corpus_meta SET embedding_dim = ? WHERE one = 1", (dim,)
                    )
                    self._write(
                        "UPDATE active_state SET revision = ? WHERE one = 1", (revision,)
                    )
                self._revision = revision
            except Exception as exc:
                raise SavepointError("could not undo a failed document write") from exc
            raise

    def rebind(self, settings: Settings) -> None:
        if self._staging is not None:
            raise CorpusError("corpus ingest in progress")
        self._bind(settings)

    def _bind(self, settings: Settings, *, allow_drift: bool = False) -> None:
        current_id = resolve_corpus_id(settings)
        if current_id != self.corpus_id or settings.store_backend != self.backend:
            raise CorpusError("corpus handle is stale")
        if Path(settings.lance_dir).resolve() != Path(self.settings.lance_dir).resolve():
            raise CorpusError("corpus handle is stale")
        roots = _verify_binding(
            settings, self.corpus_id, self._con,
            allow_drift=allow_drift, staging=self._staging,
            require_roots=self._require_roots,
        )
        revision, gen, lance_version = read_active_state(self._con)
        path = self._staging or _published_path(settings, self.corpus_id, self._con)
        if (
            revision != self._revision
            or gen != self._spans_gen
            or lance_version != self._spans_lance_version
            or self.path != path
        ):
            self._db = None
            self._table = None
            self._fts_ready = False
            self._revision = revision
            self._spans_gen = gen
            self._spans_lance_version = lance_version
        self.settings = settings
        self.path = path
        self._roots = roots

    def _revalidate(self) -> None:
        self._bind(
            self.settings,
            allow_drift=self._staging is not None and self._allow_drift,
        )

    def _ensure_writable(self) -> None:
        if not self._writable:
            raise CorpusError("corpus handle is read-only")
        self._revalidate()

    def close(self) -> None:
        self._con.close()
        self._table = self._db = None

    def _sweep_generations(self, *, immediate: bool = False) -> None:
        sweep_generations(
            self._corpus_root(),
            _active_spans_gen(self._con),
            grace_min=self._grace_min(),
            immediate=immediate,
        )

    def _reclaim_expired(self) -> None:
        from grain.store.maintenance import reclaim_expired

        self._sweep_generations()
        reclaim_expired(self)

    def reclaim_expired(self) -> None:
        """Recover interrupted writes and reclaim storage past the grace period."""
        if not self._writable:
            raise CorpusError("corpus handle is read-only")
        self._revalidate()
        try:
            with corpus_writer_lock(self._corpus_root()):
                self._recover_pending()
                self._revalidate()
                from grain.store.maintenance import sweep_orphan_parse_cache

                self._reclaim_expired()
                sweep_orphan_parse_cache(self)
                self._revalidate()
        except WriterBusyError:
            # The active writer reclaims on its own pass.
            return

    def purge_retired_generations(self) -> list[int]:
        """Delete every span generation except the live one."""
        if not self._writable:
            raise CorpusError("corpus handle is read-only")
        self._revalidate()
        try:
            with corpus_writer_lock(self._corpus_root()):
                self._recover_pending()
                self._revalidate()
                return sweep_generations(
                    self._corpus_root(),
                    self._spans_gen,
                    grace_min=self._grace_min(),
                    immediate=True,
                )
        except WriterBusyError as exc:
            raise CorpusError("corpus writer is busy") from exc

    @contextmanager
    def ingest_session(
        self,
        settings: Settings,
        *,
        rebuild: bool,
        after_commit=None,
    ) -> Iterator[None]:
        """Keep in-progress Lance changes private until the SQLite commit."""
        with self._lock:
            original = self.settings
            original_roots = dict(self._roots)
            if not self._writable:
                raise CorpusError("corpus handle is read-only")
            self._bind(settings, allow_drift=rebuild)
            try:
                lock = corpus_writer_lock(self._corpus_root())
                lock.__enter__()
            except WriterBusyError as exc:
                raise CorpusError("corpus writer is busy") from exc
            self._claim_writer()
            committed = False
            staged_rebuild_gen: int | None = None
            try:
                self._recover_pending()
                if rebuild:
                    # The outgoing generation is about to be replaced.
                    self._sweep_generations()
                else:
                    self._reclaim_expired()
                live_gen = _active_spans_gen(self._con)
                live = spans_generation_dir(
                    corpus_dir(settings.lance_dir, self.corpus_id), live_gen
                )
                self._con.execute("BEGIN IMMEDIATE")
                try:
                    self._bind(settings, allow_drift=rebuild)
                    if not rebuild and self.path != live:
                        raise CorpusError("interrupted publication requires recovery")
                    self._allow_drift = rebuild
                    self._pending_armed = False
                    self._session_revision = self._revision
                    self._session_version = self._spans_lance_version
                    self._session_changes = self._con.total_changes
                    self._rebuild = rebuild
                    self._incremental = not rebuild
                    self._rebuild_rows = []
                    self._rebuild_dim = 0
                    self._span_deletes = set()
                    self._deferred_cache_hashes = set()
                    if rebuild:
                        try:
                            disk_preflight(
                                corpus_dir(settings.lance_dir, self.corpus_id),
                                live_gen,
                                headroom_bytes=self._rebuild_headroom(),
                            )
                        except RebuildError as exc:
                            raise CorpusError(str(exc)) from exc
                        next_gen = live_gen + 1
                        staged_rebuild_gen = next_gen
                        drop_generation(
                            corpus_dir(settings.lance_dir, self.corpus_id), next_gen
                        )
                        staged = ensure_generation(
                            corpus_dir(settings.lance_dir, self.corpus_id), next_gen
                        )
                        self._publish_gen = next_gen
                        self.path = self._staging = staged
                        self._db = self._table = None
                        self._fts_ready = False
                        yield
                        self.finalize_ingest()
                        self._db = self._table = None
                        gen_root = generation_root(self._corpus_root(), next_gen)
                        try:
                            chmod_private_tree(gen_root)
                            fsync_tree(gen_root)
                            # Start the clock early so a crash right after
                            # COMMIT cannot expose the creation time.
                            start_retirement_clock(self._corpus_root(), live_gen)
                        except Exception as exc:
                            self._disk_full(exc)
                            raise
                        try:
                            self._con.execute("COMMIT")
                            committed = True
                        except BaseException:
                            if self._con.in_transaction:
                                self._con.execute("ROLLBACK")
                            raise
                        mark_retired(self._corpus_root(), live_gen)
                        self._sweep_generations()
                    else:
                        if not live.is_dir() or live.is_symlink():
                            raise CorpusError("span table is missing")
                        self.path = self._staging = live
                        self._db = self._table = None
                        self._fts_ready = False
                        yield
                        self.finalize_ingest()
                        self._db = self._table = None
                        if self._pending_armed:
                            self._con.execute("DELETE FROM pending_ops")
                        try:
                            self._con.execute("COMMIT")
                            committed = True
                        except BaseException:
                            if self._con.in_transaction:
                                self._con.execute("ROLLBACK")
                            raise
                        published = read_active_state(self._con)[2]
                        if published > 1 and published != self._session_version:
                            record_retirement(
                                generation_root(self._corpus_root(), live_gen),
                                published,
                            )
                except BaseException:
                    if self._con.in_transaction:
                        self._con.execute("ROLLBACK")
                        self.settings = original
                        self._roots = original_roots
                    if rebuild and not committed and staged_rebuild_gen is not None:
                        drop_generation(self._corpus_root(), staged_rebuild_gen)
                    raise
                finally:
                    self._staging = None
                    self._allow_drift = False
                    self._rebuild = False
                    self._incremental = False
                    self._publish_gen = None
                    self._rebuild_rows = []
                    self._rebuild_dim = 0
                    self._span_deletes = set()
                    self.path = _published_path(
                        self.settings, self.corpus_id, self._con
                    )
                    self._db = self._table = None
                    self._revision, self._spans_gen, self._spans_lance_version = (
                        read_active_state(self._con)
                    )
                    self._fts_ready = False
                    self._span_writes = 0
                    self._pending_armed = False
                if committed and after_commit is not None:
                    after_commit()
                self._deferred_cache_hashes = set()
                if committed and self._grace_min() <= 0:
                    self._reclaim_expired()
                    self._bind(self.settings, allow_drift=rebuild)
            finally:
                self._release_writer()
                lock.__exit__(None, None, None)

    def _connect(self) -> lancedb.DBConnection:
        if self._db is None:
            if not self.path.exists():
                raise CorpusError("span table is missing")
            self._db = lancedb.connect(str(self.path))
        return self._db

    def _table_names(self) -> set[str]:
        if not self.path.exists() and self._db is None:
            return set()
        listing = self._connect().list_tables()
        names = listing.tables if hasattr(listing, "tables") else list(listing)
        return set(names)

    def _open_head_table(self) -> lancedb.table.Table | None:
        if self.table_name not in self._table_names():
            return None
        return self._connect().open_table(self.table_name)

    def _pin_table(self, tbl: lancedb.table.Table) -> lancedb.table.Table | None:
        if self._owns_writer() or self._staging is not None:
            return tbl
        _revision, _gen, recorded = read_active_state(self._con)
        pending = read_pending_ops(self._con)
        if recorded <= 0:
            return None if pending is not None else tbl
        tbl.checkout(recorded)
        return tbl

    def _open_table(self) -> lancedb.table.Table | None:
        if self._table is not None:
            return self._table
        tbl = self._open_head_table()
        if tbl is None:
            return None
        pinned = self._pin_table(tbl)
        self._table = pinned
        return pinned

    def _span_select(self, tbl: lancedb.table.Table) -> list[str]:
        return lance_select_columns(tbl, "source_key")

    def _host_path(self, source_key: str) -> str:
        return str(
            source_key_to_path(source_key, self._roots, require_available=False)
        )

    def _key_for(self, source: str) -> str:
        text = str(source or "")
        if not text:
            raise CorpusError("source key is invalid")
        if ":" in text and not text.startswith("/") and not Path(text).is_absolute():
            root_id = text.split(":", 1)[0]
            if _ROOT_ID_RE.fullmatch(root_id):
                return canonicalize_source_key(text, self._roots)
        return path_to_source_key(text, self._roots)

    def _hits(self, rows: Sequence[dict[str, Any]], **scores: Any) -> list[dict[str, Any]]:
        hits = []
        for row in rows:
            key = str(row.get("source_key") or "")
            if not key or not row.get("text"):
                continue
            hits.append(
                _row_to_hit(
                    row, self._host_path(key), corpus_id=self.corpus_id, **scores
                )
            )
        return hits

    def _buffered_ids(self) -> set[str]:
        return {str(row["id"]) for row in self._rebuild_rows}

    def _flush_rebuild_buffer(self, *, force: bool = False) -> None:
        if not self._rebuild_rows and not (force and self._span_deletes):
            return
        from grain.store.lifecycle import REBUILD_BATCH_SIZE

        if not force and len(self._rebuild_rows) < REBUILD_BATCH_SIZE:
            return
        by_id: dict[str, dict[str, Any]] = {}
        for row in self._rebuild_rows:
            by_id[str(row["id"])] = row
        rows = list(by_id.values())
        dim = self._rebuild_dim
        schema = span_schema(dim) if dim else None
        drop = set(self._span_deletes)
        drop.update(str(row["id"]) for row in rows)
        try:
            tbl = self._open_table()
            # Lance commits a new version even when a delete matches nothing.
            present = lance_existing_ids(tbl, list(drop)) if drop and tbl is not None else set()
            if present or rows:
                self._arm_write()
            if present and tbl is not None:
                lance_delete_ids(tbl, sorted(present))
                self._table = None
                tbl = self._open_table()
            if rows:
                if schema is None:
                    raise ValueError("span vector dimension does not match the stored schema")
                if tbl is None:
                    first = rows[:REBUILD_BATCH_SIZE]
                    rest = rows[REBUILD_BATCH_SIZE:]
                    self._table = self._connect().create_table(
                        self.table_name, data=first, schema=schema
                    )
                    if rest:
                        add_span_rows(self._table, rest, schema)
                else:
                    add_span_rows(tbl, rows, schema)
        except Exception as exc:
            self._disk_full(exc)
            raise
        self._rebuild_rows = []
        self._span_deletes = set()
        self._table = None
        self._fts_ready = False

    def count(self) -> int:
        self._revalidate()
        tbl = self._open_table()
        stored = 0 if tbl is None else int(tbl.count_rows())
        buffered = self._buffered_ids()
        deleted = self._span_deletes
        if tbl is None:
            return len(buffered)
        live_deleted = len(lance_existing_ids(tbl, list(deleted))) if deleted else 0
        extra = buffered - lance_existing_ids(tbl, list(buffered)) if buffered else set()
        return stored - live_deleted + len(extra)

    def existing_ids(self, ids: Sequence[str]) -> set[str]:
        self._revalidate()
        wanted = {str(cid) for cid in ids}
        found = (wanted & self._buffered_ids()) - self._span_deletes
        remaining = [cid for cid in ids if str(cid) not in found and str(cid) not in self._span_deletes]
        tbl = self._open_table()
        if tbl is not None and remaining:
            found.update(lance_existing_ids(tbl, remaining) - self._span_deletes)
        return found

    def ids_for_source(self, source: str) -> list[str]:
        self._revalidate()
        key = self._key_for(source)
        found = [
            str(row["id"])
            for row in self._rebuild_rows
            if str(row.get("source_key") or "") == key
            and str(row["id"]) not in self._span_deletes
        ]
        seen = set(found)
        tbl = self._open_table()
        if tbl is not None:
            for cid in lance_ids_where(tbl, "source_key", key):
                if cid not in seen and cid not in self._span_deletes:
                    found.append(cid)
                    seen.add(cid)
        return found

    def spans_for_source(self, source: str) -> list[dict[str, Any]]:
        self._revalidate()
        if not source:
            return []
        key = self._key_for(source)
        rows = [
            row
            for row in self._rebuild_rows
            if str(row.get("source_key") or "") == key
            and str(row.get("id") or "") not in self._span_deletes
        ]
        seen = {str(row.get("id") or "") for row in rows}
        tbl = self._open_table()
        if tbl is not None:
            for row in lance_rows_where(tbl, "source_key", key, self._span_select(tbl)):
                cid = str(row.get("id") or "")
                if cid not in seen and cid not in self._span_deletes:
                    rows.append(row)
                    seen.add(cid)
        elif not rows:
            return []
        hits = self._hits(rows)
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
        if self._incremental:
            return
        if self._span_writes >= 200 and tbl is not None:
            self._optimize_table(tbl)
            self._span_writes = 0
            self._table = None

    def span_at(self, source: str, span_id: str) -> dict[str, Any] | None:
        """One span of `source`, or None when that source does not hold it."""
        self._revalidate()
        if not source or not span_id:
            return None
        key = self._key_for(source)
        cid = str(span_id)
        if self._rebuild_rows or self._span_deletes:
            return next((hit for hit in self.spans_for_source(source) if hit["id"] == cid), None)
        tbl = self._open_table()
        if tbl is None:
            return None
        row = lance_rows_for_ids(tbl, [cid], self._span_select(tbl)).get(cid)
        if row is None or str(row.get("source_key") or "") != key:
            return None
        return _row_to_hit(row, self._host_path(key), corpus_id=self.corpus_id)

    def span_neighbors(
        self,
        source: str,
        locus: tuple[int, int, str],
        *,
        before: bool,
        limit: int,
    ) -> list[dict[str, Any]]:
        """At most `limit` spans of `source` beside `(page, ordinal, id)`, nearest first."""
        self._revalidate()
        if not source or limit <= 0:
            return []
        key = self._key_for(source)
        if self._rebuild_rows or self._span_deletes:
            hits = self.spans_for_source(source)
            if before:
                hits.reverse()
            side = []
            for hit in hits:
                meta = hit["metadata"]
                at = span_locus({"page": meta["page"], "ordinal": meta["ordinal"], "id": hit["id"]})
                if (at < locus) if before else (at > locus):
                    side.append(hit)
                    if len(side) == limit:
                        break
            return side
        tbl = self._open_table()
        if tbl is None:
            return []
        return self._hits(
            lance_neighbor_rows(
                tbl, key, locus, before=before, limit=limit, select=self._span_select(tbl)
            )
        )

    def iter_spans(self) -> Iterable[dict[str, Any]]:
        """Stream spans in bounded batches from one snapshot."""
        with self._lock:
            self._revalidate()
            buffered = self._buffered_ids()
            deleted = set(self._span_deletes)
            roots = dict(self._roots)
            pending = [
                dict(row)
                for row in self._rebuild_rows
                if str(row.get("id") or "") not in deleted
            ]
            batches = None
            tbl = self._open_table()
            if tbl is not None and tbl.count_rows() > 0:
                cols = self._span_select(tbl)
                if "id" in cols and "text" in cols:
                    batches = lance_scan(tbl, cols)

        def located(row: dict[str, Any]) -> dict[str, Any]:
            key = str(row.get("source_key") or "")
            row["source"] = (
                str(source_key_to_path(key, roots, require_available=False))
                if key
                else ""
            )
            return row

        try:
            for row in pending:
                yield located(row)
            if batches is None:
                return
            while True:
                with self._lock:
                    batch = next(batches, None)
                if batch is None:
                    return
                for row in batch.to_pylist():
                    cid = str(row.get("id") or "")
                    if cid in buffered or cid in deleted:
                        continue
                    yield located(row)
        finally:
            if batches is not None:
                batches.close()

    def _ensure_document(self, source_key: str) -> None:
        if self._exists("SELECT 1 FROM documents WHERE source_key = ?", (source_key,)):
            return
        self._write(
            "INSERT OR IGNORE INTO documents "
            "(source_key, sha256, mtime, size, status) VALUES (?, '', 0, 0, 'ok')",
            (source_key,),
        )

    def upsert(
        self,
        chunks: Sequence[dict[str, Any]],
        vectors: Sequence[list[float]],
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("expected one vector per span")
        if not chunks:
            self._ensure_writable()
            return 0
        if self._staging is None:
            with self.ingest_session(self.settings, rebuild=False):
                return self.upsert(chunks, vectors)
        self._ensure_writable()
        widths = {len(vector) for vector in vectors}
        if len(widths) != 1 or 0 in widths:
            raise ValueError("span vectors must have one common positive dimension")
        (dim,) = widths
        tbl = self._open_table()
        if tbl is not None and tbl.schema.field("vector").type.list_size != dim:
            raise ValueError("span vector dimension does not match the stored schema")
        stored_dim = int(
            self._con.execute(
                "SELECT embedding_dim FROM corpus_meta WHERE one = 1"
            ).fetchone()[0]
        )
        if stored_dim not in {0, dim}:
            raise ValueError("span vector dimension does not match the stored schema")

        rows = []
        for chunk, vec in zip(chunks, vectors, strict=True):
            key = self._key_for(str(chunk["path"]))
            self._ensure_document(key)
            rows.append(
                {
                    "id": str(chunk["id"]),
                    "text": str(chunk["chunk"]),
                    "source_key": key,
                    "page": int(chunk["page_number"]),
                    "ordinal": int(chunk["ordinal"]),
                    "role": str(chunk.get("role") or "body"),
                    "headings": _normalize_headings(chunk.get("headings")),
                    "vector": [float(x) for x in vec],
                }
            )
        if self._buffering():
            by_id: dict[str, dict[str, Any]] = {}
            for row in rows:
                by_id[str(row["id"])] = row
            rows = list(by_id.values())
            if self._rebuild_dim not in {0, dim}:
                raise ValueError("span vector dimension does not match the stored schema")
            self._rebuild_dim = dim
            incoming = {str(row["id"]) for row in rows}
            self._span_deletes -= incoming
            self._rebuild_rows = [
                row for row in self._rebuild_rows if str(row["id"]) not in incoming
            ]
            self._rebuild_rows.extend(rows)
            self._flush_rebuild_buffer()
        elif tbl is None:
            self._table = self._connect().create_table(
                self.table_name, data=rows, schema=span_schema(dim)
            )
            self._fts_ready = False
        else:
            (
                tbl.merge_insert("id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(rows)
            )
            self._fts_ready = False
            self._note_span_write(tbl)
        if stored_dim != dim:
            self._write(
                "UPDATE corpus_meta SET embedding_dim = ? WHERE one = 1",
                (dim,),
            )
        self._bump_revision()
        return len(rows)

    def refresh_span_metadata(self, chunks: Sequence[dict[str, Any]]) -> set[str]:
        if self._staging is None:
            with self.ingest_session(self.settings, rebuild=False):
                return self.refresh_span_metadata(chunks)
        self._ensure_writable()
        if not chunks:
            return set()
        desired = {
            str(chunk["id"]): (
                str(chunk.get("role") or "body"),
                tuple(_normalize_headings(chunk.get("headings"))),
            )
            for chunk in chunks
        }
        found: set[str] = set()
        if self._rebuild_rows:
            for row in self._rebuild_rows:
                cid = str(row.get("id") or "")
                if cid not in desired:
                    continue
                found.add(cid)
                role, headings = desired[cid]
                row["role"] = role
                row["headings"] = list(headings)
        tbl = self._open_table()
        if tbl is None:
            return found
        ids = [cid for cid in desired if cid not in found and cid not in self._span_deletes]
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
                if cid in self._span_deletes:
                    continue
                found.add(cid)
                prior = (
                    str(row.get("role") or "body"),
                    tuple(_normalize_headings(row.get("headings"))),
                )
                if prior != desired[cid]:
                    grouped.setdefault(desired[cid], []).append(cid)
        if grouped:
            self._arm_write()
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

    def delete_ids(self, ids: Sequence[str]) -> None:
        if self._staging is None:
            with self.ingest_session(self.settings, rebuild=False):
                self.delete_ids(ids)
            return
        self._ensure_writable()
        unique = list(dict.fromkeys(str(cid) for cid in ids))
        drop = set(unique)
        present = self.existing_ids(unique) if unique else set()
        if drop and self._rebuild_rows:
            self._rebuild_rows = [
                row for row in self._rebuild_rows if str(row.get("id") or "") not in drop
            ]
        if self._buffering():
            self._span_deletes.update(drop)
        else:
            tbl = self._open_table()
            if tbl is not None and unique:
                lance_delete_ids(tbl, unique)
        before = self._con.total_changes
        self.delete_needles_for_ids(unique)
        if present or self._con.total_changes != before:
            self._bump_revision()

    def vector_search(
        self,
        qvec: list[float],
        *,
        k: int,
        min_cosine: float,
    ) -> list[dict[str, Any]]:
        self._revalidate()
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
            key = str(row.get("source_key") or "")
            hits.append(
                _row_to_hit(
                    row,
                    self._host_path(key),
                    distance=float(dist),
                    cosine=cosine,
                    corpus_id=self.corpus_id,
                )
            )
        return hits

    def lexical_search(self, query: str, *, k: int) -> list[dict[str, Any]]:
        self._revalidate()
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
            key = str(row.get("source_key") or "")
            hits.append(
                _row_to_hit(
                    row,
                    self._host_path(key),
                    distance=None,
                    bm25=float(score) if score is not None else 0.0,
                    corpus_id=self.corpus_id,
                )
            )
        return hits

    def exact_search(self, token: str, *, limit: int = 50) -> list[dict[str, Any]]:
        self._revalidate()
        tbl = self._open_table()
        if tbl is None or not token or limit <= 0 or tbl.count_rows() == 0:
            return []
        rows = lance_exact_rows(
            tbl, token, limit=limit, select=self._span_select(tbl)
        )
        return self._hits(rows)

    def resolve(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        self._revalidate()
        tbl = self._open_table()
        if tbl is None or not ids:
            return []
        wanted = list(dict.fromkeys(str(cid) for cid in ids))
        rows = lance_rows_for_ids(tbl, wanted, self._span_select(tbl))
        hits = []
        for cid in wanted:
            row = rows.get(cid)
            if row is None:
                continue
            key = str(row.get("source_key") or "")
            hits.append(
                _row_to_hit(row, self._host_path(key), corpus_id=self.corpus_id)
            )
        return hits

    def _manifest_from_row(self, row: sqlite3.Row | tuple[Any, ...]) -> FileManifest:
        (
            source_key,
            sha256,
            mtime,
            size,
            chunk_count,
            doc_date,
            status,
            duplicate_of,
            stamp,
            error,
            reader,
            fallback_from,
            review_tags,
        ) = row
        dup = str(duplicate_of or "")
        if dup:
            try:
                dup = self._host_path(dup)
            except CorpusError:
                pass
        return FileManifest(
            source=self._host_path(str(source_key)),
            sha256=str(sha256 or ""),
            mtime=float(mtime or 0.0),
            size=int(size or 0),
            chunk_count=int(chunk_count or 0),
            doc_date=str(doc_date or ""),
            status=str(status or MANIFEST_STATUS_OK),
            duplicate_of=dup,
            stamp=str(stamp or ""),
            error=str(error or ""),
            reader=str(reader or ""),
            fallback_from=str(fallback_from or ""),
            review_tags=str(review_tags or ""),
        )

    _DOCUMENT_SELECT = (
        "SELECT source_key, sha256, mtime, size, chunk_count, doc_date, status, "
        "duplicate_of, stamp, error, reader, fallback_from, review_tags FROM documents"
    )

    def list_sources(self) -> set[Path]:
        self._revalidate()
        rows = self._con.execute(
            "SELECT source_key, status FROM documents"
        ).fetchall()
        if rows:
            return {
                Path(self._host_path(str(source_key)))
                for source_key, status in rows
                if str(status or "") in {MANIFEST_STATUS_OK, MANIFEST_STATUS_DUPLICATE}
            }
        tbl = self._open_table()
        if tbl is None or tbl.count_rows() == 0:
            return set()
        keys = tbl.search().select(["source_key"]).to_arrow().column("source_key").to_pylist()
        return {Path(self._host_path(str(key))) for key in keys if key}

    def get_manifest(self, source: str) -> FileManifest | None:
        self._revalidate()
        key = self._key_for(source)
        row = self._con.execute(
            self._DOCUMENT_SELECT + " WHERE source_key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return self._manifest_from_row(row)

    def upsert_manifest(self, entry: FileManifest) -> None:
        self._ensure_writable()
        key = self._key_for(entry.source)
        duplicate_of = ""
        if entry.duplicate_of:
            duplicate_of = self._key_for(entry.duplicate_of)
        values = (
            key,
            entry.sha256,
            float(entry.mtime),
            int(entry.size),
            int(entry.chunk_count),
            entry.doc_date,
            entry.status,
            duplicate_of,
            entry.stamp,
            entry.error,
            entry.reader,
            entry.fallback_from,
            entry.review_tags,
        )
        current = self._con.execute(
            self._DOCUMENT_SELECT + " WHERE source_key = ?", (key,)
        ).fetchone()
        if current is not None and tuple(current) == values:
            return
        self._write(
            "INSERT INTO documents ("
            "source_key, sha256, mtime, size, chunk_count, doc_date, status, "
            "duplicate_of, stamp, error, reader, fallback_from, parse_cache_key, review_tags"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?) "
            "ON CONFLICT(source_key) DO UPDATE SET "
            "sha256=excluded.sha256, mtime=excluded.mtime, size=excluded.size, "
            "chunk_count=excluded.chunk_count, doc_date=excluded.doc_date, "
            "status=excluded.status, duplicate_of=excluded.duplicate_of, "
            "stamp=excluded.stamp, error=excluded.error, reader=excluded.reader, "
            "fallback_from=excluded.fallback_from, review_tags=excluded.review_tags, "
            "parse_cache_key=CASE WHEN excluded.parse_cache_key = '' "
            "THEN documents.parse_cache_key ELSE excluded.parse_cache_key END",
            values,
        )
        self._bump_revision()

    def set_parse_cache_key(self, source: str, cache_key: str) -> None:
        self._ensure_writable()
        key = self._key_for(source)
        value = str(cache_key or "")
        if not self._exists(
            "SELECT 1 FROM documents WHERE source_key = ? AND parse_cache_key != ?",
            (key, value),
        ):
            return
        self._write(
            "UPDATE documents SET parse_cache_key = ? WHERE source_key = ?",
            (value, key),
        )
        self._bump_revision()

    def parse_cache_key_for(self, source: str) -> str:
        self._revalidate()
        key = self._key_for(source)
        row = self._con.execute(
            "SELECT parse_cache_key FROM documents WHERE source_key = ?",
            (key,),
        ).fetchone()
        return str(row[0] or "") if row is not None else ""

    def delete_manifest(self, source: str) -> None:
        self._ensure_writable()
        key = self._key_for(source)
        if not self._exists("SELECT 1 FROM documents WHERE source_key = ?", (key,)):
            return
        self._write("DELETE FROM documents WHERE source_key = ?", (key,))
        self._bump_revision()

    def list_manifest(self) -> list[FileManifest]:
        self._revalidate()
        rows = self._con.execute(self._DOCUMENT_SELECT).fetchall()
        return [self._manifest_from_row(row) for row in rows]

    def find_manifest_by_sha256(self, sha256: str) -> FileManifest | None:
        self._revalidate()
        if not sha256:
            return None
        row = self._con.execute(
            self._DOCUMENT_SELECT + " WHERE sha256 = ? AND status = ? LIMIT 1",
            (sha256, MANIFEST_STATUS_OK),
        ).fetchone()
        if row is None:
            return None
        return self._manifest_from_row(row)

    def manifests_for_sha256(self, sha256: str) -> list[FileManifest]:
        """Indexed lookup of every document row sharing this content hash."""
        self._revalidate()
        if not sha256:
            return []
        rows = self._con.execute(
            self._DOCUMENT_SELECT + " WHERE sha256 = ?",
            (sha256,),
        ).fetchall()
        return [self._manifest_from_row(row) for row in rows]

    def document_row(self, source_key: str) -> dict[str, Any] | None:
        """Point lookup of one documents row by `source_key`."""
        self._revalidate()
        row = self._con.execute(
            "SELECT source_key, sha256, status, parse_cache_key, reader, duplicate_of, "
            "mtime, size FROM documents WHERE source_key = ?",
            (source_key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "source_key": str(row[0]),
            "sha256": str(row[1] or ""),
            "status": str(row[2] or ""),
            "parse_cache_key": str(row[3] or ""),
            "reader": str(row[4] or ""),
            "duplicate_of": str(row[5] or ""),
            "mtime": float(row[6] or 0.0),
            "size": int(row[7] or 0),
        }

    def list_document_index(self) -> list[dict[str, Any]]:
        """Enumerate documents without resolving host paths."""
        self._revalidate()
        rows = self._con.execute(
            "SELECT source_key, sha256, status, parse_cache_key, chunk_count FROM documents"
        ).fetchall()
        return [
            {
                "source_key": str(source_key),
                "sha256": str(sha256 or ""),
                "status": str(status or ""),
                "parse_cache_key": str(parse_cache_key or ""),
                "chunk_count": int(chunk_count or 0),
            }
            for source_key, sha256, status, parse_cache_key, chunk_count in rows
        ]

    def document_rows_for_sha256(self, sha256: str) -> list[dict[str, Any]]:
        """Indexed document rows for one hash, without resolving host paths."""
        self._revalidate()
        if not sha256:
            return []
        rows = self._con.execute(
            "SELECT source_key, sha256, status, parse_cache_key, duplicate_of, reader "
            "FROM documents WHERE sha256 = ?",
            (sha256,),
        ).fetchall()
        return [
            {
                "source_key": str(source_key),
                "sha256": str(digest or ""),
                "status": str(status or ""),
                "parse_cache_key": str(parse_cache_key or ""),
                "duplicate_of": str(duplicate_of or ""),
                "reader": str(reader or ""),
            }
            for source_key, digest, status, parse_cache_key, duplicate_of, reader in rows
        ]

    def list_span_source_keys(self) -> set[str]:
        """Independently enumerate Lance span `source_key` values."""
        self._revalidate()
        tbl = self._open_table()
        if tbl is None or tbl.count_rows() == 0:
            return set()
        return lance_source_keys(tbl)

    def list_needle_source_keys(self) -> set[str]:
        """Independently enumerate needle `source_key` values."""
        self._revalidate()
        return sqlite_needle_source_keys(self._con)

    def recorded_root_identity(self, root_id: str) -> tuple[int, int] | None:
        return self._root_identities.get(root_id)

    def read_stamp(self) -> str | None:
        # Ingest may inspect the old stamp to diagnose settings drift.
        self._bind(self.settings, allow_drift=True)
        row = self._con.execute(
            "SELECT stamp FROM corpus_meta WHERE one = 1"
        ).fetchone()
        if row is None:
            return None
        value = str(row[0] or "")
        return value or None

    def write_stamp(self, stamp: str) -> None:
        self._ensure_writable()
        values = (str(stamp), str(self.settings.embedding_model))
        if self._exists(
            "SELECT 1 FROM corpus_meta WHERE one = 1 AND stamp = ? AND embedding_model = ?",
            values,
        ):
            return
        self._write(
            "UPDATE corpus_meta SET stamp = ?, embedding_model = ? WHERE one = 1",
            values,
        )
        self._bump_revision()

    def upsert_needles(self, needles: Sequence[Needle]) -> int:
        self._ensure_writable()
        if not needles:
            return 0
        written = 0
        changed = False
        for needle in needles:
            if not needle.key or not needle.span_id:
                continue
            key = self._key_for(needle.source)
            self._ensure_document(key)
            row_id = needle.row_id()
            values = (
                row_id,
                needle.key,
                needle.raw,
                needle.kind,
                needle.span_id,
                key,
                1 if needle.is_alt else 0,
                float(needle.confidence),
            )
            written += 1
            current = self._con.execute(
                "SELECT id, key, raw, kind, span_id, source_key, is_alt, confidence "
                "FROM needles WHERE id = ?",
                (row_id,),
            ).fetchone()
            if current is not None and tuple(current) == values:
                continue
            changed = True
            self._write(
                "INSERT INTO needles ("
                "id, key, raw, kind, span_id, source_key, is_alt, confidence"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "key=excluded.key, raw=excluded.raw, kind=excluded.kind, "
                "span_id=excluded.span_id, source_key=excluded.source_key, "
                "is_alt=excluded.is_alt, confidence=excluded.confidence",
                values,
            )
        if changed:
            self._bump_revision()
        return written

    def commit_needles(self) -> None:
        self._revalidate()

    def delete_needles_for_source(self, source: str) -> None:
        self._ensure_writable()
        key = self._key_for(source)
        if not self._exists("SELECT 1 FROM needles WHERE source_key = ? LIMIT 1", (key,)):
            return
        self._write("DELETE FROM needles WHERE source_key = ?", (key,))
        self._bump_revision()

    def delete_needles_for_ids(self, span_ids: Sequence[str]) -> None:
        self._ensure_writable()
        if not span_ids:
            return
        unique = list(dict.fromkeys(str(cid) for cid in span_ids))
        for start in range(0, len(unique), _IN_BATCH_SIZE):
            batch = unique[start : start + _IN_BATCH_SIZE]
            placeholders = ", ".join("?" for _ in batch)
            if not self._exists(
                f"SELECT 1 FROM needles WHERE span_id IN ({placeholders}) LIMIT 1",
                batch,
            ):
                continue
            self._write(
                f"DELETE FROM needles WHERE span_id IN ({placeholders})",
                batch,
            )

    def needle_search(
        self,
        keys: Sequence[str],
        *,
        limit: int = 50,
        truncated: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        self._revalidate()
        if not keys or limit <= 0:
            return []
        unique_keys = list(dict.fromkeys(str(k) for k in keys if k))
        if not unique_keys:
            return []
        fetch = needle_fetch_limit(
            limit,
            mult=self.settings.needle_fetch_mult,
            minimum=self.settings.needle_fetch_min,
        )
        span_ids: list[str] = []
        seen: set[str] = set()
        fetch_capped = False
        probe = fetch + 1 if truncated is not None else fetch
        stop_at = limit + 1 if truncated is not None else limit
        for start in range(0, len(unique_keys), _IN_BATCH_SIZE):
            batch = unique_keys[start : start + _IN_BATCH_SIZE]
            placeholders = ", ".join("?" for _ in batch)
            rows = self._con.execute(
                f"SELECT span_id, is_alt, key FROM needles WHERE key IN ({placeholders}) "
                f"LIMIT ?",
                [*batch, probe],
            ).fetchall()
            if truncated is not None and len(rows) > fetch:
                fetch_capped = True
                rows = rows[:fetch]
            rows = sorted(rows, key=lambda row: (bool(row[1]), str(row[2] or "")))
            for span_id, _is_alt, _key in rows:
                sid = str(span_id or "")
                if not sid or sid in seen:
                    continue
                seen.add(sid)
                span_ids.append(sid)
                if len(span_ids) >= stop_at:
                    break
            if len(span_ids) >= stop_at:
                break
        if truncated is not None:
            if len(span_ids) > limit:
                truncated.append("needle_limit")
            if fetch_capped:
                truncated.append("needle_fetch")
        if not span_ids:
            return []
        hits = self.resolve(span_ids[:limit])
        for hit in hits:
            hit["distance"] = None
            hit.setdefault("needle", True)
        return hits

    def clear_needles(self) -> None:
        self._ensure_writable()
        if not self._exists("SELECT 1 FROM needles LIMIT 1"):
            return
        self._write("DELETE FROM needles")
        self._bump_revision()

    @contextmanager
    def hold_writer_lock(self) -> Iterator[None]:
        if not self._writable:
            raise CorpusError("corpus handle is read-only")
        self._revalidate()
        try:
            with corpus_writer_lock(self._corpus_root()):
                self._recover_pending()
                self._claim_writer()
                try:
                    yield
                finally:
                    self._release_writer()
        except WriterBusyError as exc:
            raise CorpusError("corpus writer is busy") from exc

    def replace_needles(
        self,
        needles: Sequence[Needle],
        phrases: Sequence[str],
        *,
        overrides=None,
    ) -> int:
        """Replace needles and applied phrases in one SQLite transaction."""
        if not self._writable:
            raise CorpusError("corpus handle is read-only")
        self._revalidate()

        def publish() -> int:
            self._revalidate()
            rows = []
            for needle in needles:
                if not needle.key or not needle.span_id:
                    continue
                payload = needle.to_row()
                payload["source_key"] = self._key_for(needle.source)
                rows.append(payload)
            cleaned = sorted(
                {normalize_needle(p) for p in phrases if normalize_needle(p)}
            )
            self._con.execute("BEGIN IMMEDIATE")
            try:
                if overrides is not None:
                    from grain.needles.review import write_overrides_rows

                    write_overrides_rows(self._con, overrides)
                written = replace_sqlite_needles(self._con, rows, cleaned)
                self._bump_revision()
                self._con.execute("COMMIT")
            except Exception:
                if self._con.in_transaction:
                    self._con.execute("ROLLBACK")
                raise
            return written

        if self._owns_writer():
            return publish()
        try:
            with corpus_writer_lock(self._corpus_root()):
                self._recover_pending()
                self._claim_writer()
                try:
                    return publish()
                finally:
                    self._release_writer()
        except WriterBusyError as exc:
            raise CorpusError("corpus writer is busy") from exc

    def delete_source(self, source: str) -> None:
        from grain.structure import delete_sidecars_for_source

        if self._staging is None:
            def after_commit() -> None:
                self.drop_deferred_cache()

            with self.ingest_session(
                self.settings, rebuild=False, after_commit=after_commit
            ):
                self.delete_source(source)
            return
        self._ensure_writable()
        key = self._key_for(source)
        host = self._host_path(key)
        prior_sha = self._con.execute(
            "SELECT sha256 FROM documents WHERE source_key = ?",
            (key,),
        ).fetchone()
        buffered = len(self._rebuild_rows)
        if self._rebuild_rows:
            self._rebuild_rows = [
                row
                for row in self._rebuild_rows
                if str(row.get("source_key") or "") != key
            ]
        removed = len(self._rebuild_rows) != buffered
        if self._buffering():
            prior = [
                str(row["id"])
                for row in self._rebuild_rows
                if str(row.get("source_key") or "") == key
            ]
            tbl = self._open_table()
            if tbl is not None:
                prior.extend(lance_ids_where(tbl, "source_key", key))
            removed = removed or any(cid not in self._span_deletes for cid in prior)
            self._span_deletes.update(prior)
        else:
            tbl = self._open_table()
            if tbl is not None:
                tbl.delete(f"source_key = {_sql_quote(key)}")
                removed = True
        if prior_sha is not None:
            self._write("DELETE FROM documents WHERE source_key = ?", (key,))
            removed = True
        if self._incremental:
            digest = str(prior_sha[0] or "") if prior_sha is not None else ""
            if digest:
                self._deferred_cache_hashes.add(digest)
        elif not self._rebuild:
            delete_sidecars_for_source(
                self.settings.lance_dir,
                host,
                corpus_id=self.corpus_id,
                settings=self.settings,
            )
            delete_sidecars_for_source(
                self.settings.lance_dir,
                source,
                corpus_id=self.corpus_id,
                settings=self.settings,
            )
        if removed:
            self._bump_revision()

    def drop_deferred_cache(self) -> None:
        """Drop deferred parse/compare cache after a successful incremental commit."""
        from grain.structure import drop_cache_for_sha256

        for digest in list(self._deferred_cache_hashes):
            live = [
                entry
                for entry in self.manifests_for_sha256(digest)
                if entry.status in {MANIFEST_STATUS_OK, MANIFEST_STATUS_DUPLICATE}
            ]
            if live:
                continue
            drop_cache_for_sha256(
                self.settings.lance_dir,
                digest,
                corpus_id=self.corpus_id,
                settings=self.settings,
            )
        self._deferred_cache_hashes = set()

    def rekey_source(self, old_source: str, new_source: str) -> int:
        """Rewrite span identity for a rename, reusing stored vectors."""
        from grain.spans import span_id

        if self._staging is None:
            with self.ingest_session(self.settings, rebuild=False):
                return self.rekey_source(old_source, new_source)
        self._ensure_writable()
        old_key = self._key_for(old_source)
        new_key = self._key_for(new_source)
        if old_key == new_key:
            return 0
        occupied = self._con.execute(
            "SELECT 1 FROM documents WHERE source_key = ? LIMIT 1",
            (new_key,),
        ).fetchone()
        if occupied is not None:
            self.delete_source(new_source)
        tbl = self._open_table()
        rows: list[dict[str, Any]] = []
        if tbl is not None:
            select = [
                name
                for name in (
                    "id",
                    "text",
                    "source_key",
                    "page",
                    "ordinal",
                    "role",
                    "headings",
                    "vector",
                )
                if name in set(tbl.schema.names)
            ]
            rows = [
                row
                for row in lance_rows_where(tbl, "source_key", old_key, select)
                if str(row.get("id") or "") not in self._span_deletes
            ]
        rows.extend(
            row
            for row in self._rebuild_rows
            if str(row.get("source_key") or "") == old_key
        )
        rewritten: list[dict[str, Any]] = []
        id_map: dict[str, str] = {}
        for row in rows:
            text = str(row.get("text") or "")
            page = int(row.get("page") or 0)
            ordinal = int(row.get("ordinal") or 0)
            new_id = span_id(new_key, page, ordinal, text)
            id_map[str(row.get("id") or "")] = new_id
            rewritten.append(
                {
                    "id": new_id,
                    "text": text,
                    "source_key": new_key,
                    "page": page,
                    "ordinal": ordinal,
                    "role": str(row.get("role") or "body"),
                    "headings": _normalize_headings(row.get("headings")),
                    "vector": [float(x) for x in (row.get("vector") or [])],
                }
            )
        old_doc = self._con.execute(
            "SELECT sha256, mtime, size, chunk_count, doc_date, status, duplicate_of, "
            "stamp, error, reader, fallback_from, parse_cache_key, review_tags "
            "FROM documents WHERE source_key = ?",
            (old_key,),
        ).fetchone()
        needles = self._con.execute(
            "SELECT id, key, raw, kind, span_id, is_alt, confidence "
            "FROM needles WHERE source_key = ?",
            (old_key,),
        ).fetchall()
        if old_doc is not None:
            self._write(
                "INSERT INTO documents ("
                "source_key, sha256, mtime, size, chunk_count, doc_date, status, "
                "duplicate_of, stamp, error, reader, fallback_from, parse_cache_key, "
                "review_tags) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(source_key) DO UPDATE SET "
                "sha256=excluded.sha256, mtime=excluded.mtime, size=excluded.size, "
                "chunk_count=excluded.chunk_count, doc_date=excluded.doc_date, "
                "status=excluded.status, duplicate_of=excluded.duplicate_of, "
                "stamp=excluded.stamp, error=excluded.error, reader=excluded.reader, "
                "fallback_from=excluded.fallback_from, "
                "parse_cache_key=excluded.parse_cache_key, review_tags=excluded.review_tags",
                (new_key, *old_doc),
            )
        for needle_id, key, raw, kind, old_span, is_alt, confidence in needles:
            new_span = id_map.get(str(old_span), str(old_span))
            new_id = f"{new_span}|{key}|{int(is_alt)}"
            self._write("DELETE FROM needles WHERE id = ?", (needle_id,))
            self._write(
                "INSERT INTO needles ("
                "id, key, raw, kind, span_id, source_key, is_alt, confidence"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (new_id, key, raw, kind, new_span, new_key, int(is_alt), float(confidence)),
            )
        self.delete_source(old_source)
        self._rekey_reviews(old_key, new_key)
        if self._exists("SELECT 1 FROM documents WHERE duplicate_of = ? LIMIT 1", (old_key,)):
            self._write(
                "UPDATE documents SET duplicate_of = ? WHERE duplicate_of = ?",
                (new_key, old_key),
            )
        if rewritten:
            if self._rebuild_dim == 0:
                self._rebuild_dim = len(rewritten[0]["vector"])
            incoming = {str(row["id"]) for row in rewritten}
            self._span_deletes -= incoming
            self._rebuild_rows = [
                row for row in self._rebuild_rows if str(row["id"]) not in incoming
            ]
            self._rebuild_rows.extend(rewritten)
            self._flush_rebuild_buffer()
        self._bump_revision()
        return len(rewritten)

    def _promote_duplicate_host(self, old_key: str, new_key: str) -> None:
        """Move indexed spans onto a surviving duplicate without treating it as a rename."""
        from grain.spans import span_id

        if self._staging is None:
            raise CorpusError("duplicate promotion requires an ingest session")
        self._ensure_writable()
        if old_key == new_key:
            return
        survivor = self._con.execute(
            "SELECT sha256, mtime, size, chunk_count, doc_date, status, duplicate_of, "
            "stamp, error, reader, fallback_from, parse_cache_key, review_tags "
            "FROM documents WHERE source_key = ?",
            (new_key,),
        ).fetchone()
        old_doc = self._con.execute(
            "SELECT sha256, mtime, size, chunk_count, doc_date, status, duplicate_of, "
            "stamp, error, reader, fallback_from, parse_cache_key, review_tags "
            "FROM documents WHERE source_key = ?",
            (old_key,),
        ).fetchone()
        if survivor is None or old_doc is None:
            raise CorpusError("duplicate promotion target is missing")
        tbl = self._open_table()
        rows: list[dict[str, Any]] = []
        if tbl is not None:
            select = [
                name
                for name in (
                    "id",
                    "text",
                    "source_key",
                    "page",
                    "ordinal",
                    "role",
                    "headings",
                    "vector",
                )
                if name in set(tbl.schema.names)
            ]
            rows = [
                row
                for row in lance_rows_where(tbl, "source_key", old_key, select)
                if str(row.get("id") or "") not in self._span_deletes
            ]
        rows.extend(
            row
            for row in self._rebuild_rows
            if str(row.get("source_key") or "") == old_key
        )
        rewritten: list[dict[str, Any]] = []
        id_map: dict[str, str] = {}
        for row in rows:
            text = str(row.get("text") or "")
            page = int(row.get("page") or 0)
            ordinal = int(row.get("ordinal") or 0)
            new_id = span_id(new_key, page, ordinal, text)
            id_map[str(row.get("id") or "")] = new_id
            rewritten.append(
                {
                    "id": new_id,
                    "text": text,
                    "source_key": new_key,
                    "page": page,
                    "ordinal": ordinal,
                    "role": str(row.get("role") or "body"),
                    "headings": _normalize_headings(row.get("headings")),
                    "vector": [float(x) for x in (row.get("vector") or [])],
                }
            )
        needles = self._con.execute(
            "SELECT id, key, raw, kind, span_id, is_alt, confidence "
            "FROM needles WHERE source_key = ?",
            (old_key,),
        ).fetchall()
        self._write(
            "UPDATE documents SET sha256 = ?, chunk_count = ?, status = ?, "
            "duplicate_of = ?, stamp = ?, error = ?, reader = ?, fallback_from = ?, "
            "parse_cache_key = ? WHERE source_key = ?",
            (
                str(old_doc[0] or ""),
                int(old_doc[3] or 0),
                MANIFEST_STATUS_OK,
                "",
                str(old_doc[7] or ""),
                "",
                str(old_doc[9] or ""),
                str(old_doc[10] or ""),
                str(old_doc[11] or ""),
                new_key,
            ),
        )
        for needle_id, key, raw, kind, old_span, is_alt, confidence in needles:
            new_span = id_map.get(str(old_span), str(old_span))
            new_id = f"{new_span}|{key}|{int(is_alt)}"
            self._write("DELETE FROM needles WHERE id = ?", (needle_id,))
            self._write(
                "INSERT INTO needles ("
                "id, key, raw, kind, span_id, source_key, is_alt, confidence"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (new_id, key, raw, kind, new_span, new_key, int(is_alt), float(confidence)),
            )
        self.delete_source(old_key)
        if self._exists("SELECT 1 FROM documents WHERE duplicate_of = ? LIMIT 1", (old_key,)):
            self._write(
                "UPDATE documents SET duplicate_of = ? WHERE duplicate_of = ?",
                (new_key, old_key),
            )
        if rewritten:
            if self._rebuild_dim == 0:
                self._rebuild_dim = len(rewritten[0]["vector"])
            incoming = {str(row["id"]) for row in rewritten}
            self._span_deletes -= incoming
            self._rebuild_rows = [
                row for row in self._rebuild_rows if str(row["id"]) not in incoming
            ]
            self._rebuild_rows.extend(rewritten)
            self._flush_rebuild_buffer()
        self._bump_revision()

    def _drop_root_curation(self, root_id: str) -> None:
        prefix = f"{root_id}:%"
        self._write("DELETE FROM reader_reviews WHERE source_key LIKE ?", (prefix,))
        self._write("DELETE FROM reader_suggestions WHERE source_key LIKE ?", (prefix,))

    def _replace_review(self, key: str, entry) -> None:
        from grain.readers.review import write_file_review_rows

        # Deleting a review cascades to its tags.
        self._write("DELETE FROM reader_reviews WHERE source_key = ?", (key,))
        write_file_review_rows(self._con, key, entry)

    def inherit_skip_index(self, source: str) -> None:
        """Add `skip_index` to a source's review inside an ingest session."""
        from grain.readers.review import load_file_review_rows, with_skip_index

        if self._staging is None:
            raise CorpusError("inherited review requires an ingest session")
        self._ensure_writable()
        key = self._key_for(source)
        entry = load_file_review_rows(self._con, key)
        if entry is not None and entry.skip_index:
            return
        self._replace_review(key, with_skip_index(entry))
        self._bump_revision()

    def _rekey_reviews(self, old_key: str, new_key: str) -> None:
        """Move review rows with a renamed source, merging any at `new_key`."""
        from grain.readers.review import load_file_review_rows, merge_renamed_review

        moved = load_file_review_rows(self._con, old_key)
        if moved is not None:
            current = load_file_review_rows(self._con, new_key)
            self._replace_review(new_key, merge_renamed_review(moved, current))
            self._write("DELETE FROM reader_reviews WHERE source_key = ?", (old_key,))
        if self._exists(
            "SELECT 1 FROM reader_suggestions WHERE source_key = ? LIMIT 1", (old_key,)
        ):
            self._write(
                "DELETE FROM reader_suggestions WHERE source_key = ?", (new_key,)
            )
            self._write(
                "UPDATE reader_suggestions SET source_key = ? WHERE source_key = ?",
                (new_key, old_key),
            )

    def relocate_root(self, root_id: str, new_path: Path) -> None:
        """Point a bound root at a new mount. Does not re-parse or re-embed."""
        if not self._writable:
            raise CorpusError("corpus handle is read-only")
        target = Path(new_path)
        resolved = _root_available(target)
        if root_id not in self._roots:
            raise CorpusError("corpus root is not bound")
        proposed = {**self._roots, root_id: resolved}
        _validate_root_map(proposed)
        try:
            with corpus_writer_lock(self._corpus_root()):
                self._recover_pending()
                self._con.execute("BEGIN IMMEDIATE")
                try:
                    identity = root_identity(resolved) or (0, 0)
                    cursor = self._con.execute(
                        "UPDATE corpus_roots SET path = ?, device_id = ?, inode = ?, "
                        "last_seen_utc = ?, status = ?, mount_sentinel = ? "
                        "WHERE root_id = ?",
                        (
                            str(resolved),
                            int(identity[0]),
                            int(identity[1]),
                            _utc_now(),
                            "ok",
                            mount_sentinel_for(resolved),
                            root_id,
                        ),
                    )
                    if int(cursor.rowcount or 0) != 1:
                        raise CorpusError("corpus root is not bound")
                    self._bump_revision()
                    self._con.execute("COMMIT")
                except Exception:
                    if self._con.in_transaction:
                        self._con.execute("ROLLBACK")
                    raise
        except WriterBusyError as exc:
            raise CorpusError("corpus writer is busy") from exc
        prior_roots = str(getattr(self.settings, "corpus_roots", "") or "").strip()
        if root_id == DEFAULT_ROOT_ID:
            self.settings = replace(self.settings, raw_docs_dir=resolved)
        if prior_roots or len(proposed) > 1:
            self.settings = replace(
                self.settings,
                corpus_roots=format_corpus_roots_setting(proposed),
            )
        self._roots[root_id] = resolved
        identity = root_identity(resolved)
        if identity is None:
            self._root_identities.pop(root_id, None)
        else:
            self._root_identities[root_id] = identity

    def add_root(self, root_id: str, path: Path) -> None:
        """Bind a new corpus root. Does not ingest its files."""
        if not self._writable:
            raise CorpusError("corpus handle is read-only")
        root_id = _require_root_id(root_id)
        if root_id in self._roots:
            raise CorpusError("corpus root is already bound")
        resolved = _root_available(Path(path))
        proposed = {**self._roots, root_id: resolved}
        _validate_root_map(proposed)
        try:
            with corpus_writer_lock(self._corpus_root()):
                self._recover_pending()
                self._con.execute("BEGIN IMMEDIATE")
                try:
                    _insert_root(self._con, root_id, resolved)
                    self._bump_revision()
                    self._con.execute("COMMIT")
                except Exception:
                    if self._con.in_transaction:
                        self._con.execute("ROLLBACK")
                    raise
        except WriterBusyError as exc:
            raise CorpusError("corpus writer is busy") from exc
        self._roots[root_id] = resolved
        self.settings = replace(
            self.settings,
            corpus_roots=format_corpus_roots_setting(self._roots),
        )
        identity = root_identity(resolved)
        if identity is not None:
            self._root_identities[root_id] = identity

    def remove_root(self, root_id: str, *, prune: bool = False) -> None:
        """Unbind a corpus root. `--prune` deletes that root's indexed documents."""
        if not self._writable:
            raise CorpusError("corpus handle is read-only")
        root_id = _require_root_id(root_id)
        if root_id not in self._roots:
            raise CorpusError("corpus root is not bound")
        if len(self._roots) <= 1:
            raise CorpusError("cannot remove the last corpus root")
        prefix = f"{root_id}:"
        remaining = {key: path for key, path in self._roots.items() if key != root_id}

        def _root_keys() -> list[str]:
            return [
                str(row[0])
                for row in self._con.execute(
                    "SELECT source_key FROM documents WHERE source_key LIKE ?",
                    (prefix + "%",),
                )
            ]

        def _prune_documents(keys: list[str]) -> None:
            ok_keys: list[str] = []
            other_keys: list[str] = []
            for key in keys:
                row = self.document_row(key)
                if (
                    row is not None
                    and str(row.get("status") or "") == MANIFEST_STATUS_OK
                    and str(row.get("sha256") or "")
                ):
                    ok_keys.append(key)
                else:
                    other_keys.append(key)
            for key in ok_keys:
                row = self.document_row(key)
                if row is None:
                    continue
                survivors = sorted(
                    item["source_key"]
                    for item in self.document_rows_for_sha256(str(row["sha256"]))
                    if not str(item["source_key"]).startswith(prefix)
                    and item["status"] == MANIFEST_STATUS_DUPLICATE
                )
                if survivors:
                    self._promote_duplicate_host(key, survivors[0])
                    continue
                self.delete_source(key)
            for key in other_keys:
                if self.document_row(key) is not None:
                    self.delete_source(key)

        try:
            def after_commit() -> None:
                self.drop_deferred_cache()

            with self.ingest_session(
                self.settings, rebuild=False, after_commit=after_commit
            ):
                keys = _root_keys()
                if keys and not prune:
                    raise CorpusError("corpus root still has indexed documents")
                if prune and keys:
                    _prune_documents(keys)
                leftover = _root_keys()
                if leftover:
                    raise CorpusError("corpus root still has indexed documents")
                self._drop_root_curation(root_id)
                self._write(
                    "DELETE FROM corpus_roots WHERE root_id = ?", (root_id,)
                )
                self._bump_revision()
                prior_roots = str(
                    getattr(self.settings, "corpus_roots", "") or ""
                ).strip()
                if prior_roots or len(remaining) > 1:
                    corpus_roots = format_corpus_roots_setting(remaining)
                elif DEFAULT_ROOT_ID in remaining:
                    corpus_roots = ""
                else:
                    corpus_roots = format_corpus_roots_setting(remaining)
                self.settings = replace(self.settings, corpus_roots=corpus_roots)
                self._roots = remaining
        except WriterBusyError as exc:
            raise CorpusError("corpus writer is busy") from exc
        self._roots = remaining
        self._root_identities.pop(root_id, None)

    def rebuild(self) -> None:
        if self._staging is None:
            with self.ingest_session(self.settings, rebuild=True):
                self.rebuild()
            return
        self._table = None
        self._fts_ready = False
        self._span_writes = 0
        self._con.execute("DELETE FROM needles")
        self._con.execute("DELETE FROM documents")
        self._con.execute(
            "UPDATE corpus_meta SET stamp = '', embedding_dim = 0, embedding_model = ? WHERE one = 1",
            (self.settings.embedding_model,),
        )
        self._con.execute(
            "UPDATE active_state SET spans_lance_version = 0 WHERE one = 1"
        )
        self._rebuild_rows = []
        self._rebuild_dim = 0
        self._table = None
        self._bump_revision()

    def _optimize_table(self, tbl: lancedb.table.Table | None) -> None:
        """Compact and prune a staged rebuild table, which no reader can see."""
        if tbl is None:
            return
        if not self._rebuild:
            raise CorpusError("immediate pruning is limited to a staged rebuild")
        compact_and_prune(tbl)

    def _validate_rebuild(self, tbl: lancedb.table.Table | None) -> None:
        stored = 0 if tbl is None else int(tbl.count_rows())
        expected = int(
            self._con.execute(
                "SELECT COALESCE(SUM(chunk_count), 0) FROM documents"
            ).fetchone()[0]
        )
        if stored != expected:
            raise CorpusError("rebuild span count does not match documents")
        if stored == 0:
            return
        if tbl is None:
            raise CorpusError("span table is missing")
        sample = tbl.search().select(["id", "vector", "text"]).limit(1).to_list()
        if not sample or not sample[0].get("id"):
            raise CorpusError("rebuild sample query failed")
        vector = sample[0].get("vector")
        if not vector:
            raise CorpusError("rebuild sample query failed")
        hits = lance_vector_rows(
            tbl, list(vector), k=min(8, stored), select=["id"]
        )
        if str(sample[0]["id"]) not in {str(hit.get("id") or "") for hit in hits}:
            raise CorpusError("rebuild sample query failed")

    def finalize_ingest(self) -> None:
        if self._staging is None:
            with self.ingest_session(self.settings, rebuild=False):
                pass
            return
        self._ensure_writable()
        if self._buffering():
            self._flush_rebuild_buffer(force=True)
        self._table = None
        tbl = self._open_table()
        version = 0 if tbl is None else int(tbl.version)
        if self._incremental and version == self._session_version:
            if tbl is None or indexes_healthy(tbl):
                if (
                    self._read_revision() == self._session_revision
                    and self._pending_armed
                ):
                    self._bump_revision()
                return
        self._arm_write()
        try:
            if tbl is not None:
                if tbl.count_rows() > 0:
                    if self._rebuild:
                        self._optimize_table(tbl)
                    elif needs_compaction(tbl):
                        compact_table(tbl)
                    self._table = None
                    tbl = self._open_table()
                build_indexes(tbl)
                self._fts_ready = tbl.count_rows() > 0
                if self._rebuild:
                    self._optimize_table(tbl)
        except Exception as exc:
            if self._rebuild or self._incremental:
                self._disk_full(exc)
            raise
        self._span_writes = 0
        self._table = None
        tbl = self._open_table()
        if tbl is not None:
            version = int(tbl.version)
        if self._rebuild:
            try:
                self._validate_rebuild(tbl)
            except Exception as exc:
                self._disk_full(exc)
                raise
            self._con.execute(
                "UPDATE active_state SET spans_lance_version = ?, spans_gen = ? WHERE one = 1",
                (version, int(self._publish_gen or (self._spans_gen + 1))),
            )
        else:
            try:
                chmod_private_tree(generation_root(self._corpus_root(), self._spans_gen))
                _fsync_lance(generation_root(self._corpus_root(), self._spans_gen))
            except Exception as exc:
                self._disk_full(exc)
                raise
            tbl = self._open_table()
            if tbl is not None:
                version = int(tbl.version)
            self._con.execute(
                "UPDATE active_state SET spans_lance_version = ? WHERE one = 1",
                (version,),
            )
        self._bump_revision()

    def checkout_latest(self) -> None:
        self._revalidate()
        self._table = None
        self._db = None
        self._open_table()

    def vectors_for_texts(self, texts: Sequence[str]) -> dict[str, list[float]]:
        """Return one stored vector per identical embedding input."""
        self._revalidate()
        wanted = {str(text) for text in texts if str(text)}
        found: dict[str, list[float]] = {}
        if not wanted:
            return found
        for row in self._rebuild_rows:
            text = str(row.get("text") or "")
            if text in wanted and text not in found and row.get("vector") is not None:
                found[text] = [float(x) for x in row["vector"]]
        tbl = self._open_table()
        if tbl is None or tbl.count_rows() == 0:
            return found
        remaining = wanted - set(found)
        if not remaining:
            return found
        cols = [c for c in ("id", "text", "vector") if c in set(tbl.schema.names)]
        if "text" not in cols or "vector" not in cols:
            return found
        for batch in tbl.search().select(cols).to_batches():
            for row in batch.to_pylist():
                text = str(row.get("text") or "")
                if text in remaining and row.get("vector") is not None:
                    found[text] = [float(x) for x in row["vector"]]
                    remaining.discard(text)
                    if not remaining:
                        return found
        return found

    def _bump_revision(self) -> None:
        self._write(
            "UPDATE active_state SET revision = revision + 1 WHERE one = 1"
        )
        self._revision = self._read_revision()


def _synchronized(method):
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    wrapped.__name__ = getattr(method, "__name__", "wrapped")
    wrapped.__doc__ = getattr(method, "__doc__", None)
    return wrapped


for _name, _method in list(vars(CorpusStore).items()):
    if _name.startswith("_") or _name in {"iter_spans"} or not callable(_method):
        continue
    setattr(CorpusStore, _name, _synchronized(_method))

