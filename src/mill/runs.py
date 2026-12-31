"""Append-only turn exhaust in `corpora/<id>/audit.db`.

Mill writes Run records. Proof grades them later. No API keys, no full settings.
Older UTC days move to verified `.jsonl.gz` files under `runs/archive/`.
"""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from mill.audit import (
    AUDIT_DB_NAME,
    RUN_SCHEMA_VERSION,
    RunArchiveError,
    archive_digest,
    archive_path,
    archive_rel_path,
    check_run_version,
    iter_stored_runs,
    storage_reason,
)
from mill.config import CONFIG_SPECS, DEFAULT_RUN_RETENTION_DAYS, ROOT, Settings
from mill.stamp import index_stamp_for, stamp_for

RUNS_DIR = ROOT / "data" / "runs"

__all__ = [
    "RUNS_DIR",
    "ArchiveReport",
    "RunArchiveError",
    "append_run",
    "archive_runs",
    "audit_db_path",
    "citations_from_contexts",
    "index_stamp_for",
    "iter_runs",
    "new_run_id",
    "redact_error",
    "run_logging_enabled",
    "stamp_for",
]


def new_run_id() -> str:
    return str(uuid4())


def citations_from_contexts(contexts: list[dict]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int | None]] = set()
    for hit in contexts:
        meta = hit.get("metadata") or {}
        source = Path(str(meta.get("source") or "?")).name
        page = meta.get("page")
        page_i = int(page) if page is not None else None
        key = (source, page_i)
        if key in seen:
            continue
        seen.add(key)
        cite: dict[str, Any] = {"source": source}
        if page_i is not None:
            cite["page"] = page_i
        out.append(cite)
    return out


def run_logging_enabled(settings: Settings) -> bool:
    return getattr(settings, "run_log", "full") == "full"


def audit_db_path(settings: Settings) -> Path:
    """`audit.db` of the bound corpus. Does not create anything."""
    from grain.store.corpus import corpus_dir, resolve_corpus_id

    return corpus_dir(Path(settings.lance_dir), resolve_corpus_id(settings)) / AUDIT_DB_NAME


def corpus_runs_directory(settings: Settings) -> Path:
    from grain.store.corpus import corpus_runs_dir, ensure_corpus_dir, resolve_corpus_id

    corpus_id = resolve_corpus_id(settings)
    return ensure_corpus_dir(corpus_runs_dir(Path(settings.lance_dir), corpus_id))


# --- redaction --------------------------------------------------------------

REDACTED = "[redacted]"
MAX_ERROR_CHARS = 300
_PLACEHOLDER_SECRETS = frozenset({"", "local"})

_URL_RE = re.compile(r"\b([a-zA-Z][a-zA-Z0-9+.-]*)://[^\s'\"<>]+")
_AUTH_HEADER_RE = re.compile(
    r"(authorization['\"]?\s*[:=]\s*['\"]?)(?:bearer|basic|token|digest|negotiate)\s+"
    r"[^\s,;&}'\"]+",
    re.IGNORECASE,
)
_AUTH_RE = re.compile(r"\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{6,}", re.IGNORECASE)
_PAIR_RE = re.compile(
    r"((?:api[_-]?key|access[_-]?key|secret|token|password|passwd|pwd|authorization|"
    r"credentials?|cookie)[\w-]*['\"]?\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;&}'\"]+)",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(
    r"\b(?:(?:sk|pk|rk|hf|ghp|gho|ghs|xox[abprs])[-_][A-Za-z0-9_-]{8,}"
    r"|AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_.-]+"
    r"|[A-Za-z0-9_+-]{40,}=*)"
)
_QUOTED_PATH_RE = re.compile(r"(['\"])(?:~|\.{1,2})?(?:/|[A-Za-z]:\\)[^'\"\n]*\1")
_PATH_RE = re.compile(
    r"(?<![\w/.\]-])(?:~|\.{1,2})?/(?!/)[^\s'\"<>|,;)\]]+|(?<!\w)[A-Za-z]:\\[^\s'\"<>|,;)\]]+"
)


def _secrets(settings: Settings | None) -> list[str]:
    found: set[str] = set()
    for spec in CONFIG_SPECS:
        if spec.secret:
            value = str(getattr(settings, spec.attr, "") or "").strip()
            if value not in _PLACEHOLDER_SECRETS:
                found.add(value)
    try:
        password = urlsplit(str(getattr(settings, "openai_base_url", "") or "")).password
    except ValueError:
        password = None
    if password:
        found.add(password)
    return sorted(found, key=len, reverse=True)


def _scrub(value: Any, secrets: list[str]) -> Any:
    if not secrets:
        return value
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, REDACTED)
        return value
    if isinstance(value, dict):
        return {_scrub(k, secrets): _scrub(v, secrets) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub(item, secrets) for item in value]
    return value


def _url_origin(match: re.Match) -> str:
    try:
        parts = urlsplit(match.group(0))
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return "[url]"
    if not host:
        return "[url]"
    if ":" in host:
        host = f"[{host}]"
    return f"{parts.scheme}://{host}{port}"


def redact_error(error: object, settings: Settings | None = None) -> str:
    """Bound exception text and mask credentials and host paths."""
    text = _scrub(str(error), _secrets(settings))
    # Cap the input before regex work; the output is shorter still.
    text = " ".join(text[: MAX_ERROR_CHARS * 10].split())
    text = _URL_RE.sub(_url_origin, text)
    text = _AUTH_HEADER_RE.sub(lambda m: f"{m.group(1)}{REDACTED}", text)
    text = _AUTH_RE.sub(lambda m: f"{m.group(1)} {REDACTED}", text)
    text = _PAIR_RE.sub(lambda m: f"{m.group(1)}{REDACTED}", text)
    text = _QUOTED_PATH_RE.sub("[path]", text)
    text = _PATH_RE.sub("[path]", text)
    text = _TOKEN_RE.sub(REDACTED, text)
    if len(text) > MAX_ERROR_CHARS:
        text = text[: MAX_ERROR_CHARS - 1].rstrip() + "…"
    return text


# --- live store -------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _stamp(moment: datetime) -> str:
    # Fixed width keeps lexical order chronological.
    return moment.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _open(db_path: Path):
    from grain.store.sqlite import open_audit_db

    if db_path.parent.is_symlink():
        raise RunArchiveError("corpus directory is a symlink")
    return closing(open_audit_db(db_path))


def append_run(record: dict[str, Any], *, settings: Settings) -> Path | None:
    """Insert one run into the corpus `audit.db`. Returns its path, or None when off."""
    if not run_logging_enabled(settings):
        return None
    from grain.store import sqlite as store

    db_path = audit_db_path(settings)
    run_id = record.get("id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run record requires an id")
    body = {"schema_version": RUN_SCHEMA_VERSION, **record}
    body["schema_version"] = RUN_SCHEMA_VERSION
    if body.get("error") is not None:
        body["error"] = redact_error(body["error"], settings)
    # Very short values would mangle ordinary text outside error messages.
    secrets = [s for s in _secrets(settings) if len(s) >= 8]
    if secrets:
        body = _scrub(json.loads(json.dumps(body, default=str)), secrets)
        body["id"] = run_id
    payload = json.dumps(body, ensure_ascii=False, default=str, separators=(",", ":"))
    try:
        payload.encode("utf-8")
    except UnicodeEncodeError:
        payload = json.dumps(body, default=str, separators=(",", ":"))

    retention = int(getattr(settings, "run_retention_days", DEFAULT_RUN_RETENTION_DAYS))
    with _open(db_path) as con:
        with store.audit_transaction(con):
            # Read the clock under the write lock so a row cannot land in a
            # day that was archived while this append waited.
            now = _now()
            day = now.date().isoformat()
            latest = store.latest_archived_day(con)
            if latest is not None and day <= latest:
                raise RunArchiveError("system clock is behind the latest run archive")
            store.insert_run(
                con,
                run_id=run_id,
                schema_version=RUN_SCHEMA_VERSION,
                day_utc=day,
                created_utc=_stamp(now),
                payload_json=payload,
            )
        _auto_archive(con, db_path, retention, now.date())
    return db_path


def iter_runs(settings: Settings) -> Iterator[dict]:
    """Live and archived runs of the bound corpus, oldest first."""
    db_path = audit_db_path(settings)
    if not db_path.exists() and not db_path.is_symlink():
        return iter(())
    return iter_stored_runs(db_path)


# --- rolling archive --------------------------------------------------------

_TEMP_PREFIX = ".archive-"
_TEMP_SUFFIX = ".tmp"
_RETRY_AFTER_S = 3600.0
_retry_at: dict[str, float] = {}
_retry_guard = threading.Lock()


class ArchiveBusyError(RunArchiveError):
    """Another process is archiving this corpus."""


@dataclass
class ArchiveReport:
    days: list[str] = field(default_factory=list)
    rows: int = 0
    disabled: bool = False


def _checkpoint(step: str) -> None:
    """Named crash points for tests."""


def _cutoff(today: date, retention_days: int) -> str:
    """Days strictly before this one are eligible."""
    if retention_days > (today - date.min).days:
        return date.min.isoformat()
    return (today - timedelta(days=retention_days)).isoformat()


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _private_dir(path: Path) -> Path:
    if path.is_symlink():
        raise RunArchiveError("run archive directory is a symlink")
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    else:
        _fsync(path.parent)
    os.chmod(path, 0o700)
    return path


@contextmanager
def _archive_lock(corpus_root: Path) -> Iterator[Path]:
    """Serialize archivers on the archive directory. Appends never wait on it."""
    root = _private_dir(_private_dir(corpus_root / "runs") / "archive")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ArchiveBusyError("run archival is already running") from exc
        yield root
    finally:
        os.close(fd)


def _sweep_temps(root: Path) -> None:
    for month in root.iterdir():
        if month.is_symlink() or not month.is_dir():
            continue
        for temp in month.glob(f"{_TEMP_PREFIX}*{_TEMP_SUFFIX}"):
            temp.unlink(missing_ok=True)


def _day_lines(con, day: str) -> Iterator[bytes]:
    from grain.store.sqlite import iter_run_rows

    for version, payload in iter_run_rows(con, day):
        check_run_version(version)
        yield payload.encode("utf-8") + b"\n"


def _live_digest(con, day: str) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    for line in _day_lines(con, day):
        digest.update(line)
        count += 1
    return count, digest.hexdigest()


def _preflight(con, day: str, directory: Path) -> None:
    from grain.store.sqlite import run_day_bytes

    needed = -(-run_day_bytes(con, day) * 11 // 10)
    if shutil.disk_usage(directory).free < needed:
        raise RunArchiveError(f"insufficient disk space to archive runs for {day}")


def _write_archive(con, day: str, target: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    fd, name = tempfile.mkstemp(prefix=_TEMP_PREFIX, suffix=_TEMP_SUFFIX, dir=target.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as raw:
            os.fchmod(raw.fileno(), 0o600)
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
                for line in _day_lines(con, day):
                    stream.write(line)
                    digest.update(line)
                    count += 1
            _checkpoint("written")
            raw.flush()
            os.fsync(raw.fileno())
        _checkpoint("synced")
        os.replace(temp, target)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    _checkpoint("renamed")
    _fsync(target.parent)
    return count, digest.hexdigest()


def _archive_day(con, corpus_root: Path, day: str) -> int:
    from grain.store import sqlite as store

    target = archive_path(corpus_root, day)
    if day in store.list_run_archives(con):
        raise RunArchiveError(f"runs for {day} exist both live and archived")
    if target.exists():
        # Left by a crash before commit. Keep both copies unless they match.
        expected = _live_digest(con, day)
        if archive_digest(target, day) != expected:
            raise RunArchiveError(f"existing run archive for {day} does not match live runs")
        os.chmod(target, 0o600)
        _fsync(target)
        _fsync(target.parent)
    else:
        _preflight(con, day, corpus_root)
        _private_dir(target.parent)
        expected = _write_archive(con, day, target)
        if archive_digest(target, day) != expected:
            raise RunArchiveError(f"run archive for {day} failed verification")
    _checkpoint("verified")
    count, sha = expected
    with store.audit_transaction(con):
        if _live_digest(con, day) != expected:
            raise RunArchiveError(f"runs for {day} changed during archival")
        dropped = store.commit_run_archive(
            con,
            day_utc=day,
            rel_path=archive_rel_path(day),
            row_count=count,
            sha256=sha,
            archived_utc=_stamp(_now()),
        )
        if dropped != count:
            raise RunArchiveError(f"runs for {day} changed during archival")
        _checkpoint("committing")
    _checkpoint("committed")
    return count


def _archive(con, corpus_root: Path, cutoff: str, limit: int | None = None) -> ArchiveReport:
    from grain.store import sqlite as store
    from grain.store.lifecycle import is_disk_full

    report = ArchiveReport()
    with _archive_lock(corpus_root) as root:
        _sweep_temps(root)
        for day in store.run_days_before(con, cutoff)[:limit]:
            try:
                report.rows += _archive_day(con, corpus_root, day)
            except (OSError, store.sqlite3.Error) as exc:
                full = is_disk_full(exc) or "disk is full" in str(exc)
                reason = "disk exhausted" if full else "storage error"
                raise RunArchiveError(f"{reason} while archiving runs for {day}") from exc
            report.days.append(day)
    return report


def _auto_archive(con, db_path: Path, retention_days: int, today: date) -> None:
    """Archive one eligible day after an append. Failure never fails the append."""
    if retention_days <= 0:
        return
    from grain.store.sqlite import run_days_before

    key = str(db_path)
    with _retry_guard:
        if time.monotonic() < _retry_at.get(key, 0.0):
            return
    try:
        cutoff = _cutoff(today, retention_days)
        if run_days_before(con, cutoff):
            _archive(con, db_path.parent, cutoff, limit=1)
    except ArchiveBusyError:
        return
    except Exception as exc:  # noqa: BLE001 — the run itself is committed
        with _retry_guard:
            _retry_at[key] = time.monotonic() + _RETRY_AFTER_S
        reason = str(exc) if isinstance(exc, RunArchiveError) else type(exc).__name__
        print(f"warning: run archival skipped: {reason}", file=sys.stderr)


def archive_runs(settings: Settings) -> ArchiveReport:
    """Archive every completed UTC day older than `RUN_RETENTION_DAYS`."""
    retention = int(settings.run_retention_days)
    db_path = audit_db_path(settings)
    if retention <= 0:
        return ArchiveReport(disabled=True)
    if not db_path.exists() and not db_path.is_symlink():
        return ArchiveReport()
    from grain.store import sqlite as store

    try:
        with _open(db_path) as con:
            return _archive(con, db_path.parent, _cutoff(_now().date(), retention))
    except store.SchemaError as exc:
        raise RunArchiveError(
            f"cannot open audit database: {storage_reason(store, exc)}"
        ) from exc
    except (OSError, store.sqlite3.Error) as exc:
        raise RunArchiveError("storage error while archiving runs") from exc
