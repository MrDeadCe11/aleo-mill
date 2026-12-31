"""Append-only turn exhaust in `corpora/<id>/audit.db`.

Mill writes Run records. Proof grades them later. No API keys, no full settings.
Older UTC days move to verified `.jsonl.gz` files under `runs/archive/`.
"""

from __future__ import annotations

import errno
import fcntl
import getpass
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
import zipfile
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
    EXPORT_KIND,
    EXPORT_MANIFEST,
    EXPORT_SCHEMA_VERSION,
    RUN_SCHEMA_VERSION,
    RunArchiveError,
    _archive_lines,
    archive_digest,
    archive_path,
    archive_rel_path,
    check_run_version,
    export_member,
    is_export_name,
    iter_stored_runs,
    storage_reason,
    verify_export,
)
from mill.config import CONFIG_SPECS, DEFAULT_RUN_RETENTION_DAYS, ROOT, Settings
from mill.stamp import index_stamp_for, stamp_for

RUNS_DIR = ROOT / "data" / "runs"

__all__ = [
    "RUNS_DIR",
    "ArchiveReport",
    "ClearReport",
    "ExportReport",
    "RunArchiveError",
    "append_run",
    "archive_runs",
    "archived_days",
    "audit_db_path",
    "citations_from_contexts",
    "clear_run_archive",
    "export_runs",
    "index_stamp_for",
    "iter_runs",
    "new_run_id",
    "parse_day",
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
            latest = _latest_closed_day(con)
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
    if con.execute("SELECT 1 FROM run_tombstones WHERE day_utc = ?", (day,)).fetchone():
        raise RunArchiveError(f"runs for {day} were already cleared")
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
        _finish_clears(con, corpus_root)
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


# --- export and clearing ----------------------------------------------------

_INTENT = "[intent] "
_COMPLETED = "[completed] "
_NO_HARDLINKS = {errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EMLINK}


@dataclass
class ClearReport:
    days: list[str] = field(default_factory=list)
    rows: int = 0
    recovered: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)


@dataclass
class ExportReport:
    path: Path
    days: list[str]
    rows: int
    sha256: str
    cleared: ClearReport | None = None


def parse_day(value: str | None) -> str | None:
    """Validate a `YYYY-MM-DD` UTC day."""
    if value is None:
        return None
    try:
        archive_rel_path(value)
    except RunArchiveError as exc:
        raise RunArchiveError(f"expected a UTC date as YYYY-MM-DD, got {value!r}") from exc
    return value


def _exists(db_path: Path) -> bool:
    return db_path.exists() or db_path.is_symlink()


@contextmanager
def _storage_errors(action: str) -> Iterator[None]:
    from grain.store import sqlite as store
    from grain.store.lifecycle import is_disk_full

    try:
        yield
    except store.SchemaError as exc:
        raise RunArchiveError(
            f"cannot open audit database: {storage_reason(store, exc)}"
        ) from exc
    except (OSError, store.sqlite3.Error) as exc:
        full = is_disk_full(exc) or "disk is full" in str(exc)
        raise RunArchiveError(f"{'disk exhausted' if full else 'storage error'} while {action}") from exc


def _latest_closed_day(con) -> str | None:
    """Newest day that is archived or cleared. Appends must come after it."""
    from grain.store.sqlite import latest_archived_day

    cleared = con.execute("SELECT MAX(day_utc) FROM run_tombstones").fetchone()[0]
    days = [day for day in (latest_archived_day(con), cleared) if day is not None]
    return max(days) if days else None


def _operator() -> str:
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001 — no login name available
        return "unknown"


def _tombstone(con, day: str, reason: str, operator: str, export_sha256: str) -> None:
    con.execute(
        "INSERT INTO run_tombstones (day_utc, cleared_utc, operator, reason, export_sha256) "
        "VALUES (?, ?, ?, ?, ?)",
        (day, _stamp(_now()), operator, reason, export_sha256),
    )


def _pending_clears(con) -> list[tuple[str, str, str, str]]:
    rows = con.execute(
        "SELECT day_utc, reason, operator, export_sha256 FROM run_tombstones "
        "WHERE id IN (SELECT MAX(id) FROM run_tombstones GROUP BY day_utc) ORDER BY day_utc"
    ).fetchall()
    return [tuple(row) for row in rows if row[1].startswith(_INTENT)]


def _finish_clears(con, corpus_root: Path) -> list[str]:
    """Remove files for recorded intents, then record completion. Idempotent."""
    from grain.store import sqlite as store

    pending = _pending_clears(con)
    if not pending:
        return []
    archives = store.list_run_archives(con)
    for day, *_ in pending:
        if day in archives:
            raise RunArchiveError(f"runs for {day} are both archived and being cleared")
        target = archive_path(corpus_root, day)
        target.unlink(missing_ok=True)
        _checkpoint("clear-unlinked")
        if target.parent.is_dir():
            _fsync(target.parent)
    with store.audit_transaction(con):
        for day, reason, operator, sha in pending:
            _tombstone(con, day, _COMPLETED + reason[len(_INTENT):], operator, sha)
        _checkpoint("clear-completing")
    return [row[0] for row in pending]


def _recover_clears(con, corpus_root: Path) -> list[str]:
    if not _pending_clears(con):
        return []
    with _archive_lock(corpus_root):
        return _finish_clears(con, corpus_root)


def archived_days(settings: Settings, through: str | None = None) -> dict[str, tuple[int, str]]:
    """Archived days up to and including `through`, as `(row_count, sha256)`."""
    through = parse_day(through)
    db_path = audit_db_path(settings)
    if not _exists(db_path):
        return {}
    from grain.store import sqlite as store

    with _storage_errors("reading run archives"):
        with closing(store.open_audit_db_readonly(db_path)) as con:
            archives = store.list_run_archives(con)
    return {
        day: (count, sha)
        for day, (_rel, count, sha) in archives.items()
        if through is None or day <= through
    }


def _clear(
    con,
    corpus_root: Path,
    *,
    reason: str,
    through: str | None = None,
    expected: dict[str, tuple[int, str]] | None = None,
    export_sha256: str = "",
) -> ClearReport:
    """Clear archived days. With `expected`, only days that still match it."""
    from grain.store import sqlite as store

    report = ClearReport()
    operator = _operator()
    with _archive_lock(corpus_root):
        report.recovered = _finish_clears(con, corpus_root)
        archives = store.list_run_archives(con)
        if expected is None:
            chosen = [day for day in archives if through is None or day <= through]
        else:
            chosen = []
            for day, digest in sorted(expected.items()):
                entry = archives.get(day)
                if entry is not None and entry[1:] == digest and (
                    not export_sha256
                    or archive_digest(archive_path(corpus_root, day, entry[0]), day) == digest
                ):
                    chosen.append(day)
                else:
                    report.kept.append(day)
        for day in chosen:
            archive_path(corpus_root, day, archives[day][0])
        if not chosen:
            return report
        _checkpoint("clear-selected")
        with store.audit_transaction(con):
            for day in chosen:
                _tombstone(con, day, _INTENT + reason, operator, export_sha256)
                con.execute("DELETE FROM run_archives WHERE day_utc = ?", (day,))
            _checkpoint("clear-intending")
        _checkpoint("clear-intended")
        _finish_clears(con, corpus_root)
        _checkpoint("clear-completed")
    report.days = chosen
    report.rows = sum(archives[day][1] for day in chosen)
    return report


def clear_run_archive(
    settings: Settings,
    *,
    through: str | None = None,
    expected: dict[str, tuple[int, str]] | None = None,
    reason: str = "explicit clear",
) -> ClearReport:
    """Delete archived days. Callers confirm with the operator first."""
    through = parse_day(through)
    db_path = audit_db_path(settings)
    if not _exists(db_path):
        return ClearReport()
    with _storage_errors("clearing run archives"), _open(db_path) as con:
        return _clear(con, db_path.parent, reason=reason, through=through, expected=expected)


def _file_sha256(path: Path) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as raw:
        return hashlib.file_digest(raw, "sha256").hexdigest()


def _export_target(settings: Settings, out: Path) -> Path:
    target = Path(out).expanduser().absolute()
    if not is_export_name(target):
        raise RunArchiveError("export path must end in .zip")
    if target.exists() or target.is_symlink():
        raise RunArchiveError("export path already exists")
    if not target.parent.is_dir():
        raise RunArchiveError("export directory does not exist")
    target = target.parent.resolve() / target.name
    if target.is_relative_to(Path(settings.lance_dir).resolve()):
        raise RunArchiveError("export path must be outside LANCE_DIR")
    return target


def _member(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o600 << 16
    return info


def _write_export(con, corpus_root: Path, raw, since: str | None, until: str | None) -> dict:
    from grain.store import sqlite as store

    total = hashlib.sha256()
    entries = []
    with zipfile.ZipFile(raw, "w") as bundle, store.audit_transaction(con, write=False):
        archives = store.list_run_archives(con)
        live = set(store.live_run_days(con))
        for day in sorted(live | set(archives)):
            if (since is not None and day < since) or (until is not None and day > until):
                continue
            member = export_member(day)
            if day in archives:
                rel_path, _count, _sha = archives[day]
                source, lines = "archive", _archive_lines(archive_path(corpus_root, day, rel_path), day)
            else:
                source, lines = "live", _day_lines(con, day)
            digest = hashlib.sha256()
            count = 0
            with bundle.open(_member(member), "w", force_zip64=True) as stream:
                for line in lines:
                    stream.write(line)
                    digest.update(line)
                    total.update(line)
                    count += 1
            sha = digest.hexdigest()
            if source == "archive" and archives[day][1:] != (count, sha):
                raise RunArchiveError(f"run archive for {day} failed verification")
            entries.append(
                {"day": day, "file": member, "source": source, "row_count": count, "sha256": sha}
            )
            _checkpoint("export-day")
        if not entries:
            raise RunArchiveError("no runs in the selected range")
        manifest = {
            "schema_version": EXPORT_SCHEMA_VERSION,
            "kind": EXPORT_KIND,
            "corpus_id": corpus_root.name,
            "created_utc": _stamp(_now()),
            "since": since,
            "until": until,
            "row_count": sum(entry["row_count"] for entry in entries),
            "sha256": total.hexdigest(),
            "days": entries,
        }
        bundle.writestr(_member(EXPORT_MANIFEST), json.dumps(manifest, indent=2) + "\n")
    return manifest


def _publish_export(temp: Path, target: Path) -> None:
    """Move `temp` to `target` without replacing an existing file."""
    try:
        os.link(temp, target)
        return
    except FileExistsError as exc:
        raise RunArchiveError("export path already exists") from exc
    except OSError as exc:
        if exc.errno not in _NO_HARDLINKS:
            raise
    # Removable media may lack hard links.
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError as exc:
        raise RunArchiveError("export path already exists") from exc
    try:
        with os.fdopen(fd, "wb") as dst, temp.open("rb") as src:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
    except Exception:
        target.unlink(missing_ok=True)
        raise


def _check_export(path: Path, manifest: dict) -> None:
    if verify_export(path) != manifest:
        raise RunArchiveError("run export does not match the exported runs")


def export_runs(
    settings: Settings,
    out: Path,
    *,
    since: str | None = None,
    until: str | None = None,
) -> ExportReport:
    """Write and verify a bundle of whole UTC days, both bounds inclusive."""
    since, until = parse_day(since), parse_day(until)
    if since is not None and until is not None and since > until:
        raise RunArchiveError("--until must not be before --since")
    db_path = audit_db_path(settings)
    target = _export_target(settings, out)
    if not _exists(db_path):
        raise RunArchiveError("no runs in the selected range")
    root = db_path.parent
    with _storage_errors("exporting runs"), _open(db_path) as con:
        _recover_clears(con, root)
        fd, name = tempfile.mkstemp(prefix=".runs-export-", suffix=".tmp", dir=target.parent)
        temp = Path(name)
        try:
            with os.fdopen(fd, "w+b") as raw:
                # Holding the archive lock keeps a concurrent clear out.
                with _archive_lock(root):
                    manifest = _write_export(con, root, raw, since, until)
                raw.flush()
                os.fsync(raw.fileno())
            _checkpoint("export-written")
            _check_export(temp, manifest)
            sha = _file_sha256(temp)
            _publish_export(temp, target)
        finally:
            temp.unlink(missing_ok=True)
        try:
            try:
                _fsync(target.parent)
            except OSError as exc:
                if exc.errno not in {errno.EINVAL, errno.ENOTSUP}:
                    raise
            _checkpoint("export-published")
            _check_export(target, manifest)
            if _file_sha256(target) != sha:
                raise RunArchiveError("run export changed after it was written")
        except Exception:
            target.unlink(missing_ok=True)
            raise
    report = ExportReport(
        path=target,
        days=[entry["day"] for entry in manifest["days"]],
        rows=manifest["row_count"],
        sha256=sha,
    )
    if getattr(settings, "run_archive_clear_after_export", False) is True:
        expected = {
            entry["day"]: (entry["row_count"], entry["sha256"])
            for entry in manifest["days"]
            if entry["source"] == "archive"
        }
        try:
            with _storage_errors("clearing run archives"), _open(db_path) as con:
                report.cleared = _clear(
                    con, root, reason="cleared after export", expected=expected, export_sha256=sha
                )
        except RunArchiveError as exc:
            raise RunArchiveError(f"export was written and verified, but clearing failed: {exc}") from exc
    return report
