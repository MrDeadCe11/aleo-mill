"""SQLite WAL helpers and versioned schemas for `state.db` and `audit.db`.

New corpora open `state.db` through `grain.store.corpus`. Unknown future
`user_version` values fail closed so an older binary cannot write a newer
database.
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

BUSY_TIMEOUT_MS = 5000
STATE_USER_VERSION = 2
AUDIT_USER_VERSION = 1

_STATE_V1: tuple[str, ...] = (
    """
    CREATE TABLE corpus_meta (
        one INTEGER PRIMARY KEY CHECK (one = 1),
        corpus_id TEXT NOT NULL,
        collection TEXT NOT NULL,
        embedding_model TEXT NOT NULL,
        embedding_dim INTEGER NOT NULL,
        index_version TEXT NOT NULL,
        stamp TEXT NOT NULL DEFAULT ''
    ) STRICT
    """,
    """
    CREATE TABLE corpus_roots (
        root_id TEXT PRIMARY KEY,
        path TEXT NOT NULL
    ) STRICT
    """,
    """
    CREATE TABLE active_state (
        one INTEGER PRIMARY KEY CHECK (one = 1),
        revision INTEGER NOT NULL,
        spans_gen INTEGER NOT NULL,
        spans_lance_version INTEGER NOT NULL
    ) STRICT
    """,
    """
    CREATE TABLE documents (
        source_key TEXT PRIMARY KEY,
        sha256 TEXT NOT NULL,
        mtime REAL NOT NULL,
        size INTEGER NOT NULL,
        chunk_count INTEGER NOT NULL DEFAULT 0,
        doc_date TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL,
        duplicate_of TEXT NOT NULL DEFAULT '',
        stamp TEXT NOT NULL DEFAULT '',
        error TEXT NOT NULL DEFAULT '',
        reader TEXT NOT NULL DEFAULT '',
        fallback_from TEXT NOT NULL DEFAULT '',
        parse_cache_key TEXT NOT NULL DEFAULT '',
        review_tags TEXT NOT NULL DEFAULT ''
    ) STRICT
    """,
    "CREATE INDEX documents_sha256 ON documents (sha256)",
    """
    CREATE TABLE needles (
        id TEXT PRIMARY KEY,
        key TEXT NOT NULL,
        raw TEXT NOT NULL,
        kind TEXT NOT NULL,
        span_id TEXT NOT NULL,
        source_key TEXT NOT NULL REFERENCES documents(source_key) ON DELETE CASCADE,
        is_alt INTEGER NOT NULL CHECK (is_alt IN (0, 1)),
        confidence REAL NOT NULL
    ) STRICT
    """,
    "CREATE INDEX needles_key ON needles (key)",
    "CREATE INDEX needles_span_id ON needles (span_id)",
    "CREATE INDEX needles_source_key ON needles (source_key)",
    """
    CREATE TABLE needle_phrases (
        key TEXT PRIMARY KEY
    ) STRICT
    """,
    """
    CREATE TABLE needle_discovered (
        key TEXT NOT NULL,
        kind TEXT NOT NULL,
        layer INTEGER NOT NULL,
        df INTEGER NOT NULL,
        count INTEGER NOT NULL,
        samples TEXT NOT NULL DEFAULT '[]',
        PRIMARY KEY (key, kind, layer)
    ) STRICT
    """,
    """
    CREATE TABLE needle_overrides (
        kind TEXT NOT NULL CHECK (kind IN ('include', 'exclude', 'alias')),
        key TEXT NOT NULL,
        raw TEXT NOT NULL DEFAULT '',
        alias_of TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (kind, key, raw)
    ) STRICT
    """,
    """
    CREATE TABLE reader_reviews (
        source_key TEXT NOT NULL,
        page INTEGER NOT NULL DEFAULT 0,
        prefer TEXT NOT NULL DEFAULT '',
        notes TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (source_key, page)
    ) STRICT
    """,
    """
    CREATE TABLE reader_review_tags (
        source_key TEXT NOT NULL,
        page INTEGER NOT NULL DEFAULT 0,
        tag TEXT NOT NULL,
        PRIMARY KEY (source_key, page, tag),
        FOREIGN KEY (source_key, page) REFERENCES reader_reviews(source_key, page)
            ON DELETE CASCADE
    ) STRICT
    """,
    """
    CREATE TABLE reader_suggestions (
        source_key TEXT PRIMARY KEY,
        prefer TEXT NOT NULL DEFAULT '',
        notes TEXT NOT NULL DEFAULT '',
        payload TEXT NOT NULL DEFAULT ''
    ) STRICT
    """,
    """
    CREATE TABLE pending_ops (
        one INTEGER PRIMARY KEY CHECK (one = 1),
        spans_gen INTEGER NOT NULL,
        committed_lance_version INTEGER NOT NULL
    ) STRICT
    """,
)

_AUDIT_V1: tuple[str, ...] = (
    """
    CREATE TABLE runs (
        run_id TEXT PRIMARY KEY,
        schema_version INTEGER NOT NULL,
        day_utc TEXT NOT NULL,
        created_utc TEXT NOT NULL,
        payload_json TEXT NOT NULL
    ) STRICT
    """,
    "CREATE INDEX runs_day_created ON runs (day_utc, created_utc)",
    """
    CREATE TABLE run_archives (
        day_utc TEXT PRIMARY KEY,
        rel_path TEXT NOT NULL,
        row_count INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        archived_utc TEXT NOT NULL
    ) STRICT
    """,
    """
    CREATE TABLE run_tombstones (
        id INTEGER PRIMARY KEY,
        day_utc TEXT NOT NULL,
        cleared_utc TEXT NOT NULL,
        operator TEXT NOT NULL DEFAULT '',
        reason TEXT NOT NULL DEFAULT '',
        export_sha256 TEXT NOT NULL DEFAULT ''
    ) STRICT
    """,
)

_STATE_V2: tuple[str, ...] = (
    """
    CREATE TABLE reader_suggestions_v2 (
        source_key TEXT NOT NULL,
        page INTEGER NOT NULL DEFAULT 0,
        prefer TEXT NOT NULL DEFAULT '',
        notes TEXT NOT NULL DEFAULT '',
        confidence REAL,
        reason_codes TEXT NOT NULL DEFAULT '[]',
        state TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (source_key, page)
    ) STRICT
    """,
    """
    INSERT INTO reader_suggestions_v2 (source_key, page, prefer, notes, reason_codes, state)
    SELECT source_key, 0, prefer, notes, '[]', ''
    FROM reader_suggestions
    """,
    "DROP TABLE reader_suggestions",
    "ALTER TABLE reader_suggestions_v2 RENAME TO reader_suggestions",
    """
    CREATE TABLE reader_suggestion_meta (
        one INTEGER PRIMARY KEY CHECK (one = 1),
        llm_model TEXT NOT NULL DEFAULT '',
        report TEXT NOT NULL DEFAULT '',
        error TEXT NOT NULL DEFAULT ''
    ) STRICT
    """,
)

STATE_MIGRATIONS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (1, _STATE_V1),
    (2, _STATE_V2),
)
AUDIT_MIGRATIONS: tuple[tuple[int, tuple[str, ...]], ...] = ((1, _AUDIT_V1),)


class SchemaError(RuntimeError):
    """Raised when a database cannot be opened at a known schema version."""


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise SchemaError(f"database path is a symlink: {path}")


def _prepare_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Closing a non-SQLite fd for an existing database can release another
    # connection's POSIX locks in this process. Only open a file we create.
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        _reject_symlink(path)
    else:
        os.close(fd)


def _chmod_sidecars(path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{path}{suffix}")
        _reject_symlink(sidecar)
        try:
            os.chmod(sidecar, 0o600)
        except FileNotFoundError:
            # The last WAL connection may have closed during setup.
            pass


def _connect(path: Path, *, check_same_thread: bool = True) -> sqlite3.Connection:
    con = sqlite3.connect(
        path,
        isolation_level=None,
        timeout=BUSY_TIMEOUT_MS / 1000,
        check_same_thread=check_same_thread,
    )
    con.execute(f"PRAGMA busy_timeout={int(BUSY_TIMEOUT_MS)}")
    return con


def user_version(con: sqlite3.Connection) -> int:
    row = con.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row is not None else 0


def read_active_state(con: sqlite3.Connection) -> tuple[int, int, int]:
    """Return `(revision, spans_gen, spans_lance_version)` from `active_state`."""
    row = con.execute(
        "SELECT revision, spans_gen, spans_lance_version FROM active_state WHERE one = 1"
    ).fetchone()
    if row is None:
        raise SchemaError("corpus state is missing")
    return int(row[0]), int(row[1]), int(row[2])


def read_pending_ops(con: sqlite3.Connection) -> tuple[int, int] | None:
    """Return `(spans_gen, committed_lance_version)` when a write is unpublished."""
    row = con.execute(
        "SELECT spans_gen, committed_lance_version FROM pending_ops WHERE one = 1"
    ).fetchone()
    if row is None:
        return None
    return int(row[0]), int(row[1])


def _checked_version(con: sqlite3.Connection, latest: int) -> int:
    """Read both parts of the schema check in the caller's transaction."""
    current = user_version(con)
    if not 0 <= current <= latest:
        raise SchemaError(
            f"unsupported schema version {current}; this build supports {latest}"
        )
    if current == 0 and con.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name NOT GLOB 'sqlite_*' LIMIT 1"
    ).fetchone():
        raise SchemaError("unversioned database already has tables")
    return current


def _enable_wal(con: sqlite3.Connection) -> None:
    # Competing journal-mode upgrades can return SQLITE_BUSY immediately,
    # bypassing SQLite's busy handler. Retry only this transition.
    deadline = time.monotonic() + BUSY_TIMEOUT_MS / 1000
    delay = 0.001
    while True:
        try:
            row = con.execute("PRAGMA journal_mode=WAL").fetchone()
            break
        except sqlite3.OperationalError as exc:
            remaining = deadline - time.monotonic()
            code = getattr(exc, "sqlite_errorcode", 0)
            if (code & 0xff) != sqlite3.SQLITE_BUSY or remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.05)
    mode = str(row[0]).lower() if row is not None else ""
    if mode != "wal":
        raise SchemaError(f"journal_mode is {mode!r}, expected 'wal'")
    con.execute("PRAGMA synchronous=FULL")
    con.execute("PRAGMA foreign_keys=ON")


def connect_sqlite(
    path: Path,
    *,
    latest: int | None = None,
    check_same_thread: bool = True,
) -> sqlite3.Connection:
    """Open `path` with WAL, FULL sync, foreign keys, busy timeout, and 0600."""
    target = Path(path)
    _prepare_file(target)
    con = _connect(target, check_same_thread=check_same_thread)
    try:
        if latest is not None:
            # Reject incompatible files before changing journal mode. Release
            # the read snapshot before WAL setup; migrate rechecks under lock.
            con.execute("BEGIN")
            try:
                _checked_version(con, latest)
            finally:
                _rollback(con)
        # SQLite inherits the database mode when creating new sidecars.
        os.chmod(target, 0o600)
        _chmod_sidecars(target)
        _enable_wal(con)
        _chmod_sidecars(target)
    except Exception:
        con.close()
        raise
    return con


def _rollback(con: sqlite3.Connection) -> None:
    if con.in_transaction:
        con.execute("ROLLBACK")


def migrate(
    con: sqlite3.Connection,
    migrations: tuple[tuple[int, tuple[str, ...]], ...],
    *,
    latest: int,
) -> int:
    """Apply ordered forward migrations. Fail closed on an unknown future version."""
    expected = 0
    for version, _statements in migrations:
        if version != expected + 1:
            raise SchemaError(f"migration list is not sequential at {version}")
        expected = version
    if expected != latest:
        raise SchemaError(f"migration list ends at {expected}, expected {latest}")

    while True:
        con.execute("BEGIN IMMEDIATE")
        try:
            current = _checked_version(con, latest)
            if current == latest:
                con.execute("COMMIT")
                return current
            version, statements = migrations[current]
            for statement in statements:
                con.execute(statement)
            con.execute(f"PRAGMA user_version = {int(version)}")
            con.execute("COMMIT")
            if version == latest:
                return version
        except Exception:
            _rollback(con)
            raise


def _open_versioned(
    path: Path,
    migrations: tuple[tuple[int, tuple[str, ...]], ...],
    *,
    latest: int,
    check_same_thread: bool = True,
) -> sqlite3.Connection:
    con = connect_sqlite(path, latest=latest, check_same_thread=check_same_thread)
    try:
        migrate(con, migrations, latest=latest)
    except Exception:
        con.close()
        raise
    return con


def open_state_db(
    path: Path, *, check_same_thread: bool = True
) -> sqlite3.Connection:
    return _open_versioned(
        path,
        STATE_MIGRATIONS,
        latest=STATE_USER_VERSION,
        check_same_thread=check_same_thread,
    )


class OutdatedSchemaError(SchemaError):
    """An existing database has an older schema that a writer can migrate."""


def open_state_db_existing(
    path: Path,
    *,
    check_same_thread: bool = True,
    allow_migrate: bool = False,
    before_migrate: Callable[[sqlite3.Connection], None] | None = None,
) -> sqlite3.Connection:
    """Open an existing database without creating it.

    Older schemas raise `OutdatedSchemaError` unless `allow_migrate` is set,
    in which case they are migrated forward. Callers hold the writer lock
    when migrating. `before_migrate` may veto the migration by raising.
    """
    target = Path(path)
    if not target.is_file():
        raise SchemaError("database is missing")
    _reject_symlink(target)
    # mode=rw is enforced at open, even if the file disappears after stat.
    try:
        con = sqlite3.connect(
            f"{target.absolute().as_uri()}?mode=rw",
            uri=True,
            isolation_level=None,
            timeout=BUSY_TIMEOUT_MS / 1000,
            check_same_thread=check_same_thread,
        )
    except sqlite3.OperationalError as exc:
        raise SchemaError("database is unavailable") from exc
    try:
        con.execute("BEGIN")
        try:
            current = _checked_version(con, STATE_USER_VERSION)
            if current != STATE_USER_VERSION and not (allow_migrate and current > 0):
                message = (
                    f"unsupported schema version {current}; this build supports "
                    f"{STATE_USER_VERSION}"
                )
                if current > 0:
                    raise OutdatedSchemaError(
                        f"{message}; run `aleo-mill ingest` to upgrade it"
                    )
                raise SchemaError(message)
        finally:
            _rollback(con)
        row = con.execute("PRAGMA journal_mode").fetchone()
        mode = str(row[0]).lower() if row is not None else ""
        if mode != "wal":
            raise SchemaError(f"journal_mode is {mode!r}, expected 'wal'")
        con.execute("PRAGMA synchronous=FULL")
        con.execute("PRAGMA foreign_keys=ON")
        os.chmod(target, 0o600)
        _chmod_sidecars(target)
        if current < STATE_USER_VERSION:
            if before_migrate is not None:
                before_migrate(con)
            migrate(con, STATE_MIGRATIONS, latest=STATE_USER_VERSION)
            _chmod_sidecars(target)
    except Exception:
        con.close()
        raise
    return con


def open_audit_db(path: Path) -> sqlite3.Connection:
    return _open_versioned(path, AUDIT_MIGRATIONS, latest=AUDIT_USER_VERSION)


class CheckpointBusyError(RuntimeError):
    """A reader or writer kept SQLite from truncating the WAL."""


def wal_state(path: Path) -> tuple[int, float]:
    """Return `(bytes, mtime)` of the WAL beside `path`, or zeros when absent."""
    try:
        stat = os.lstat(f"{path}-wal")
    except FileNotFoundError:
        return 0, 0.0
    return int(stat.st_size), float(stat.st_mtime)


def checkpoint_truncate(con: sqlite3.Connection) -> None:
    row = con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if row is not None and int(row[0]) != 0:
        raise CheckpointBusyError("state database checkpoint is blocked by a reader")


def vacuum_state(con: sqlite3.Connection, path: Path) -> None:
    """Rewrite the database without freed pages and empty the WAL."""
    checkpoint_truncate(con)
    con.execute("VACUUM")
    # In WAL mode VACUUM writes its result to the WAL; fold it back in.
    checkpoint_truncate(con)
    os.chmod(path, 0o600)
    _chmod_sidecars(Path(path))
