"""Checkpoint 2C: SQLite WAL schema, migrations, and owner-only creation."""

from __future__ import annotations

import os
import sqlite3
import stat
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from grain.store.sqlite import (
    AUDIT_USER_VERSION,
    BUSY_TIMEOUT_MS,
    STATE_MIGRATIONS,
    STATE_USER_VERSION,
    SchemaError,
    _enable_wal,
    connect_sqlite,
    migrate,
    open_audit_db,
    open_state_db,
    open_state_db_existing,
    user_version,
)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


class SqliteSchemaTests(unittest.TestCase):
    def test_state_db_pragmas_schema_and_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            previous = os.umask(0o022)
            try:
                path = Path(tmp) / "state.db"
                con = open_state_db(path)
            finally:
                os.umask(previous)
            try:
                self.assertEqual(con.execute("PRAGMA journal_mode").fetchone()[0], "wal")
                self.assertEqual(con.execute("PRAGMA synchronous").fetchone()[0], 2)
                self.assertEqual(con.execute("PRAGMA foreign_keys").fetchone()[0], 1)
                self.assertEqual(
                    con.execute("PRAGMA busy_timeout").fetchone()[0], BUSY_TIMEOUT_MS
                )
                self.assertEqual(user_version(con), STATE_USER_VERSION)
                names = {
                    row[0]
                    for row in con.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                for table in (
                    "corpus_meta",
                    "corpus_roots",
                    "active_state",
                    "documents",
                    "needles",
                    "needle_phrases",
                    "needle_discovered",
                    "needle_overrides",
                    "reader_reviews",
                    "reader_review_tags",
                    "reader_suggestions",
                    "reader_suggestion_meta",
                    "pending_ops",
                ):
                    self.assertIn(table, names)
                    sql = con.execute(
                        "SELECT sql FROM sqlite_master WHERE name = ?", (table,)
                    ).fetchone()[0]
                    self.assertIn("STRICT", sql)
                discovered_cols = {
                    row[1]
                    for row in con.execute("PRAGMA table_info(needle_discovered)")
                }
                self.assertEqual(
                    discovered_cols,
                    {"key", "kind", "layer", "df", "count", "samples"},
                )
                con.execute(
                    "INSERT INTO documents (source_key, sha256, mtime, size, status) "
                    "VALUES ('default:a.txt', 'abc', 1.0, 4, 'ok')"
                )
                con.execute(
                    "INSERT INTO needles "
                    "(id, key, raw, kind, span_id, source_key, is_alt, confidence) "
                    "VALUES ('n1', 'mx-1', 'MX-1', 'custom', 's1', 'default:a.txt', 0, 1.0)"
                )
                wal = Path(str(path) + "-wal")
                shm = Path(str(path) + "-shm")
                self.assertTrue(wal.exists())
                self.assertTrue(shm.exists())
                self.assertEqual(_mode(path), 0o600)
                self.assertEqual(_mode(wal), 0o600)
                self.assertEqual(_mode(shm), 0o600)
            finally:
                con.close()

    def test_strict_and_foreign_keys_reject_bad_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            con = open_state_db(Path(tmp) / "state.db")
            try:
                with self.assertRaises(sqlite3.IntegrityError):
                    con.execute(
                        "INSERT INTO documents (source_key, sha256, mtime, size, status) "
                        "VALUES ('default:a.txt', 'abc', 'nope', 4, 'ok')"
                    )
                with self.assertRaises(sqlite3.IntegrityError):
                    con.execute(
                        "INSERT INTO needles "
                        "(id, key, raw, kind, span_id, source_key, is_alt, confidence) "
                        "VALUES ('n1', 'mx-1', 'MX-1', 'custom', 's1', 'missing', 0, 1.0)"
                    )
            finally:
                con.close()

    def test_reopen_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.db"
            first = open_state_db(path)
            first.execute(
                "INSERT INTO corpus_roots (root_id, path) VALUES ('default', '/tmp/raw')"
            )
            first.close()
            second = open_state_db(path)
            try:
                self.assertEqual(user_version(second), STATE_USER_VERSION)
                row = second.execute(
                    "SELECT path FROM corpus_roots WHERE root_id = 'default'"
                ).fetchone()
                self.assertEqual(row[0], "/tmp/raw")
            finally:
                second.close()

    def test_existing_opener_does_not_create_or_migrate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.db"
            with self.assertRaises(SchemaError):
                open_state_db_existing(missing)
            self.assertFalse(missing.exists())
            path = Path(tmp) / "state.db"
            seed = sqlite3.connect(path)
            seed.execute("PRAGMA user_version = 0")
            seed.close()
            with self.assertRaises(SchemaError):
                open_state_db_existing(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(check.execute("PRAGMA user_version").fetchone()[0], 0)
                names = {
                    row[0]
                    for row in check.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                self.assertEqual(names, set())
            finally:
                check.close()

    def test_existing_opener_migrates_only_when_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.db"
            with closing(connect_sqlite(path)) as con:
                migrate(con, STATE_MIGRATIONS[:1], latest=1)
                con.execute(
                    "INSERT INTO corpus_roots (root_id, path) VALUES ('default', '/raw')"
                )
            with self.assertRaises(SchemaError):
                open_state_db_existing(path)
            with closing(open_state_db_existing(path, allow_migrate=True)) as con:
                self.assertEqual(user_version(con), STATE_USER_VERSION)
                self.assertEqual(con.execute("PRAGMA journal_mode").fetchone()[0], "wal")
                self.assertEqual(con.execute("PRAGMA synchronous").fetchone()[0], 2)
                self.assertEqual(con.execute("PRAGMA foreign_keys").fetchone()[0], 1)
                self.assertEqual(
                    con.execute("SELECT path FROM corpus_roots").fetchall(), [("/raw",)]
                )
                self.assertEqual(_mode(path), 0o600)
                self.assertEqual(_mode(Path(str(path) + "-wal")), 0o600)
                con.execute(f"PRAGMA user_version = {STATE_USER_VERSION + 1}")
            with self.assertRaises(SchemaError):
                open_state_db_existing(path, allow_migrate=True)

            missing = Path(tmp) / "missing.db"
            with self.assertRaises(SchemaError):
                open_state_db_existing(missing, allow_migrate=True)
            self.assertFalse(missing.exists())
            empty = Path(tmp) / "empty.db"
            connect_sqlite(empty).close()
            with self.assertRaises(SchemaError):
                open_state_db_existing(empty, allow_migrate=True)
            with closing(sqlite3.connect(empty)) as con:
                self.assertEqual(user_version(con), 0)
            link = Path(tmp) / "link.db"
            link.symlink_to(path)
            with self.assertRaises(SchemaError):
                open_state_db_existing(link, allow_migrate=True)

    def test_existing_opener_does_not_recreate_raced_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.db"
            open_state_db(path).close()
            original = Path.is_file

            def vanish(this: Path) -> bool:
                if this == path:
                    path.unlink(missing_ok=True)
                    for suffix in ("-wal", "-shm"):
                        sidecar = Path(str(path) + suffix)
                        sidecar.unlink(missing_ok=True)
                    return True
                return original(this)

            with patch.object(Path, "is_file", vanish):
                with self.assertRaises(SchemaError):
                    open_state_db_existing(path)
            self.assertFalse(path.exists())

    def test_future_user_version_fails_closed_without_wal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.db"
            seed = sqlite3.connect(path)
            seed.execute("PRAGMA user_version = 99")
            mode = seed.execute("PRAGMA journal_mode").fetchone()[0]
            seed.close()
            self.assertEqual(mode, "delete")
            with self.assertRaises(SchemaError):
                open_state_db(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(check.execute("PRAGMA user_version").fetchone()[0], 99)
                self.assertEqual(
                    check.execute("PRAGMA journal_mode").fetchone()[0], "delete"
                )
            finally:
                check.close()
            self.assertFalse(Path(str(path) + "-wal").exists())
            self.assertFalse(Path(str(path) + "-shm").exists())

    def test_unversioned_database_with_tables_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.db"
            seed = sqlite3.connect(path)
            seed.execute("CREATE TABLE leftover (id INTEGER PRIMARY KEY)")
            seed.close()
            with self.assertRaises(SchemaError):
                open_state_db(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(check.execute("PRAGMA user_version").fetchone()[0], 0)
                names = {
                    row[0]
                    for row in check.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                self.assertEqual(names, {"leftover"})
            finally:
                check.close()

    def test_ordered_forward_migration_preserves_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.db"
            con = connect_sqlite(path)
            try:
                migrate(
                    con,
                    (
                        (
                            1,
                            (
                                "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT NOT NULL) STRICT",
                            ),
                        ),
                    ),
                    latest=1,
                )
                con.execute("INSERT INTO items (id, name) VALUES (1, 'alpha')")
                migrate(
                    con,
                    (
                        (
                            1,
                            (
                                "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT NOT NULL) STRICT",
                            ),
                        ),
                        (
                            2,
                            ("ALTER TABLE items ADD COLUMN note TEXT NOT NULL DEFAULT ''",),
                        ),
                    ),
                    latest=2,
                )
                self.assertEqual(user_version(con), 2)
                row = con.execute("SELECT name, note FROM items WHERE id = 1").fetchone()
                self.assertEqual(row, ("alpha", ""))
            finally:
                con.close()

    def test_nonsequential_migration_list_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            con = connect_sqlite(Path(tmp) / "state.db")
            try:
                with self.assertRaises(SchemaError):
                    migrate(
                        con,
                        (
                            (1, ("CREATE TABLE a (id INTEGER PRIMARY KEY) STRICT",)),
                            (3, ("CREATE TABLE b (id INTEGER PRIMARY KEY) STRICT",)),
                        ),
                        latest=3,
                    )
                self.assertEqual(user_version(con), 0)
            finally:
                con.close()

    def test_failed_migration_rolls_back_and_keeps_prior_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            con = connect_sqlite(Path(tmp) / "state.db")
            try:
                migrate(
                    con,
                    ((1, ("CREATE TABLE items (id INTEGER PRIMARY KEY) STRICT",)),),
                    latest=1,
                )
                with self.assertRaises(sqlite3.OperationalError):
                    migrate(
                        con,
                        (
                            (1, ("CREATE TABLE items (id INTEGER PRIMARY KEY) STRICT",)),
                            (2, ("CREATE TABLE broken (",)),
                        ),
                        latest=2,
                    )
                self.assertEqual(user_version(con), 1)
                names = {
                    row[0]
                    for row in con.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                self.assertIn("items", names)
                self.assertNotIn("broken", names)
                self.assertFalse(con.in_transaction)
            finally:
                con.close()

    def test_migration_commits_between_preflight_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.db"
            with closing(connect_sqlite(path)) as writer:
                # Force a commit after the opener reads zero but before it
                # checks for tables. Both reads must see the same snapshot.
                def read_version(con):
                    version = user_version(con)
                    if con is not writer and version == 0:
                        migrate(writer, STATE_MIGRATIONS, latest=STATE_USER_VERSION)
                    return version

                with patch("grain.store.sqlite.user_version", side_effect=read_version):
                    with closing(open_state_db(path)) as reader:
                        self.assertEqual(user_version(reader), STATE_USER_VERSION)
                        reader.execute("SELECT 1 FROM documents")
                self.assertEqual(user_version(writer), STATE_USER_VERSION)

    def test_wal_retries_only_busy_and_stops_at_deadline(self) -> None:
        busy = sqlite3.OperationalError("database is locked")
        busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
        con = Mock(spec=sqlite3.Connection)
        cursor = Mock()
        cursor.fetchone.return_value = ("wal",)
        con.execute.side_effect = [busy, cursor, cursor, cursor]
        with patch("grain.store.sqlite.time.sleep") as wait:
            _enable_wal(con)
            wait.assert_called_once()
        self.assertEqual(con.execute.call_args_list[0], con.execute.call_args_list[1])

        con.execute.side_effect = busy
        with patch("grain.store.sqlite.time.monotonic", side_effect=[0, 10]):
            with self.assertRaises(sqlite3.OperationalError) as caught:
                _enable_wal(con)
            self.assertIs(caught.exception, busy)

        con.execute.side_effect = sqlite3.OperationalError("disk I/O error")
        with patch("grain.store.sqlite.time.sleep") as wait:
            with self.assertRaisesRegex(sqlite3.OperationalError, "disk I/O"):
                _enable_wal(con)
            wait.assert_not_called()

    def test_concurrent_open_creates_one_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.db"
            errors: list[BaseException] = []
            versions: list[int] = []
            start = threading.Barrier(8, timeout=10)

            def worker() -> None:
                try:
                    start.wait()
                    con = open_state_db(path)
                    try:
                        versions.append(user_version(con))
                    finally:
                        con.close()
                except BaseException as exc:  # noqa: BLE001 — collect for the assertion
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            self.assertEqual(versions, [STATE_USER_VERSION] * 8)
            con = open_state_db(path)
            try:
                self.assertEqual(user_version(con), STATE_USER_VERSION)
            finally:
                con.close()

    def test_audit_db_schema_and_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.db"
            con = open_audit_db(path)
            try:
                self.assertEqual(user_version(con), AUDIT_USER_VERSION)
                names = {
                    row[0]
                    for row in con.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                self.assertEqual(
                    names & {"runs", "run_archives", "run_tombstones"},
                    {"runs", "run_archives", "run_tombstones"},
                )
                for table in ("runs", "run_archives", "run_tombstones"):
                    sql = con.execute(
                        "SELECT sql FROM sqlite_master WHERE name = ?", (table,)
                    ).fetchone()[0]
                    self.assertIn("STRICT", sql)
                run_cols = {row[1] for row in con.execute("PRAGMA table_info(runs)")}
                self.assertEqual(
                    run_cols,
                    {"run_id", "schema_version", "day_utc", "created_utc", "payload_json"},
                )
                archive_cols = {
                    row[1] for row in con.execute("PRAGMA table_info(run_archives)")
                }
                self.assertEqual(
                    archive_cols,
                    {"day_utc", "rel_path", "row_count", "sha256", "archived_utc"},
                )
                wal = Path(str(path) + "-wal")
                shm = Path(str(path) + "-shm")
                self.assertTrue(wal.exists())
                self.assertTrue(shm.exists())
                self.assertEqual(_mode(path), 0o600)
                self.assertEqual(_mode(wal), 0o600)
                self.assertEqual(_mode(shm), 0o600)
            finally:
                con.close()
