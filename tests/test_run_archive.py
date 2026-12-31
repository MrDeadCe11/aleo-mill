"""`audit.db` run logging and verified daily archival on synthetic corpora."""

from __future__ import annotations

import errno
import gzip
import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing, redirect_stderr
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

# mill.runtime must load before grain.store.
from mill.runtime import Mill  # isort: skip

from grain.store import sqlite as store
from grain.store.corpus import init_corpus
from grain.store.locking import corpus_writer_lock
from mill import audit, runs
from mill.config import load_file_settings_from_map, spec_for
from mill.pipeline import QueryError
from mill.runs import RunArchiveError, append_run, archive_runs, audit_db_path, iter_runs
from tests.test_pipeline import _settings

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
OLD = "2026-11-01"


class _Crash(BaseException):
    """Stands in for a killed process: no cleanup handlers run."""


def _at(moment):
    if isinstance(moment, str):
        moment = datetime.fromisoformat(moment).replace(hour=9, tzinfo=timezone.utc)
    return patch("mill.runs._now", return_value=moment)


def _record(rid, **extra):
    return {"id": rid, "ts": "2026-11-01T09:00:00+00:00", "question": f"q {rid}",
            "outcome": "empty", "kept": [], **extra}


def _crash_at(step):
    def hook(name):
        if name == step:
            raise _Crash(name)

    return patch("mill.runs._checkpoint", side_effect=hook)


class _Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.settings = _settings(self.tmp, reranker_model=None)
        self.settings.raw_docs_dir.mkdir()
        init_corpus(self.settings)
        self.db = audit_db_path(self.settings)
        self.root = self.db.parent
        self.archive = self.root / "runs/archive/2026-11/20261101.jsonl.gz"
        runs._retry_at.clear()
        self.addCleanup(runs._retry_at.clear)

    def add(self, rid, when=OLD, **extra):
        with _at(when):
            append_run(_record(rid, **extra), settings=replace(self.settings, run_retention_days=0))

    def sql(self, query):
        with closing(sqlite3.connect(self.db)) as con, con:
            return con.execute(query).fetchall()

    def live(self):
        return [row[0] for row in self.sql("SELECT run_id FROM runs ORDER BY run_id")]

    def archived(self):
        return [row[0] for row in self.sql("SELECT day_utc FROM run_archives ORDER BY day_utc")]

    def ids(self):
        return [row["id"] for row in iter_runs(self.settings)]

    def run_archive(self, settings=None):
        with _at(NOW):
            return archive_runs(settings or self.settings)

    def temps(self):
        return list((self.root / "runs").rglob("*.tmp"))


class SettingsTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        loaded = load_file_settings_from_map({})
        self.assertEqual((loaded.run_log, loaded.run_retention_days), ("full", 30))
        loaded = load_file_settings_from_map({"RUN_LOG": "OFF", "RUN_RETENTION_DAYS": "0"})
        self.assertEqual((loaded.run_log, loaded.run_retention_days), ("off", 0))
        for key, value in (("RUN_LOG", "of"), ("RUN_LOG", ""), ("RUN_RETENTION_DAYS", "-1"),
                           ("RUN_RETENTION_DAYS", "soon")):
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError):
                    load_file_settings_from_map({key: value})
                with self.assertRaises(ValueError):
                    spec_for(key).validate(value)


class LiveStoreTests(_Base):
    def test_append_writes_private_wal_row(self):
        self.assertEqual(self.ids(), [])
        self.assertFalse(self.db.exists())
        previous = os.umask(0o022)
        try:
            with _at(NOW):
                self.assertEqual(append_run(_record("a"), settings=self.settings), self.db)
        finally:
            os.umask(previous)
        self.assertEqual(self.db.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.sql("PRAGMA journal_mode"), [("wal",)])
        (rid, version, day, created, payload), = self.sql("SELECT * FROM runs")
        self.assertEqual((rid, version, day), ("a", 1, "2026-12-30"))
        self.assertEqual(created, "2026-12-30T12:00:00.000000+00:00")
        self.assertEqual(json.loads(payload)["schema_version"], 1)
        with closing(store.open_audit_db(self.db)) as con:
            store.insert_run(con, run_id="b", schema_version=1, day_utc=day,
                             created_utc=created, payload_json=payload)
            for suffix in ("-wal", "-shm"):
                self.assertEqual(Path(f"{self.db}{suffix}").stat().st_mode & 0o777, 0o600)

    def test_append_ignores_ingest_writers(self):
        state = store.open_state_db_existing(self.root / "state.db")
        with closing(state), corpus_writer_lock(self.root):
            state.execute("BEGIN IMMEDIATE")
            append_run(_record("a"), settings=self.settings)
            state.execute("ROLLBACK")
        self.assertEqual(self.live(), ["a"])

    def test_concurrent_first_appends(self):
        errors = []
        barrier = threading.Barrier(8)

        def work(n):
            try:
                barrier.wait()
                append_run(_record(f"r{n}"), settings=self.settings)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(self.live()), 8)

    def _mill(self, **overrides):
        mill = Mill(replace(self.settings, **overrides))
        mill.retrieve = MagicMock(return_value=[])
        return mill

    def test_opt_out_covers_success_and_error(self):
        for overrides, kwargs in (({"run_log": "off"}, {}), ({}, {"write_run": False})):
            with self.subTest(overrides=overrides):
                mill = self._mill(**overrides)
                self.assertFalse(mill.query("lockout", **kwargs).logged)
                mill.retrieve.side_effect = RuntimeError("down")
                with self.assertRaises(QueryError) as raised:
                    mill.query("lockout", **kwargs)
                self.assertIsNone(raised.exception.run)
                self.assertFalse(self.db.exists())
        self.assertIsNone(append_run(_record("a"), settings=replace(self.settings, run_log="off")))
        self.assertFalse(self.db.exists())
        self.assertTrue(self._mill().query("lockout").logged)
        self.assertEqual(len(self.live()), 1)

    def test_error_text_is_redacted_and_bounded(self):
        key = "hunter2-synthetic-value"
        mill = self._mill(openai_api_key=key)
        message = (
            f"failed with {key} at '/srv/private dir/plan.pdf' and /home/someone/x.txt "
            "https://user:pw@llm.example:8443/v1?sig=abc Bearer abcdef123456 "
            "password=letmein sk-abcdefghijklmnop " + "word " * 200
        )
        mill.retrieve.side_effect = RuntimeError(message)
        with self.assertRaises(QueryError) as raised:
            mill.query(f"is {key} valid")
        self.assertEqual(str(raised.exception), message)
        (stored,) = iter_runs(self.settings)
        text = json.dumps(stored)
        for leaked in (key, "/srv", "private dir", "/home/someone", "user:pw", "sig=abc",
                       "abcdef123456", "letmein", "sk-abcdefghijklmnop"):
            self.assertNotIn(leaked, text)
        self.assertIn("https://llm.example:8443", stored["error"])
        self.assertLessEqual(len(stored["error"]), runs.MAX_ERROR_CHARS)
        self.assertEqual(raised.exception.run["error"], stored["error"])
        self.assertEqual(runs.redact_error("embedder down"), "embedder down")
        self.assertEqual(
            runs.redact_error("at http://[::1]:8000/v1?k=1"), "at http://[::1]:8000"
        )
        for header in ("Authorization: Bearer abc", "authorization=Basic abc",
                       "{'Authorization': 'Token abc'}"):
            with self.subTest(header=header):
                once = runs.redact_error(header)
                self.assertNotIn("abc", once)
                self.assertEqual(runs.redact_error(once), once)

    def test_invalid_live_payload_is_a_storage_error(self):
        self.add("a")
        self.sql("UPDATE runs SET payload_json = '{broken'")
        with self.assertRaisesRegex(RunArchiveError, "invalid row"):
            self.ids()

    def test_unknown_versions_fail_closed(self):
        self.add("a")
        self.sql("UPDATE runs SET schema_version = 2")
        with self.assertRaises(RunArchiveError):
            self.ids()
        with self.assertRaises(RunArchiveError):
            self.run_archive()
        self.assertEqual(self.live(), ["a"])
        self.sql("PRAGMA user_version = 99")
        with self.assertRaises(store.SchemaError):
            append_run(_record("b"), settings=self.settings)
        with self.assertRaises(RunArchiveError):
            self.ids()
        with self.assertRaisesRegex(RunArchiveError, "unsupported schema version 99"):
            self.run_archive()


class ArchiveTests(_Base):
    def test_round_trip_layout_and_permissions(self):
        later = datetime(2026, 11, 1, 10, tzinfo=timezone.utc)
        self.add("a", later, question="café line")
        self.add("c")
        self.add("b")
        self.add("fresh", NOW)
        before = list(iter_runs(self.settings))
        previous = os.umask(0o022)
        try:
            report = self.run_archive()
        finally:
            os.umask(previous)
        self.assertEqual((report.days, report.rows), ([OLD], 3))
        body = gzip.decompress(self.archive.read_bytes())
        rows = [json.loads(line) for line in body.splitlines()]
        self.assertEqual([row["id"] for row in rows], ["b", "c", "a"])
        self.assertTrue(all(row["schema_version"] == 1 for row in rows))
        self.assertEqual(
            self.sql("SELECT day_utc, rel_path, row_count, sha256 FROM run_archives"),
            [(OLD, "runs/archive/2026-11/20261101.jsonl.gz", 3, hashlib.sha256(body).hexdigest())],
        )
        self.assertEqual(self.live(), ["fresh"])
        self.assertEqual(list(iter_runs(self.settings)), before)
        self.assertEqual(self.archive.stat().st_mode & 0o777, 0o600)
        for parent in list(self.archive.parents)[:3]:
            self.assertEqual(parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(self.run_archive().days, [])

    def test_retention_boundaries(self):
        for age in (0, 1, 29, 30, 31):
            self.add(f"age{age}", NOW - timedelta(days=age))
        off = self.run_archive(replace(self.settings, run_retention_days=0))
        self.assertTrue(off.disabled)
        self.assertEqual(self.archived(), [])
        self.assertEqual(self.run_archive(replace(self.settings, run_retention_days=10**9)).days, [])
        self.assertEqual(self.run_archive().days, ["2026-11-29"])
        self.run_archive(replace(self.settings, run_retention_days=1))
        self.assertEqual(self.live(), ["age0", "age1"])

    def test_missing_database_is_not_created(self):
        self.assertEqual(self.run_archive().days, [])
        self.assertFalse(self.db.exists())

    def test_append_archives_one_day_at_a_time(self):
        self.add("a")
        self.add("b", "2026-11-02")
        with _at(NOW):
            append_run(_record("c"), settings=self.settings)
            self.assertEqual(self.archived(), [OLD])
            append_run(_record("d"), settings=self.settings)
        self.assertEqual(self.archived(), [OLD, "2026-11-02"])

    def test_crash_at_each_step_recovers(self):
        steps = ("written", "synced", "renamed", "verified", "committing", "committed")
        expected = []
        for index, step in enumerate(steps, 1):
            with self.subTest(step=step):
                day = f"2026-10-{index:02d}"
                self.add(step, day)
                expected.append(step)
                with _crash_at(step), self.assertRaises(_Crash):
                    self.run_archive()
                self.assertEqual(self.ids(), expected)
                self.assertEqual(step in self.live(), step != "committed")
                self.run_archive()
                self.assertEqual(self.live(), [])
                self.assertIn(day, self.archived())
                self.assertEqual(self.ids(), expected)
                self.assertEqual(self.temps(), [])

    def test_retry_preserves_mismatched_archive(self):
        self.add("a")
        with _crash_at("renamed"), self.assertRaises(_Crash):
            self.run_archive()
        other = gzip.compress(b'{"schema_version":1,"id":"other"}\n')
        for content in (other, b"not gzip"):
            with self.subTest(content=content[:8]):
                self.archive.write_bytes(content)
                with self.assertRaises(RunArchiveError):
                    self.run_archive()
                self.assertEqual(self.archive.read_bytes(), content)
                self.assertEqual(self.live(), ["a"])
                self.assertEqual(self.archived(), [])

    def test_failed_verification_keeps_live_rows(self):
        self.add("a")
        with patch("mill.runs.archive_digest", return_value=(1, "0" * 64)):
            with self.assertRaisesRegex(RunArchiveError, "verification"):
                self.run_archive()
        self.assertEqual(self.live(), ["a"])
        self.assertEqual(self.archived(), [])

    def test_tampered_or_missing_archive_is_reported(self):
        self.add("a")
        self.add("b", NOW)
        self.run_archive()
        good = self.archive.read_bytes()
        self.archive.write_bytes(gzip.compress(gzip.decompress(good).replace(b"q a", b"q z")))
        with self.assertRaisesRegex(RunArchiveError, "verification"):
            self.ids()
        report = audit.audit_runs([self.db])
        self.assertEqual(report["summary"]["runs"], 1)
        self.assertIn("verification", report["issues"][0]["reason"])
        self.archive.write_bytes(good[:-6])
        with self.assertRaises(RunArchiveError):
            self.ids()
        self.archive.unlink()
        with self.assertRaisesRegex(RunArchiveError, "missing"):
            self.ids()
        self.sql("UPDATE run_archives SET rel_path = '../outside.jsonl.gz'")
        with self.assertRaisesRegex(RunArchiveError, "unexpected path"):
            self.ids()

    def test_unknown_archived_version_fails_closed(self):
        self.add("a")
        self.run_archive()
        body = b'{"schema_version":2,"id":"a","outcome":"empty"}\n'
        self.archive.write_bytes(gzip.compress(body))
        self.sql(f"UPDATE run_archives SET sha256 = '{hashlib.sha256(body).hexdigest()}'")
        for path in (self.db, self.archive):
            with self.subTest(path=path.name):
                with self.assertRaises(audit.UnsupportedRunVersionError):
                    audit.audit_runs([path])

    def test_preflight_requires_headroom(self):
        self.add("a")
        with closing(store.open_audit_db(self.db)) as con:
            size = store.run_day_bytes(con, OLD)
        needed = -(-size * 11 // 10)
        with patch("mill.runs.shutil.disk_usage", return_value=SimpleNamespace(free=needed - 1)):
            with self.assertRaisesRegex(RunArchiveError, "insufficient disk space"):
                self.run_archive()
        self.assertEqual(self.live(), ["a"])
        self.assertFalse(self.archive.exists())
        with patch("mill.runs.shutil.disk_usage", return_value=SimpleNamespace(free=needed)):
            self.assertEqual(self.run_archive().rows, 1)

    def test_disk_errors_keep_live_rows(self):
        self.add("a")
        full = OSError(errno.ENOSPC, "No space left on device")
        for target in ("mill.runs.gzip.GzipFile.write", "mill.runs.os.fsync", "mill.runs.os.replace"):
            with self.subTest(target=target):
                (self.root / "runs/archive/2026-11").mkdir(parents=True, exist_ok=True)
                with patch(target, side_effect=full):
                    with self.assertRaisesRegex(RunArchiveError, "disk exhausted"):
                        self.run_archive()
                self.assertEqual(self.live(), ["a"])
                self.assertEqual(self.archived(), [])
                self.assertEqual(self.temps(), [])
        with patch.object(store, "commit_run_archive",
                          side_effect=sqlite3.OperationalError("database or disk is full")):
            with self.assertRaisesRegex(RunArchiveError, "disk exhausted"):
                self.run_archive()
        self.assertEqual(self.live(), ["a"])
        self.assertEqual(self.run_archive().rows, 1)

    def test_auto_archive_failure_keeps_append_and_backs_off(self):
        self.add("a")
        err = StringIO()
        with (
            _at(NOW),
            redirect_stderr(err),
            patch("mill.runs._preflight", side_effect=RunArchiveError("no room")) as preflight,
        ):
            append_run(_record("b"), settings=self.settings)
            append_run(_record("c"), settings=self.settings)
        self.assertEqual(preflight.call_count, 1)
        self.assertIn("no room", err.getvalue())
        self.assertEqual(self.live(), ["a", "b", "c"])

    def test_appends_continue_during_archival(self):
        for n in range(20):
            self.add(f"old{n:02d}")
        paused, resume = threading.Event(), threading.Event()
        errors = []

        def hook(step):
            if step == "verified":
                paused.set()
                resume.wait(20)

        def work():
            try:
                archive_runs(self.settings)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        with _at(NOW), patch("mill.runs._checkpoint", side_effect=hook):
            worker = threading.Thread(target=work)
            worker.start()
            try:
                self.assertTrue(paused.wait(20))
                writers = [
                    threading.Thread(target=append_run, args=(_record(f"new{n}"),),
                                     kwargs={"settings": self.settings})
                    for n in range(6)
                ]
                for writer in writers:
                    writer.start()
                for writer in writers:
                    writer.join(20)
                self.assertEqual(len(self.live()), 26)
                self.assertEqual(len(self.ids()), 26)
                with self.assertRaises(runs.ArchiveBusyError):
                    archive_runs(self.settings)
            finally:
                resume.set()
                worker.join(20)
        self.assertEqual(errors, [])
        self.assertEqual(self.live(), [f"new{n}" for n in range(6)])
        self.assertEqual(len(set(self.ids())), 26)

    def test_clock_behind_archive_is_refused(self):
        self.add("a")
        self.run_archive()
        with _at(OLD), self.assertRaisesRegex(RunArchiveError, "clock"):
            append_run(_record("b"), settings=self.settings)
        self.assertEqual(self.ids(), ["a"])

    def test_symlinked_archive_directory_is_refused(self):
        self.add("a")
        outside = self.tmp / "outside"
        outside.mkdir()
        (self.root / "runs").symlink_to(outside)
        with self.assertRaises(RunArchiveError):
            self.run_archive()
        self.assertEqual(list(outside.iterdir()), [])
        self.assertEqual(self.live(), ["a"])


class ExportClearTests(_Base):
    DAYS = ("2026-11-01", "2026-11-02", "2026-11-03")

    def setUp(self):
        super().setUp()
        self.out = self.tmp / "export.zip"
        self.auto = replace(self.settings, run_archive_clear_after_export=True)

    def seed(self):
        for index, day in enumerate(self.DAYS):
            self.add(f"d{index}a", day, question="café")
            self.add(f"d{index}b", day)
        self.add("live", NOW)
        self.run_archive()

    def tombstones(self):
        return self.sql(
            "SELECT day_utc, operator, reason, export_sha256 FROM run_tombstones ORDER BY id"
        )

    def files(self):
        return sorted(p.name for p in (self.root / "runs").rglob("*.jsonl.gz"))

    def leftovers(self):
        return list(self.tmp.glob(".runs-export-*"))

    def test_setting_defaults_off_and_is_strict(self):
        key = "RUN_ARCHIVE_CLEAR_AFTER_EXPORT"
        self.assertFalse(load_file_settings_from_map({}).run_archive_clear_after_export)
        self.assertTrue(load_file_settings_from_map({key: "true"}).run_archive_clear_after_export)
        with self.assertRaises(ValueError):
            load_file_settings_from_map({key: "maybe"})

    def test_every_record_survives_archive_and_export(self):
        for index, day in enumerate((*self.DAYS, "2026-12-30")):
            self.add(f"r{index}", day, question=f"question {index} ✓")
        before = list(iter_runs(self.settings))
        self.run_archive()
        report = runs.export_runs(self.settings, self.out)
        self.assertEqual(report.rows, 4)
        self.assertEqual(report.sha256, hashlib.sha256(self.out.read_bytes()).hexdigest())
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o600)
        manifest = audit.verify_export(self.out)
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual([d["source"] for d in manifest["days"]], ["archive"] * 3 + ["live"])
        self.assertEqual(list(audit._bundle_rows(self.out)), before)
        self.assertEqual(self.leftovers(), [])

    def test_default_export_clears_nothing(self):
        self.seed()
        self.assertIsNone(runs.export_runs(self.settings, self.out).cleared)
        self.assertEqual(self.archived(), list(self.DAYS))
        self.assertEqual(self.tombstones(), [])

    def test_range_is_inclusive_and_partial_export_clears_only_its_days(self):
        self.seed()
        report = runs.export_runs(self.auto, self.out, since=self.DAYS[1], until=self.DAYS[1])
        self.assertEqual(report.days, [self.DAYS[1]])
        self.assertEqual([r["id"] for r in audit._bundle_rows(self.out)], ["d1a", "d1b"])
        self.assertEqual(report.cleared.days, [self.DAYS[1]])
        self.assertEqual(self.archived(), [self.DAYS[0], self.DAYS[2]])
        self.assertEqual(self.files(), ["20261101.jsonl.gz", "20261103.jsonl.gz"])
        stones = self.tombstones()
        self.assertEqual([s[2] for s in stones],
                         ["[intent] cleared after export", "[completed] cleared after export"])
        self.assertTrue(all(s[0] == self.DAYS[1] and s[1] and s[3] == report.sha256 for s in stones))

    def test_auto_clear_never_touches_live_or_newly_archived_days(self):
        self.seed()
        self.add("later", "2026-11-20")

        def hook(step):
            if step == "export-published":
                archive_runs(replace(self.settings, run_retention_days=5))

        with _at(NOW), patch("mill.runs._checkpoint", side_effect=hook):
            report = runs.export_runs(self.auto, self.out)
        self.assertEqual(report.cleared.days, list(self.DAYS))
        self.assertEqual(self.archived(), ["2026-11-20"])
        self.assertEqual(self.live(), ["live"])

    def test_auto_clear_keeps_changed_days(self):
        self.seed()

        def hook(step):
            if step == "export-published":
                self.sql(f"UPDATE run_archives SET sha256 = '{'0' * 64}' WHERE day_utc = '{OLD}'")

        with patch("mill.runs._checkpoint", side_effect=hook):
            report = runs.export_runs(self.auto, self.out)
        self.assertEqual(report.cleared.kept, [OLD])
        self.assertEqual(self.archived(), [OLD])
        self.assertTrue(self.archive.exists())

    def _assert_nothing_cleared(self):
        self.assertEqual(self.archived(), list(self.DAYS))
        self.assertEqual(self.tombstones(), [])
        self.assertEqual(self.leftovers(), [])

    def test_failed_exports_clear_nothing(self):
        self.seed()
        full = OSError(errno.ENOSPC, "No space left on device")
        for target, error in (
            ("mill.runs._day_lines", full),
            ("mill.runs.os.fsync", full),
            ("mill.runs.verify_export", RunArchiveError("bad")),
            ("mill.runs._publish_export", full),
        ):
            with self.subTest(target=target), patch(target, side_effect=error):
                with self.assertRaises(RunArchiveError):
                    runs.export_runs(self.auto, self.out)
                self.assertFalse(self.out.exists())
                self._assert_nothing_cleared()

        def tamper(step):
            if step == "export-published":
                self.out.write_bytes(b"damaged")

        with patch("mill.runs._checkpoint", side_effect=tamper):
            with self.assertRaises(RunArchiveError):
                runs.export_runs(self.auto, self.out)
        self.assertFalse(self.out.exists())
        self._assert_nothing_cleared()
        self.archive.write_bytes(gzip.compress(b'{"schema_version":1}\n'))
        with self.assertRaisesRegex(RunArchiveError, "verification"):
            runs.export_runs(self.auto, self.out)
        self.assertFalse(self.out.exists())
        self._assert_nothing_cleared()

    def test_export_rejects_bad_targets_and_ranges(self):
        with self.assertRaisesRegex(RunArchiveError, "no runs"):
            runs.export_runs(self.settings, self.out)
        self.assertFalse(self.db.exists())
        self.seed()
        self.out.write_bytes(b"keep")
        for out, kwargs in (
            (self.out, {}),
            (self.root / "x.zip", {}),
            (self.tmp / "missing" / "x.zip", {}),
            (self.tmp / "x", {}),
            (self.tmp / "x.zip", {"since": "2026-13-01"}),
            (self.tmp / "x.zip", {"since": "20261101"}),
            (self.tmp / "x.zip", {"since": "2026-11-02", "until": "2026-11-01"}),
            (self.tmp / "x.zip", {"until": "2020-01-01"}),
        ):
            with self.subTest(out=out.name, kwargs=kwargs):
                with self.assertRaises(RunArchiveError):
                    runs.export_runs(self.settings, out, **kwargs)
        self.assertEqual(self.out.read_bytes(), b"keep")
        self.assertFalse((self.tmp / "x.zip").exists())
        self.assertEqual(self.leftovers(), [])

    def test_export_without_hard_links(self):
        self.seed()
        with patch("mill.runs.os.link", side_effect=OSError(errno.EPERM, "no links")):
            self.assertEqual(runs.export_runs(self.settings, self.out).rows, 7)
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o600)

    def test_appends_continue_during_export(self):
        self.seed()
        done = []

        def hook(step):
            if step == "export-day" and not done:
                writer = threading.Thread(
                    target=lambda: done.append(append_run(_record("during"), settings=self.settings))
                )
                writer.start()
                writer.join(10)
                self.assertEqual(len(done), 1)

        with _at(NOW), patch("mill.runs._checkpoint", side_effect=hook):
            report = runs.export_runs(self.auto, self.out)
        self.assertEqual(report.rows, 7)
        self.assertEqual(self.live(), ["during", "live"])

    def test_explicit_clear_through_and_tombstones_persist(self):
        self.seed()
        report = runs.clear_run_archive(self.settings, through=self.DAYS[1])
        self.assertEqual((report.days, report.rows), (list(self.DAYS[:2]), 4))
        self.assertEqual(self.ids(), ["d2a", "d2b", "live"])
        first = self.tombstones()
        self.assertEqual(len(first), 4)
        self.assertTrue(all(s[3] == "" for s in first))
        runs.clear_run_archive(self.settings)
        self.assertEqual(self.tombstones()[:4], first)
        self.assertEqual(len(self.tombstones()), 6)
        self.assertEqual(self.files(), [])
        self.assertEqual(self.live(), ["live"])
        self.assertEqual(runs.clear_run_archive(self.settings).days, [])
        with _at(OLD), self.assertRaisesRegex(RunArchiveError, "clock"):
            append_run(_record("late"), settings=self.settings)

    def test_crash_at_each_clear_step_recovers(self):
        steps = ("clear-selected", "clear-intending", "clear-intended",
                 "clear-unlinked", "clear-completing", "clear-completed")
        for index, step in enumerate(steps, 1):
            with self.subTest(step=step):
                day = f"2026-10-{index:02d}"
                self.add(step, day)
                self.run_archive()
                with _crash_at(step), self.assertRaises(_Crash):
                    runs.clear_run_archive(self.settings)
                committed = index > 2
                self.assertEqual(self.ids(), [] if committed else [step])
                retry = runs.clear_run_archive(self.settings)
                self.assertEqual(retry.recovered, [day] if 2 < index < 6 else [])
                self.assertEqual(self.ids(), [])
                self.assertEqual(self.files(), [])
                self.assertEqual(
                    [s[2] for s in self.tombstones() if s[0] == day],
                    ["[intent] explicit clear", "[completed] explicit clear"],
                )

    def test_export_and_archive_finish_interrupted_clears(self):
        self.seed()
        for day, recover in (
            (self.DAYS[0], lambda: runs.export_runs(self.settings, self.out)),
            (self.DAYS[1], self.run_archive),
        ):
            with _crash_at("clear-intended"), self.assertRaises(_Crash):
                runs.clear_run_archive(self.settings, through=day)
            recover()
            self.assertEqual(self.tombstones()[-1][2], "[completed] explicit clear")
        self.assertEqual(self.files(), ["20261103.jsonl.gz"])

    def test_gui_clear_requires_confirmation(self):
        from app.gui import confirm_clear_run_archive

        ask = MagicMock(return_value=False)
        self.assertEqual(confirm_clear_run_archive(self.settings, ask), {})
        ask.assert_not_called()
        self.seed()
        self.assertIsNone(confirm_clear_run_archive(self.settings, ask))
        self.assertIn("6 archived runs over 3 days", ask.call_args.args[1])
        ask.return_value = True
        days = confirm_clear_run_archive(self.settings, ask)
        self.add("extra", "2026-11-04")
        self.run_archive()
        runs.clear_run_archive(self.settings, expected=days)
        self.assertEqual(self.archived(), ["2026-11-04"])


if __name__ == "__main__":
    unittest.main()
