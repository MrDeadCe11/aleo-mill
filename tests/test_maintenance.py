"""Checkpoint 3D: no-op ingest, grace-based reclamation, purge, acceptance."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from grain import ingest as ingest_module
from grain.changes import (
    CHANGE_ADD,
    CHANGE_EDIT,
    CHANGE_REMOVE,
    CHANGE_RENAME,
    ChangeBatch,
    ChangeOp,
    ingest_changes,
    plan_reconciliation,
)
from grain.ingest import Ingestor
from grain.needles import apply_needles
from grain.needles.review import NeedleOverrides
from grain.store import CorpusError, open_store, open_store_for_write
from grain.store import corpus as corpus_module
from grain.store import maintenance
from grain.store.corpus import CorpusStore, corpus_dir, state_db_path
from grain.store.lifecycle import (
    generation_root,
    list_generations,
    read_retirements,
    write_retirements,
)
from grain.store.locking import corpus_writer_lock
from grain.store.sqlite import read_active_state, read_pending_ops
from grain.store import table as table_module
from grain.store.table import indexes_healthy, table_shape
from mill.config import DEFAULT_LANCE_CLEANUP_GRACE_MIN
from mill.runtime import Mill
from tests.test_store import _FakeEmbeddings, _settings

ALPHA = "Lockout alpha procedure. Torque flange to 45 Nm. OSHA 1910.147."
BRAVO = "Bravo conveyor isolation checklist for the north bay."
CHARLIE = "Charlie bearing lubrication interval for the spindle."
DELTA = "Delta hydraulic press inspection before each shift."


class Crash(BaseException):
    pass


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _files(path: Path) -> dict[str, tuple[int, int]]:
    return {
        str(child.relative_to(path)): (child.stat().st_mtime_ns, child.stat().st_size)
        for child in path.rglob("*")
        if child.is_file()
    }


def _mill(settings) -> Mill:
    mill = Mill(settings)
    mill._embeddings = _FakeEmbeddings()
    return mill


def _ingest(settings, **kwargs) -> int:
    store = open_store_for_write(settings, rebuild=kwargs.get("rebuild", False))
    try:
        return Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(**kwargs)
    finally:
        store.close()


def _batch(settings, *ops: tuple) -> int:
    store = open_store_for_write(settings)
    try:
        batch = ChangeBatch(
            corpus_id=store.corpus_id,
            root_id="default",
            ops=tuple(ChangeOp(op[0], f"default:{op[1]}", *(f"default:{k}" for k in op[2:])) for op in ops),
        )
        return ingest_changes(settings, batch, embeddings=_FakeEmbeddings(), store=store)
    finally:
        store.close()


def _content(settings) -> dict:
    store = open_store(settings)
    try:
        return {
            "docs": sorted(
                store._con.execute(
                    "SELECT source_key, sha256, status, chunk_count, duplicate_of, "
                    "parse_cache_key FROM documents"
                ).fetchall()
            ),
            "spans": sorted(
                (row["id"], row["text"], row["source_key"], row["page"], row["ordinal"])
                for row in store.iter_spans()
            ),
            "needles": sorted(
                store._con.execute(
                    "SELECT key, span_id, source_key FROM needles"
                ).fetchall()
            ),
        }
    finally:
        store.close()


def _later(minutes: float):
    return patch.object(maintenance, "_now", return_value=time.time() + minutes * 60)


class _Case(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.settings = self._make("work")
        self.root = self.settings.raw_docs_dir

    def _make(self, name: str):
        settings = _settings(self.tmp / name)
        settings.raw_docs_dir.mkdir(parents=True)
        return settings

    def write(self, name: str, text: str) -> Path:
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def seed(self) -> None:
        self.write("alpha.txt", ALPHA)
        self.write("bravo.txt", BRAVO)
        _ingest(self.settings)

    def seed_deleted_rows(self) -> None:
        """Leave deleted rows below the ingest compaction threshold."""
        self.write("alpha.txt", ALPHA)
        self.write("bravo.txt", BRAVO)
        for index in range(12):
            self.write(f"filler{index}.txt", f"Filler procedure number {index} for bay {index}.")
        _ingest(self.settings)
        (self.root / "bravo.txt").unlink()
        _batch(self.settings, (CHANGE_REMOVE, "bravo.txt"))
        self.assertGreater(table_shape(self.open()._open_head_table())[1], 0)

    def open(self):
        store = open_store_for_write(self.settings)
        self.addCleanup(store.close)
        return store

    def corpus(self) -> Path:
        return corpus_dir(self.settings.lance_dir, self.open().corpus_id)

    def active(self) -> tuple[int, int, int]:
        store = open_store(self.settings)
        try:
            return read_active_state(store._con)
        finally:
            store.close()

    def versions(self) -> list[int]:
        store = open_store(self.settings)
        try:
            return sorted(int(v["version"]) for v in store._open_head_table().list_versions())
        finally:
            store.close()

    def assert_converged(self) -> None:
        clean = self._make(f"clean-{len(list(self.tmp.iterdir()))}")
        shutil.copytree(self.settings.raw_docs_dir, clean.raw_docs_dir, dirs_exist_ok=True)
        _ingest(clean)
        self.assertEqual(_content(self.settings), _content(clean))
        self.assert_no_orphans()

    def assert_no_orphans(self) -> None:
        plan = plan_reconciliation(self.settings)
        self.assertEqual(plan.orphan_spans, ())
        self.assertEqual(plan.orphan_needles, ())
        self.assertEqual(plan.span_mismatches, ())
        self.assertEqual(plan.needle_mismatches, ())
        self.assertEqual(plan.orphan_parse_cache, ())
        content = _content(self.settings)
        ids = {span[0] for span in content["spans"]}
        self.assertEqual(len(ids), len(content["spans"]))
        self.assertTrue({needle[1] for needle in content["needles"]} <= ids)
        store = open_store(self.settings)
        try:
            self.assertIsNone(read_pending_ops(store._con))
        finally:
            store.close()


class NoOpTests(_Case):
    def _assert_silent(self, store, action) -> None:
        db = state_db_path(self.settings.lance_dir, store.corpus_id)
        wal = Path(f"{db}-wal")
        observer = sqlite3.connect(db)
        self.addCleanup(observer.close)
        data_version = observer.execute("PRAGMA data_version").fetchone()
        before = (db.read_bytes(), wal.read_bytes() if wal.exists() else b"")
        lance = _files(store.path.parent)
        state = read_active_state(store._con)
        changes = store._con.total_changes
        statements: list[str] = []
        store._con.set_trace_callback(statements.append)
        try:
            with (
                patch.object(corpus_module, "build_indexes", side_effect=AssertionError("fts")),
                patch.object(corpus_module, "compact_table", side_effect=AssertionError("compact")),
                patch.object(maintenance, "_maintain_table", side_effect=AssertionError("optimize")),
            ):
                action()
        finally:
            store._con.set_trace_callback(None)
        writes = [
            sql
            for sql in statements
            if sql.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE", "REPLACE"))
        ]
        self.assertEqual(writes, [])
        self.assertEqual(store._con.total_changes, changes)
        self.assertEqual(observer.execute("PRAGMA data_version").fetchone(), data_version)
        self.assertEqual((db.read_bytes(), wal.read_bytes() if wal.exists() else b""), before)
        self.assertEqual(read_active_state(store._con), state)
        self.assertEqual(_files(store.path.parent), lance)

    def test_noop_ingest_writes_nothing(self) -> None:
        self.settings = replace(self.settings, ingest_max_file_bytes=200)
        self.write("alpha.txt", ALPHA)
        self.write("copy.txt", ALPHA)
        self.write("huge.txt", "x" * 300)
        _ingest(self.settings)
        store = self.open()
        self._assert_silent(
            store, lambda: Ingestor(self.settings, embeddings=_FakeEmbeddings(), store=store).run()
        )
        self._assert_silent(store, store.finalize_ingest)
        self._assert_silent(store, lambda: store.delete_ids(["missing"]))
        self._assert_silent(store, lambda: store.delete_source(str(self.root / "missing.txt")))

        mill = _mill(self.settings)
        self._assert_silent(store, mill.ingest)
        self._assert_silent(
            mill.store, lambda: mill.ingest(paths=[self.root / "alpha.txt", self.root / "copy.txt"])
        )

    def test_missing_index_is_repaired(self) -> None:
        self.seed()
        store = self.open()
        mill = _mill(self.settings)
        for run in (lambda: _ingest(self.settings), mill.ingest):
            table = store._open_head_table()
            for index in table.list_indices():
                table.drop_index(index.name)
            store._con.execute(
                "UPDATE active_state SET spans_lance_version = ?", (int(table.version),)
            )
            revision = self.active()[0]
            run()
            store.checkout_latest()
            self.assertTrue(indexes_healthy(store._open_head_table()))
            self.assertTrue(store.lexical_search("conveyor", k=3))
            self.assertEqual(self.active()[0], revision)
        self.assertTrue(mill.store.lexical_search("conveyor", k=3))

    def test_index_errors_surface(self) -> None:
        self.seed()
        before = self.active()
        self.write("charlie.txt", CHARLIE)
        with patch.object(corpus_module, "build_indexes", side_effect=RuntimeError("index")):
            with self.assertRaisesRegex(RuntimeError, "index"):
                _ingest(self.settings)
        self.assertEqual(self.active(), before)
        with patch.object(corpus_module, "compact_and_prune", side_effect=RuntimeError("prune")):
            with self.assertRaisesRegex(RuntimeError, "prune"):
                _ingest(self.settings, rebuild=True)
        _ingest(self.settings)
        with _later(11), patch.object(maintenance, "prune_versions", side_effect=RuntimeError("late")):
            with self.assertRaisesRegex(RuntimeError, "late"):
                _ingest(self.settings)
        self.assert_converged()

    def test_apply_needles_touches_sqlite_only(self) -> None:
        self.seed()
        self.write("charlie.txt", CHARLIE)
        _ingest(self.settings)
        store = self.open()
        generation = store.path.parent
        before, state = _files(generation), self.active()
        overrides = NeedleOverrides(
            include=[{"raw": "conveyor", "key": "conveyor", "kind": "custom", "aliases": []}]
        )
        with _later(60):
            apply_needles(store, self.settings, overrides=overrides)
        after = self.active()
        self.assertGreater(after[0], state[0])
        self.assertEqual(after[1:], state[1:])
        self.assertEqual(_files(generation), before)
        self.assertIn("conveyor", {row[0] for row in _content(self.settings)["needles"]})


class ReclaimTests(_Case):
    def test_default_grace(self) -> None:
        self.assertEqual(DEFAULT_LANCE_CLEANUP_GRACE_MIN, 10)
        self.assertEqual(self.settings.lance_cleanup_grace_min, 10)

    def test_grace_runs_from_retirement(self) -> None:
        self.seed_deleted_rows()
        original = read_retirements(generation_root(self.corpus(), 1))[0][0]
        # The original version was created long ago but retired just now.
        real = maintenance.list_versions

        def aged(tbl):
            return [(v, c - 86400 if v <= original else c) for v, c in real(tbl)]

        store = self.open()
        self.assertFalse(store.exact_search("conveyor"))
        revision, _gen, live = self.active()
        with patch.object(maintenance, "list_versions", aged):
            with _later(9):
                store.reclaim_expired()
            self.assertIn(original, self.versions())
            with _later(11):
                store.reclaim_expired()
        # Compaction retired `live` just now, so it keeps its own grace period.
        compacted = self.active()[2]
        self.assertGreater(compacted, live)
        self.assertNotIn(original, self.versions())
        self.assertIn(live, self.versions())
        self.assertEqual(table_shape(store._open_head_table())[1], 0)
        with _later(15):
            store.reclaim_expired()
        self.assertIn(live, self.versions())
        with _later(22):
            store.reclaim_expired()
        self.assertEqual(self.versions(), [compacted])
        self.assertEqual(self.active()[2], compacted)
        self.assertEqual(self.active()[0], revision)
        self.assertEqual(table_shape(store._open_head_table())[1], 0)
        self.assertTrue(store.lexical_search("lockout", k=3))

    def test_partial_reclaim_keeps_recent_versions(self) -> None:
        self.seed()
        first = self.active()[2]
        self.write("charlie.txt", CHARLIE)
        _ingest(self.settings)
        second = self.active()[2]
        time.sleep(0.3)
        self.write("delta.txt", DELTA)
        _ingest(self.settings)
        store = self.open()
        generation = store.path.parent
        entries = read_retirements(generation)
        self.assertEqual([below for below, _at in entries][-2:], [second, self.active()[2]])
        # `first` and `second` retired an hour ago; the latest head is live.
        write_retirements(generation, [(second + 1, time.time() - 3600), entries[-1]])
        store.reclaim_expired()
        versions = self.versions()
        self.assertNotIn(first, versions)
        self.assertNotIn(second, versions)
        self.assertIn(second + 1, versions)
        self.assertIn(self.active()[2], versions)

    def test_unrecorded_retirement_starts_clock_now(self) -> None:
        self.seed()
        first = self.active()[2]
        self.write("charlie.txt", CHARLIE)
        with patch.object(corpus_module, "record_retirement", side_effect=Crash()):
            with self.assertRaises(Crash):
                _ingest(self.settings)
        store = self.open()
        store.reclaim_expired()
        self.assertIn(first, self.versions())
        self.assertEqual(read_retirements(store.path.parent)[-1][0], self.active()[2])

    def test_pending_recovery_blocks_pruning(self) -> None:
        self.seed()
        first = self.active()[2]
        self.write("charlie.txt", CHARLIE)
        with patch.object(corpus_module, "_fsync_lance", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                _ingest(self.settings)
        store = self.open()
        with _later(60), self.assertRaises(CorpusError):
            maintenance.reclaim_expired(store)
        self.assertIn(first, self.versions())
        store.reclaim_expired()
        self.assertIn(first, self.versions())
        self.assertIsNone(read_pending_ops(store._con))

    def test_cold_ingest_records_retirement(self) -> None:
        self.seed()
        _rev, gen, version = self.active()
        entries = read_retirements(generation_root(self.corpus(), gen))
        self.assertEqual([below for below, _at in entries], [version])

    def test_pruning_never_moves_the_head(self) -> None:
        self.seed()
        self.write("charlie.txt", CHARLIE)
        _ingest(self.settings)
        state = self.active()
        store = self.open()
        self.assertGreater(table_shape(store._open_head_table())[2], 1)
        with _later(11):
            store.reclaim_expired()
        self.assertEqual(self.active(), state)
        self.assertEqual(self.versions(), [state[2]])
        self.write("delta.txt", DELTA)
        _ingest(self.settings)
        state = self.active()
        self.assertGreater(maintenance.purge(self.settings).lance_versions, 0)
        self.assertEqual(self.active(), state)
        self.assertEqual(self.versions(), [state[2]])

    def test_failed_compaction_rolls_back(self) -> None:
        self.seed_deleted_rows()
        expected = _content(self.settings)
        store = self.open()
        real = corpus_module._fsync_lance

        def fail_once(path):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("disk")
            return real(path)

        for run in (store.reclaim_expired, lambda: maintenance.purge(self.settings)):
            live = self.active()[2]
            calls = 0
            with _later(11), patch.object(corpus_module, "_fsync_lance", fail_once):
                with self.assertRaises(OSError):
                    run()
            self.assertIn(live, self.versions())
            self.assertIsNone(read_pending_ops(store._con))
            self.assertEqual(_content(self.settings), expected)
            self.assertGreater(table_shape(store._open_head_table())[1], 0)
        maintenance.purge(self.settings)
        self.assertEqual(self.versions(), [self.active()[2]])
        self.assertEqual(table_shape(store._open_head_table())[1], 0)

    def test_interrupted_compaction_is_retried(self) -> None:
        for grace in (10, 0):
            with self.subTest(grace=grace):
                self.settings = self._make(f"retry{grace}")
                self.root = self.settings.raw_docs_dir
                self.seed_deleted_rows()
                expected = _content(self.settings)
                self.settings = replace(self.settings, lance_cleanup_grace_min=grace)
                store = self.open()
                live = self.active()[2]
                with _later(11), patch.object(
                    maintenance, "compact_table", side_effect=OSError("disk")
                ):
                    with self.assertRaises(OSError):
                        store.reclaim_expired()
                self.assertEqual(self.versions(), [live])
                self.assertGreater(table_shape(store._open_head_table())[1], 0)

                with _later(12):
                    store.reclaim_expired()
                compacted = self.active()[2]
                self.assertGreater(compacted, live)
                self.assertEqual(table_shape(store._open_head_table())[1], 0)
                if grace:
                    self.assertIn(live, self.versions())
                    with _later(23):
                        store.reclaim_expired()
                self.assertEqual(self.versions(), [compacted])
                self.assertEqual(read_retirements(store.path.parent), [])
                self.assertEqual(_content(self.settings), expected)

    def test_maintenance_keeps_owner_only_modes(self) -> None:
        previous = os.umask(0o022)
        self.addCleanup(os.umask, previous)

        def issues():
            return corpus_module.permission_issues(
                corpus_module.iter_private_paths(self.settings.lance_dir)
            )

        self.seed()
        store = self.open()
        with _later(11):
            store.reclaim_expired()
        self.assertEqual(len(self.versions()), 1)
        self.assertEqual(issues(), [])

        self.write("charlie.txt", CHARLIE)
        _ingest(self.settings)
        with patch.object(corpus_module, "_fsync_lance", side_effect=OSError("disk")):
            self.write("delta.txt", DELTA)
            with self.assertRaises(OSError):
                _ingest(self.settings)
        store.reclaim_expired()
        self.assertIsNone(read_pending_ops(store._con))
        self.assertEqual(issues(), [])

        self.write("echo.txt", "Echo valve inspection schedule for the east wing.")
        _ingest(self.settings)
        shutil.rmtree(store.path / "spans.lance" / "_refs")
        self.assertGreater(maintenance.purge(self.settings).lance_versions, 0)
        self.assertEqual(issues(), [])

    def test_rollback_target_survives_unexpected_prune_write(self) -> None:
        self.seed()
        self.write("charlie.txt", CHARLIE)
        _ingest(self.settings)
        expected = _content(self.settings)
        live = self.active()[2]
        real = table_module._cleanup

        def moving(tbl, older_than, _options=None):
            real(tbl, older_than)

        with (
            patch.object(table_module, "_cleanup", moving),
            patch.object(corpus_module, "_fsync_lance", side_effect=OSError("disk")),
        ):
            with self.assertRaises(OSError):
                maintenance.purge(self.settings)
        self.assertIn(live, self.versions())
        self.assertEqual(_content(self.settings), expected)
        maintenance.purge(self.settings)
        self.assertEqual(self.versions(), [self.active()[2]])
        self.assertEqual(_content(self.settings), expected)

    def test_crash_during_prune_releases_pin(self) -> None:
        self.seed()
        self.write("charlie.txt", CHARLIE)
        _ingest(self.settings)
        store = self.open()
        live = self.active()[2]
        store._con.execute(
            "INSERT INTO pending_ops (one, spans_gen, committed_lance_version) VALUES (1, 1, ?)",
            (live,),
        )
        store._open_head_table().tags.create(table_module._PIN_TAG, live)
        store.reclaim_expired()
        self.assertEqual(store._open_head_table().tags.list(), {})
        self.write("delta.txt", DELTA)
        _ingest(self.settings)
        maintenance.purge(self.settings)
        self.assertEqual(self.versions(), [self.active()[2]])

    def test_rebuild_leaves_outgoing_generation_alone(self) -> None:
        self.seed()
        (self.root / "bravo.txt").unlink()
        _batch(self.settings, (CHANGE_REMOVE, "bravo.txt"))
        outgoing = generation_root(self.corpus(), 1)
        before = _files(outgoing)
        with _later(60), patch.object(
            maintenance, "reclaim_expired", side_effect=AssertionError("reclaim")
        ):
            _ingest(self.settings, rebuild=True)
        self.assertEqual(self.active()[1], 2)
        self.assertEqual(_files(outgoing), before)

    def test_zero_grace_reclaims_after_commit(self) -> None:
        self.settings = replace(self.settings, lance_cleanup_grace_min=0)
        self.seed()
        self.write("alpha.txt", DELTA)
        _ingest(self.settings)
        self.assertEqual(self.versions(), [self.active()[2]])
        self.assert_converged()

    def test_wal_reclaimed_after_grace(self) -> None:
        self.seed()
        store = self.open()
        wal = Path(f"{state_db_path(self.settings.lance_dir, store.corpus_id)}-wal")
        store.delete_source(str(self.root / "bravo.txt"))
        self.assertGreater(wal.stat().st_size, 0)
        store.reclaim_expired()
        self.assertGreater(wal.stat().st_size, 0)
        with _later(11):
            store.reclaim_expired()
        self.assertEqual(wal.stat().st_size, 0)

    def test_rebuild_reclaims_after_grace_or_purge(self) -> None:
        self.seed()
        mill = _mill(self.settings)
        reader = open_store(self.settings)
        self.addCleanup(reader.close)
        count = reader.count()
        mill.ingest(rebuild=True)
        root = self.corpus()
        self.assertEqual(self.active()[1], 2)
        self.assertEqual(reader.count(), count)
        mill.ingest()
        self.assertEqual(list_generations(root), [1, 2])
        aged = time.time() - 11 * 60
        os.utime(generation_root(root, 1), (aged, aged))
        mill.ingest()
        self.assertEqual(list_generations(root), [2])
        mill.ingest(rebuild=True)
        self.assertEqual(list_generations(root), [2, 3])
        self.assertEqual(maintenance.purge(self.settings).generations, 1)
        self.assertEqual(list_generations(root), [3])
        self.assertEqual(reader.count(), count)
        self.assert_converged()


class PurgeTests(_Case):
    def _blob(self, folder: str, digest: str, reader: str = "pypdf") -> Path:
        directory = self.corpus() / folder
        directory.mkdir(exist_ok=True)
        path = directory / f"{digest}-{reader}-{'0' * 16}.json"
        path.write_text("{}", encoding="utf-8")
        return path

    def _report(self, name: str, sources: list[Path], **header) -> Path:
        directory = self.corpus() / "reports"
        directory.mkdir(exist_ok=True)
        rows = [{"kind": "report", "schema_version": 1, "files": len(sources),
                 "flagged_files": len(sources), "flagged_pages": 0, "agreed_files": 0, **header}]
        for source, digest in sources:
            rows.append({"kind": "metrics", "source": str(source),
                         "sidecar": f"/c/{digest}-pypdf-{'0' * 16}.json"})
            rows.append({"kind": "file_flag", "source": str(source), "samples": {"a": "text"}})
        path = directory / f"{name}-reader-diff.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    def test_purge_reclaims_everything_retired(self) -> None:
        self.seed()
        _ingest(self.settings, rebuild=True)
        self.write("charlie.txt", CHARLIE)
        _ingest(self.settings)
        (self.root / "bravo.txt").unlink()
        store = self.open()
        store.delete_source(str(self.root / "bravo.txt"))
        self.write("pending.pdf", DELTA)
        expected = _content(self.settings)
        revision = self.active()[0]
        db = state_db_path(self.settings.lance_dir, store.corpus_id)

        live_parse = sorted((self.corpus() / "parse_cache").glob("*.json"))
        stale = self._blob("parse_cache", _sha(BRAVO))
        superseded = self._blob("parse_cache", _sha(ALPHA))
        temp = self.corpus() / "parse_cache" / ".x.y.tmp"
        temp.write_text("partial")
        kept = [self._blob("compare_cache", _sha(ALPHA)), self._blob("compare_cache", _sha(DELTA))]
        gone = self._blob("compare_cache", _sha(BRAVO))
        mixed = self._report("1", [(self.root / "alpha.txt", _sha(ALPHA)), (self.root / "bravo.txt", _sha(BRAVO))])
        dead = self._report("2", [(self.root / "bravo.txt", _sha(BRAVO))])
        os.utime(mixed, (1000, 1000))

        report = maintenance.purge(self.settings)

        self.assertGreater(report.lance_versions, 0)
        self.assertEqual(self.versions(), [self.active()[2]])
        self.assertEqual(self.active()[0], revision)
        self.assertEqual(list_generations(self.corpus()), [2])
        self.assertEqual(table_shape(store._open_head_table())[1], 0)
        self.assertEqual(_content(self.settings), expected)
        self.assertTrue(store.lexical_search("lubrication", k=3))
        self.assertFalse(stale.exists() or superseded.exists() or temp.exists() or gone.exists())
        self.assertEqual(sorted((self.corpus() / "parse_cache").glob("*.json")), live_parse)
        self.assertTrue(all(path.exists() for path in kept))
        self.assertFalse(dead.exists())
        rows = [json.loads(line) for line in mixed.read_text().splitlines()]
        self.assertEqual((rows[0]["files"], rows[0]["flagged_files"]), (1, 1))
        self.assertEqual({row["source"] for row in rows[1:]}, {str(self.root / "alpha.txt")})
        self.assertEqual(mixed.stat().st_mtime, 1000)
        self.assertEqual(mixed.stat().st_mode & 0o777, 0o600)
        wal = Path(f"{db}-wal")
        self.assertEqual(wal.stat().st_size if wal.exists() else 0, 0)
        self.assertNotIn(b"bravo.txt", db.read_bytes())
        self.assertEqual(db.stat().st_mode & 0o777, 0o600)

        again = maintenance.purge(self.settings)
        self.assertEqual(again, maintenance.PurgeReport())

    def test_purge_after_root_relocation(self) -> None:
        self.seed()
        sources = [(self.root / "alpha.txt", _sha(ALPHA)), (self.root / "bravo.txt", _sha(BRAVO))]
        stamped = self._report("1", sources, root=str(self.root))
        legacy = self._report("2", sources)
        moved = self.tmp / "moved"
        shutil.move(str(self.root), str(moved))
        mill = _mill(self.settings)
        mill.relocate_root(moved)
        self.settings = replace(self.settings, raw_docs_dir=moved)
        (moved / "bravo.txt").unlink()
        maintenance.purge(self.settings)
        for path in (stamped, legacy):
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual({Path(r["source"]).name for r in rows[1:]}, {"alpha.txt"})

    def test_purge_drops_report_rows_outside_the_scan(self) -> None:
        self.seed()
        outside = self.tmp / "outside.txt"
        outside.write_text(CHARLIE, encoding="utf-8")
        link = self.root / "link.txt"
        link.symlink_to(outside)
        hidden = self.write(".hidden.txt", DELTA)
        report = self._report("1", [
            (self.root / "alpha.txt", _sha(ALPHA)),
            (link, _sha(CHARLIE)),
            (hidden, _sha(DELTA)),
        ])
        self.assertEqual(maintenance.purge(self.settings).report_rows, 4)
        rows = [json.loads(line) for line in report.read_text().splitlines()]
        self.assertEqual({row["source"] for row in rows[1:]}, {str(self.root / "alpha.txt")})

    def test_purge_refusals_destroy_nothing(self) -> None:
        self.seed()
        self.write("charlie.txt", CHARLIE)
        _ingest(self.settings)
        versions = self.versions()
        root = self.corpus()
        with corpus_writer_lock(root), self.assertRaisesRegex(CorpusError, "busy"):
            maintenance.purge(self.settings)
        bad = self._report("1", [])
        bad.write_text("{not json\n")
        with self.assertRaisesRegex(CorpusError, "unreadable"):
            maintenance.purge(self.settings)
        bad.unlink()
        self.assertEqual(self.versions(), versions)
        shutil.move(str(self.root), str(self.tmp / "away"))
        with self.assertRaisesRegex(CorpusError, "unavailable"):
            maintenance.purge(self.settings)

    def test_purge_reports_sqlite_errors_as_corpus_errors(self) -> None:
        from grain.store.sqlite import SchemaError

        self.seed()
        for error in (sqlite3.OperationalError("disk I/O error"), SchemaError("schema")):
            with patch.object(maintenance, "vacuum_state", side_effect=error):
                with self.assertRaisesRegex(CorpusError, str(error)):
                    maintenance.purge(self.settings)

    def test_cli_purge(self) -> None:
        from app.cli import app

        runner = CliRunner()
        with patch("app.cli.load_settings", return_value=self.settings):
            missing = runner.invoke(app, ["maintenance", "purge"])
            self.assertEqual(missing.exit_code, 1)
            self.assertFalse(self.settings.lance_dir.exists())
            self.seed()
            self.write("charlie.txt", CHARLIE)
            _ingest(self.settings)
            result = runner.invoke(app, ["maintenance", "purge"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("lance versions removed:", result.output)
        self.assertEqual(len(self.versions()), 1)


class AcceptanceTests(_Case):
    def test_duplicate_and_out_of_order_saves(self) -> None:
        self.seed()
        self.write("charlie.txt", CHARLIE)
        _batch(self.settings, (CHANGE_ADD, "charlie.txt"), (CHANGE_ADD, "charlie.txt"))
        _batch(self.settings, (CHANGE_ADD, "charlie.txt"))
        self.write("alpha.txt", DELTA)
        self.write("alpha.txt", DELTA + " Second save.")
        _batch(self.settings, (CHANGE_EDIT, "alpha.txt"))
        state = self.active()
        _batch(self.settings, (CHANGE_EDIT, "alpha.txt"), (CHANGE_ADD, "alpha.txt"))
        _batch(self.settings, (CHANGE_REMOVE, "never.txt"))
        self.assertEqual(self.active(), state)
        self.assert_converged()

    def test_rename_and_canonical_deletion(self) -> None:
        self.write("alpha.txt", ALPHA)
        self.write("bravo.txt", ALPHA)
        self.write("charlie.txt", CHARLIE)
        _ingest(self.settings)
        (self.root / "charlie.txt").rename(self.root / "delta.txt")
        _batch(self.settings, (CHANGE_RENAME, "charlie.txt", "delta.txt"))
        self.assert_converged()
        (self.root / "alpha.txt").unlink()
        _batch(self.settings, (CHANGE_REMOVE, "alpha.txt"))
        self.assert_converged()
        (self.root / "delta.txt").rename(self.root / "echo.txt")
        _mill(self.settings).ingest()
        self.assert_converged()

    def test_relocation_disconnect_contention_restart(self) -> None:
        self.seed()
        mill = _mill(self.settings)
        mill.ingest()
        away = self.tmp / "away"
        shutil.move(str(self.root), str(away))
        mill.ingest()
        store = open_store(self.settings)
        try:
            self.assertGreater(store.count(), 0)
        finally:
            store.close()
        shutil.move(str(away), str(self.root))

        self.write("charlie.txt", CHARLIE)
        with corpus_writer_lock(self.corpus()):
            with self.assertRaisesRegex(CorpusError, "busy"):
                mill.ingest()
        mill.ingest()
        self.assert_converged()

        moved = self.tmp / "moved"
        shutil.move(str(self.root), str(moved))
        mill.relocate_root(moved)
        self.settings = replace(self.settings, raw_docs_dir=moved)
        self.root = moved
        self.write("delta.txt", DELTA)
        mill.ingest()
        mill.store.close()

        restarted = _mill(self.settings)
        (self.root / "bravo.txt").unlink()
        restarted.ingest()
        self.assert_converged()

    def test_crash_at_every_write_boundary(self) -> None:
        def after(fn):
            def wrapper(*args, **kwargs):
                fn(*args, **kwargs)
                raise Crash()
            return wrapper

        def before(_fn):
            def wrapper(*_args, **_kwargs):
                raise Crash()
            return wrapper

        boundaries = [
            (CorpusStore, "_arm_write", before),
            (CorpusStore, "_arm_write", after),
            (CorpusStore, "upsert", after),
            (CorpusStore, "upsert_needles", after),
            (CorpusStore, "upsert_manifest", after),
            (CorpusStore, "set_parse_cache_key", after),
            (corpus_module, "lance_delete_ids", before),
            (corpus_module, "lance_delete_ids", after),
            (corpus_module, "add_span_rows", after),
            (corpus_module, "build_indexes", after),
            (corpus_module, "_fsync_lance", before),
            (corpus_module, "_fsync_lance", after),
            (CorpusStore, "finalize_ingest", after),
            (corpus_module, "record_retirement", before),
            (ingest_module, "stamp_sidecar_applied", before),
            (ingest_module, "drop_orphan_active_sidecars", before),
        ]
        for index, (owner, name, mode) in enumerate(boundaries):
            with self.subTest(boundary=f"{name}:{mode.__name__}"):
                self.settings = self._make(f"crash{index}")
                self.root = self.settings.raw_docs_dir
                self.seed()
                self.write("alpha.txt", ALPHA.replace("45", "60"))
                self.write("charlie.txt", CHARLIE + " OSHA 1910.147.")
                (self.root / "bravo.txt").unlink()
                with patch.object(owner, name, mode(getattr(owner, name))):
                    with self.assertRaises(Crash):
                        _ingest(self.settings)
                reader = open_store(self.settings)
                try:
                    self.assertGreater(reader.count(), 0)
                    self.assertTrue(reader.lexical_search("lockout", k=3))
                    self.assertTrue(
                        reader.vector_search(
                            _FakeEmbeddings().embed_query("lockout"), k=3, min_cosine=0.0
                        )
                    )
                finally:
                    reader.close()
                _mill(self.settings).ingest()
                self.assert_converged()


if __name__ == "__main__":
    unittest.main()
