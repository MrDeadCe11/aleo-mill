"""Checkpoint 7B: polling watcher, settle, coalesce, and share-fault safety."""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from grain.changes import plan_reconciliation
from grain.ingest import Ingestor, corpus_coverage_for
from grain.store import init_corpus, open_store, open_store_for_write
from grain.store.corpus import corpus_dir, state_db_path
from grain.store.locking import corpus_writer_lock
from grain.store.sqlite import open_state_db_existing, read_pending_ops
from grain.watch import (
    CorpusWatcher,
    _InotifyHints,
    format_monitor_status,
    read_watch_status,
    watch_status_path,
)
from mill.runtime import Mill
from tests.test_store import _FakeEmbeddings, _settings


def _watch_settings(tmp: Path, **overrides):
    settings = replace(
        _settings(tmp),
        watch_poll_interval_s=0.1,
        watch_settle_s=0.0,
        watch_batch_max_wait_s=0.0,
        watch_batch_max_ops=32,
    )
    return replace(settings, **overrides) if overrides else settings


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _boot(settings) -> Mill:
    settings.raw_docs_dir.mkdir(parents=True, exist_ok=True)
    init_corpus(settings)
    store = open_store_for_write(settings)
    try:
        Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
    finally:
        store.close()
    mill = Mill(settings)
    mill._embeddings = _FakeEmbeddings()
    return mill


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += float(delta)


def _poll(watcher: CorpusWatcher, clock: _Clock | None = None) -> bool:
    interval = float(watcher.settings.watch_poll_interval_s or 0.1)
    if clock is not None:
        clock.advance(interval)
    else:
        time.sleep(interval)
    return watcher.cycle()


def _until_idle(
    watcher: CorpusWatcher, *, cycles: int = 8, clock: _Clock | None = None
) -> None:
    for _ in range(cycles):
        if _poll(watcher, clock):
            return
    raise AssertionError("watcher did not become idle")


def _lance_versions(settings) -> int:
    store = open_store(settings)
    try:
        table = store._open_table()
        return 0 if table is None else len(table.list_versions())
    finally:
        store.close()


def _pending(settings) -> object:
    store = open_store(settings)
    try:
        corpus_id = store.corpus_id
    finally:
        store.close()
    con = open_state_db_existing(state_db_path(settings.lance_dir, corpus_id))
    try:
        return read_pending_ops(con)
    finally:
        con.close()


def _run_watch_process(settings, ready) -> None:
    mill = Mill(settings)
    mill._embeddings = _FakeEmbeddings()
    ready.set()
    mill.watch()
    mill.close()


def _hold_lock(corpus_root: str, ready, release) -> None:
    with corpus_writer_lock(Path(corpus_root), wait=True):
        ready.set()
        release.wait(10)


class WatcherTests(unittest.TestCase):
    def test_slow_write_waits_for_settle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(root, watch_settle_s=2.0)
            _write(settings.raw_docs_dir / "keep.txt", "Lockout tagout procedure.")
            mill = _boot(settings)
            clock = _Clock()
            watcher = CorpusWatcher(mill, clock=clock, sleeper=lambda _s: None)
            watcher._boot()
            target = settings.raw_docs_dir / "copy.txt"
            target.write_text("partial copy", encoding="utf-8")
            _poll(watcher, clock)
            store = open_store(settings)
            try:
                self.assertIsNone(store.document_row("default:copy.txt"))
            finally:
                store.close()
            with target.open("a", encoding="utf-8") as handle:
                handle.write(" still writing lockout")
            clock.advance(1.0)
            _poll(watcher, clock)
            store = open_store(settings)
            try:
                self.assertIsNone(store.document_row("default:copy.txt"))
            finally:
                store.close()
            clock.advance(2.0)
            _until_idle(watcher, clock=clock)
            store = open_store(settings)
            try:
                row = store.document_row("default:copy.txt")
                self.assertIsNotNone(row)
                self.assertEqual(row["status"], "ok")
            finally:
                store.close()
            mill.close()

    def test_burst_edits_coalesce_into_bounded_batches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(
                root,
                watch_batch_max_wait_s=5.0,
                watch_batch_max_ops=8,
            )
            _write(settings.raw_docs_dir / "keep.txt", "Lockout tagout procedure.")
            mill = _boot(settings)
            before = _lance_versions(settings)
            clock = _Clock()
            watcher = CorpusWatcher(mill, clock=clock, sleeper=lambda _s: None)
            watcher._boot()
            _poll(watcher, clock)
            for index in range(6):
                _write(
                    settings.raw_docs_dir / f"burst-{index}.txt",
                    f"Burst document {index} lockout.",
                )
            _poll(watcher, clock)
            self.assertGreaterEqual(len(watcher._queued), 1)
            mid = _lance_versions(settings)
            self.assertEqual(mid, before)
            clock.advance(5.0)
            watcher.cycle()
            after = _lance_versions(settings)
            self.assertGreater(after, before)
            self.assertLess(after - before, 6)
            store = open_store(settings)
            try:
                for index in range(6):
                    row = store.document_row(f"default:burst-{index}.txt")
                    self.assertIsNotNone(row)
                    self.assertEqual(row["status"], "ok")
            finally:
                store.close()
            mill.close()

    def test_share_disconnect_backs_off_without_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw = base / "raw"
            share = base / "share"
            raw.mkdir()
            share.mkdir()
            settings = replace(
                _watch_settings(base),
                corpus_roots=f"default={raw},share={share}",
            )
            _write(raw / "local.txt", "Local lockout procedure.")
            _write(share / "remote.txt", "Remote energy isolation.")
            mill = _boot(settings)
            clock = _Clock()
            watcher = CorpusWatcher(mill, clock=clock, sleeper=lambda _s: None)
            watcher._boot()
            _until_idle(watcher, clock=clock)
            hidden = base / "share-offline"
            share.rename(hidden)
            _poll(watcher, clock)
            self.assertEqual(watcher._roots["share"].status, "unavailable")
            self.assertGreater(watcher._roots["share"].backoff_s, 0)
            store = open_store(settings)
            try:
                row = store.document_row("share:remote.txt")
                self.assertIsNotNone(row)
                self.assertEqual(row["status"], "ok")
            finally:
                store.close()
            first_backoff = watcher._roots["share"].backoff_s
            clock.advance(first_backoff)
            watcher.cycle()
            self.assertGreaterEqual(
                watcher._roots["share"].backoff_s, first_backoff
            )
            hidden.rename(share)
            clock.advance(watcher._roots["share"].backoff_s)
            _until_idle(watcher, cycles=12, clock=clock)
            self.assertEqual(watcher._roots["share"].status, "ok")
            mill.close()

    def test_writer_lock_contention_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(root)
            _write(settings.raw_docs_dir / "keep.txt", "Lockout tagout procedure.")
            mill = _boot(settings)
            store = open_store(settings)
            try:
                corpus_root = corpus_dir(settings.lance_dir, store.corpus_id)
            finally:
                store.close()
            _write(settings.raw_docs_dir / "late.txt", "Late lockout note.")
            ctx = multiprocessing.get_context("spawn")
            ready = ctx.Event()
            release = ctx.Event()
            holder = ctx.Process(
                target=_hold_lock, args=(str(corpus_root), ready, release)
            )
            holder.start()
            try:
                self.assertTrue(ready.wait(10))
                watcher = CorpusWatcher(mill)
                watcher._boot()
                _poll(watcher)
                self.assertTrue(watcher._queued)
                store = open_store(settings)
                try:
                    self.assertIsNone(store.document_row("default:late.txt"))
                finally:
                    store.close()
            finally:
                release.set()
                holder.join(10)
            _poll(watcher)
            store = open_store(settings)
            try:
                row = store.document_row("default:late.txt")
                self.assertIsNotNone(row)
            finally:
                store.close()
            mill.close()

    def test_file_vanishing_mid_batch_does_not_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(root, watch_batch_max_wait_s=5.0)
            _write(settings.raw_docs_dir / "keep.txt", "Lockout tagout procedure.")
            mill = _boot(settings)
            clock = _Clock()
            watcher = CorpusWatcher(mill, clock=clock, sleeper=lambda _s: None)
            watcher._boot()
            _poll(watcher, clock)
            gone = settings.raw_docs_dir / "gone.txt"
            stay = settings.raw_docs_dir / "stay.txt"
            _write(gone, "Temporary lockout note.")
            _write(stay, "Kept lockout note.")
            _poll(watcher, clock)
            self.assertTrue(watcher._queued)
            gone.unlink()
            clock.advance(5.0)
            watcher.cycle()
            store = open_store(settings)
            try:
                self.assertIsNone(store.document_row("default:gone.txt"))
                row = store.document_row("default:stay.txt")
                self.assertIsNotNone(row)
                self.assertEqual(row["status"], "ok")
            finally:
                store.close()
            mill.close()

    def test_sigterm_leaves_queryable_index_and_no_pending_ops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(root, watch_poll_interval_s=0.2)
            _write(settings.raw_docs_dir / "keep.txt", "Lockout tagout procedure.")
            mill = _boot(settings)
            mill.close()
            for index in range(4):
                _write(
                    settings.raw_docs_dir / f"term-{index}.txt",
                    f"SIGTERM document {index} lockout.",
                )
            ctx = multiprocessing.get_context("spawn")
            ready = ctx.Event()
            worker = ctx.Process(
                target=_run_watch_process, args=(settings, ready)
            )
            worker.start()
            try:
                self.assertTrue(ready.wait(10))
                time.sleep(0.15)
                os.kill(worker.pid, signal.SIGTERM)
                worker.join(10)
                self.assertFalse(worker.is_alive())
                self.assertEqual(worker.exitcode, 0)
            finally:
                if worker.is_alive():
                    worker.kill()
                    worker.join(5)
            store = open_store(settings)
            try:
                self.assertGreaterEqual(store.count(), 1)
                self.assertIsNone(_pending(settings))
            finally:
                store.close()
            plan = plan_reconciliation(settings)
            self.assertFalse(plan.orphan_spans)
            self.assertFalse(plan.orphan_needles)
            self.assertFalse(plan.orphan_parse_cache)
            status = watch_status_path(settings)
            self.assertTrue(status.is_file())
            self.assertEqual(status.stat().st_mode & 0o777, 0o600)
            payload = read_watch_status(settings)
            self.assertFalse(payload["running"])
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            try:
                hits = mill.retrieve("lockout")
                self.assertTrue(hits)
            finally:
                mill.close()

    def test_watch_converges_with_clean_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(root)
            _write(settings.raw_docs_dir / "keep.txt", "Lockout tagout procedure.")
            mill = _boot(settings)
            _write(settings.raw_docs_dir / "new.txt", "New energy isolation note.")
            (settings.raw_docs_dir / "keep.txt").unlink()
            watcher = CorpusWatcher(mill)
            watcher._boot()
            _until_idle(watcher)
            watched = corpus_coverage_for(settings)
            store = open_store_for_write(settings)
            try:
                Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            finally:
                store.close()
            clean = corpus_coverage_for(settings)
            self.assertEqual(sorted(watched.ingested), sorted(clean.ingested))
            plan = plan_reconciliation(settings)
            self.assertFalse(plan.missing_documents)
            self.assertFalse(plan.prune)
            mill.close()
            plan = plan_reconciliation(settings)
            self.assertFalse(plan.orphan_spans)
            self.assertFalse(plan.orphan_needles)
            self.assertFalse(plan.span_mismatches)
            self.assertFalse(plan.needle_mismatches)

    def test_status_omits_document_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(root)
            secret = "secret-manual-name.txt"
            _write(settings.raw_docs_dir / secret, "Lockout tagout procedure.")
            mill = _boot(settings)
            watcher = CorpusWatcher(mill)
            watcher._boot()
            _poll(watcher)
            text = format_monitor_status(settings)
            self.assertNotIn(secret, text)
            self.assertIn("watch:", text)
            mill.close()

    def test_office_lockfile_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(root)
            _write(settings.raw_docs_dir / "keep.txt", "Lockout tagout procedure.")
            mill = _boot(settings)
            _write(settings.raw_docs_dir / "~$draft.docx", "lockfile")
            watcher = CorpusWatcher(mill)
            watcher._boot()
            _until_idle(watcher)
            store = open_store(settings)
            try:
                keys = [
                    row["source_key"]
                    for row in store.list_document_index()
                ]
            finally:
                store.close()
            self.assertNotIn("default:~$draft.docx", keys)
            mill.close()

    def test_slow_write_poll_longer_than_settle_and_sibling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(
                root,
                watch_poll_interval_s=5.0,
                watch_settle_s=2.0,
                watch_batch_max_wait_s=0.0,
            )
            _write(settings.raw_docs_dir / "keep.txt", "Lockout tagout procedure.")
            mill = _boot(settings)
            clock = _Clock()
            watcher = CorpusWatcher(mill, clock=clock, sleeper=lambda _s: None)
            watcher._boot()
            _poll(watcher, clock)
            ready = settings.raw_docs_dir / "ready.txt"
            copying = settings.raw_docs_dir / "copy.txt"
            _write(ready, "Settled sibling lockout note.")
            copying.write_text("partial copy", encoding="utf-8")
            _poll(watcher, clock)
            store = open_store(settings)
            try:
                self.assertIsNone(store.document_row("default:copy.txt"))
                self.assertIsNone(store.document_row("default:ready.txt"))
            finally:
                store.close()
            with copying.open("a", encoding="utf-8") as handle:
                handle.write(" still writing lockout")
            clock.advance(2.0)
            watcher.cycle()
            store = open_store(settings)
            try:
                row = store.document_row("default:ready.txt")
                self.assertIsNotNone(row)
                self.assertEqual(row["status"], "ok")
                self.assertIsNone(store.document_row("default:copy.txt"))
            finally:
                store.close()
            with copying.open("a", encoding="utf-8") as handle:
                handle.write(" more lockout")
            clock.advance(2.0)
            watcher.cycle()
            store = open_store(settings)
            try:
                self.assertIsNone(store.document_row("default:copy.txt"))
            finally:
                store.close()
            clock.advance(2.0)
            _until_idle(watcher, clock=clock)
            store = open_store(settings)
            try:
                row = store.document_row("default:copy.txt")
                self.assertIsNotNone(row)
                self.assertEqual(row["status"], "ok")
            finally:
                store.close()
            mill.close()

    def test_burst_over_max_ops_and_conflicting_ops_coalesce(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(
                root,
                watch_batch_max_wait_s=5.0,
                watch_batch_max_ops=4,
            )
            _write(settings.raw_docs_dir / "keep.txt", "Lockout tagout procedure.")
            mill = _boot(settings)
            clock = _Clock()
            watcher = CorpusWatcher(mill, clock=clock, sleeper=lambda _s: None)
            watcher._boot()
            _poll(watcher, clock)
            for index in range(10):
                _write(
                    settings.raw_docs_dir / f"burst-{index}.txt",
                    f"Burst document {index} lockout.",
                )
            _poll(watcher, clock)
            self.assertGreaterEqual(len(watcher._queued), 4)
            clock.advance(5.0)
            watcher.cycle()
            self.assertTrue(watcher._queued)
            clock.advance(5.0)
            _until_idle(watcher, clock=clock)
            store = open_store(settings)
            try:
                for index in range(10):
                    row = store.document_row(f"default:burst-{index}.txt")
                    self.assertIsNotNone(row)
                    self.assertEqual(row["status"], "ok")
            finally:
                store.close()
            target = settings.raw_docs_dir / "flip.txt"
            _write(target, "Flip lockout note.")
            _poll(watcher, clock)
            clock.advance(5.0)
            watcher.cycle()
            target.write_text("Flip lockout note edited.", encoding="utf-8")
            _poll(watcher, clock)
            target.unlink()
            _poll(watcher, clock)
            kinds = [op.kind for op in watcher._queued if op.source_key == "default:flip.txt"]
            self.assertEqual(kinds, ["remove"])
            clock.advance(5.0)
            _until_idle(watcher, clock=clock)
            store = open_store(settings)
            try:
                self.assertIsNone(store.document_row("default:flip.txt"))
            finally:
                store.close()
            mill.close()

    def test_healthy_root_ingests_while_share_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw = base / "raw"
            share = base / "share"
            raw.mkdir()
            share.mkdir()
            settings = replace(
                _watch_settings(base, watch_batch_max_wait_s=5.0),
                corpus_roots=f"default={raw},share={share}",
            )
            _write(raw / "local.txt", "Local lockout procedure.")
            _write(share / "remote.txt", "Remote energy isolation.")
            mill = _boot(settings)
            clock = _Clock()
            watcher = CorpusWatcher(mill, clock=clock, sleeper=lambda _s: None)
            watcher._boot()
            _until_idle(watcher, clock=clock)
            _write(raw / "later.txt", "Later local lockout note.")
            _write(share / "share-later.txt", "Later remote note.")
            _poll(watcher, clock)
            hidden = base / "share-offline"
            share.rename(hidden)
            clock.advance(5.0)
            watcher.cycle()
            store = open_store(settings)
            try:
                row = store.document_row("default:later.txt")
                self.assertIsNotNone(row)
                self.assertEqual(row["status"], "ok")
                remote = store.document_row("share:remote.txt")
                self.assertIsNotNone(remote)
                self.assertEqual(remote["status"], "ok")
                self.assertIsNone(store.document_row("share:share-later.txt"))
            finally:
                store.close()
            hidden.rename(share)
            clock.advance(watcher._roots["share"].backoff_s)
            _until_idle(watcher, cycles=12, clock=clock)
            mill.close()

    def test_changed_identity_empty_mount_and_mass_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw = base / "raw"
            share = base / "share"
            raw.mkdir()
            share.mkdir()
            settings = replace(
                _watch_settings(base),
                corpus_roots=f"default={raw},share={share}",
            )
            for name in ("a.txt", "b.txt", "c.txt"):
                _write(raw / name, f"Document {name} lockout.")
            _write(share / "remote.txt", "Remote energy isolation.")
            mill = _boot(settings)
            clock = _Clock()
            watcher = CorpusWatcher(mill, clock=clock, sleeper=lambda _s: None)
            watcher._boot()
            _until_idle(watcher, clock=clock)
            share.rename(share.with_name("share-old"))
            share.mkdir()
            _poll(watcher, clock)
            self.assertEqual(watcher._roots["share"].uncertainty, "changed_identity")
            store = open_store(settings)
            try:
                row = store.document_row("share:remote.txt")
                self.assertIsNotNone(row)
                self.assertEqual(row["status"], "ok")
            finally:
                store.close()
            share.rmdir()
            share.with_name("share-old").rename(share)
            clock.advance(watcher._roots["share"].backoff_s or 0.1)
            _until_idle(watcher, cycles=12, clock=clock)
            (share / "remote.txt").unlink()
            with patch("os.path.ismount", side_effect=lambda path: Path(path) == share):
                _poll(watcher, clock)
                self.assertEqual(watcher._roots["share"].uncertainty, "empty_mount")
            store = open_store(settings)
            try:
                row = store.document_row("share:remote.txt")
                self.assertIsNotNone(row)
            finally:
                store.close()
            (raw / "a.txt").unlink()
            (raw / "b.txt").unlink()
            _poll(watcher, clock)
            store = open_store(settings)
            try:
                self.assertIsNotNone(store.document_row("default:a.txt"))
                self.assertIsNotNone(store.document_row("default:b.txt"))
                self.assertIsNotNone(store.document_row("default:c.txt"))
            finally:
                store.close()
            mill.close()

    def test_writer_lock_backoff_does_not_busy_spin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(root)
            _write(settings.raw_docs_dir / "keep.txt", "Lockout tagout procedure.")
            mill = _boot(settings)
            store = open_store(settings)
            try:
                corpus_root = corpus_dir(settings.lance_dir, store.corpus_id)
            finally:
                store.close()
            _write(settings.raw_docs_dir / "late.txt", "Late lockout note.")
            ctx = multiprocessing.get_context("spawn")
            ready = ctx.Event()
            release = ctx.Event()
            holder = ctx.Process(
                target=_hold_lock, args=(str(corpus_root), ready, release)
            )
            holder.start()
            slept: list[float] = []
            clock = _Clock()

            def sleeper(seconds: float) -> None:
                slept.append(float(seconds))
                clock.advance(seconds)

            try:
                self.assertTrue(ready.wait(10))
                watcher = CorpusWatcher(mill, clock=clock, sleeper=sleeper)
                watcher._boot()
                watcher.cycle()
                self.assertTrue(watcher._queued)
                self.assertGreater(watcher._flush_retry_at, clock.now)
                watcher._sleep_until_next()
                self.assertTrue(slept)
                self.assertGreater(sum(slept), 0.0)
            finally:
                release.set()
                holder.join(10)
            mill.close()

    def test_stale_watch_status_dead_pid_is_idle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(root)
            _write(settings.raw_docs_dir / "keep.txt", "Lockout tagout procedure.")
            mill = _boot(settings)
            mill.close()
            path = watch_status_path(settings)
            path.write_text(
                json_status(running=True, pid=2_147_483_646),
                encoding="utf-8",
            )
            snapshot = read_watch_status(settings)
            self.assertFalse(snapshot["running"])
            self.assertEqual(snapshot["pid"], 0)

    def test_inotify_hints_local_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            hints = _InotifyHints()
            hints.start({"default": raw})
            try:
                if hints.available():
                    _write(raw / "hint.txt", "Hint lockout note.")
                    hinted = set()
                    for _ in range(20):
                        hinted |= hints.drain()
                        if hinted:
                            break
                        time.sleep(0.05)
                    self.assertTrue(hinted)
            finally:
                hints.close()
            blocked = _InotifyHints()
            with patch("grain.watch._is_local_filesystem", return_value=False):
                blocked.start({"default": raw})
            self.assertFalse(blocked.available())
            blocked.close()

    def test_staging_temp_names_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _watch_settings(root)
            _write(settings.raw_docs_dir / "keep.txt", "Lockout tagout procedure.")
            mill = _boot(settings)
            _write(settings.raw_docs_dir / ".tmp-copy.txt", "temp")
            _write(settings.raw_docs_dir / ".ingest-123.pdf", "temp")
            _write(settings.raw_docs_dir / "copy.txt.part", "temp")
            _write(settings.raw_docs_dir / "~$draft.docx", "lockfile")
            watcher = CorpusWatcher(mill)
            watcher._boot()
            _until_idle(watcher)
            store = open_store(settings)
            try:
                keys = [row["source_key"] for row in store.list_document_index()]
            finally:
                store.close()
            self.assertNotIn("default:.tmp-copy.txt", keys)
            self.assertNotIn("default:.ingest-123.pdf", keys)
            self.assertNotIn("default:copy.txt.part", keys)
            self.assertNotIn("default:~$draft.docx", keys)
            mill.close()

    def test_watch_once_drains_batches_and_skips_offline_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw = base / "raw"
            share = base / "share"
            raw.mkdir()
            share.mkdir()
            settings = replace(
                _watch_settings(base, watch_batch_max_ops=2),
                corpus_roots=f"default={raw},share={share}",
            )
            _write(raw / "keep.txt", "Lockout tagout procedure.")
            _write(share / "remote.txt", "Remote energy isolation.")
            mill = _boot(settings)
            for index in range(5):
                _write(raw / f"once-{index}.txt", f"Once document {index} lockout.")
            hidden = base / "share-offline"
            share.rename(hidden)
            started = time.monotonic()
            mill.watch(once=True)
            self.assertLess(time.monotonic() - started, 8.0)
            store = open_store(settings)
            try:
                for index in range(5):
                    row = store.document_row(f"default:once-{index}.txt")
                    self.assertIsNotNone(row)
                    self.assertEqual(row["status"], "ok")
                remote = store.document_row("share:remote.txt")
                self.assertIsNotNone(remote)
            finally:
                store.close()
            mill.close()


def json_status(*, running: bool, pid: int) -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "running": running,
            "pid": pid,
            "updated_utc": "",
            "queued_ops": 0,
            "roots": {},
        }
    )


if __name__ == "__main__":
    unittest.main()
