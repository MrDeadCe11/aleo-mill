"""Checkpoint 3A: generation layout, staged rebuild, and reader reopen."""

from __future__ import annotations

import errno
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from grain.ingest import Ingestor
from grain.needles import apply_needles
from grain.store import CorpusError, open_store, open_store_for_write
from grain.store.corpus import (
    CorpusStore,
    corpus_dir,
    parse_cache_dir,
    spans_lance_dir,
    state_db_path,
)
from grain.store.lifecycle import ensure_generation, generation_root, spans_generation_dir
from tests.test_store import _FakeEmbeddings, _settings


def _write_docs(settings, count: int) -> None:
    settings.raw_docs_dir.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        path = settings.raw_docs_dir / f"doc{index:02d}.txt"
        path.write_text(
            f"Lockout tagout procedure {index} for OSHA 1910.147 isolation.",
            encoding="utf-8",
        )


def _active(settings) -> tuple[int, int, int]:
    store = open_store(settings)
    try:
        row = store._con.execute(
            "SELECT revision, spans_gen, spans_lance_version FROM active_state"
        ).fetchone()
        return int(row[0]), int(row[1]), int(row[2])
    finally:
        store.close()


def _lance_files(path: Path) -> dict[str, tuple[int, int]]:
    files: dict[str, tuple[int, int]] = {}
    if not path.exists():
        return files
    for child in path.rglob("*"):
        if child.is_file() and not child.is_symlink():
            stat = child.stat()
            files[str(child.relative_to(path))] = (stat.st_mtime_ns, stat.st_size)
    return files


class GenerationTests(unittest.TestCase):
    def test_new_corpus_uses_generation_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            store = open_store_for_write(settings)
            try:
                root = corpus_dir(settings.lance_dir, store.corpus_id)
                self.assertTrue((root / "generations" / "spans_g1" / "lance").is_dir())
                self.assertFalse((root / "lance").exists())
                self.assertEqual(store.path, spans_lance_dir(settings.lance_dir, store.corpus_id))
            finally:
                store.close()

    def test_rebuild_publishes_next_generation_and_reader_reopens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 3)
            writer = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=writer).run()
            writer.close()
            reader = open_store(settings)
            try:
                before = reader.count()
                self.assertGreater(before, 0)
                _rev, gen, _ver = _active(settings)
                self.assertEqual(gen, 1)
                rebuild = open_store_for_write(settings, rebuild=True)
                Ingestor(settings, embeddings=_FakeEmbeddings(), store=rebuild).run(
                    rebuild=True
                )
                rebuild.close()
                _rev2, gen2, ver2 = _active(settings)
                self.assertEqual(gen2, 2)
                self.assertGreater(ver2, 0)
                self.assertEqual(reader.count(), before)
                self.assertEqual(reader._spans_gen, 2)
                self.assertTrue(reader.lexical_search("lockout", k=3))
                self.assertTrue(
                    reader.vector_search(
                        _FakeEmbeddings().embed_query("lockout"),
                        k=3,
                        min_cosine=0.0,
                    )
                )
                live = spans_generation_dir(
                    corpus_dir(settings.lance_dir, reader.corpus_id), 2
                )
                self.assertEqual(reader.path, live)
                retired = generation_root(
                    corpus_dir(settings.lance_dir, reader.corpus_id), 1
                )
                self.assertTrue(retired.is_dir())
            finally:
                reader.close()

    def test_batched_rebuild_creates_bounded_lance_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 12)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            flushes: list[int] = []
            real_flush = CorpusStore._flush_rebuild_buffer

            def tracking_flush(self, *, force: bool = False) -> None:
                pending = len(self._rebuild_rows)
                real_flush(self, force=force)
                if pending and not self._rebuild_rows:
                    flushes.append(pending)

            store = open_store_for_write(settings, rebuild=True)
            with patch("grain.store.lifecycle.REBUILD_BATCH_SIZE", 2), patch.object(
                CorpusStore, "_flush_rebuild_buffer", tracking_flush
            ):
                Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                    rebuild=True
                )
            try:
                table = store._open_table()
                self.assertIsNotNone(table)
                assert table is not None
                self.assertGreaterEqual(store.count(), 12)
                self.assertGreaterEqual(len(flushes), 6)
                self.assertTrue(all(size >= 2 for size in flushes))
                self.assertTrue(store.lexical_search("lockout", k=3))
            finally:
                store.close()
            store = open_store_for_write(settings, rebuild=True)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(rebuild=True)
            try:
                table = store._open_table()
                self.assertIsNotNone(table)
                assert table is not None
                self.assertGreaterEqual(store.count(), 12)
                self.assertLess(int(table.version), store.count())
            finally:
                store.close()

    def test_empty_rebuild_publishes_empty_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            store = open_store_for_write(settings, rebuild=True)
            written = Ingestor(
                settings, embeddings=_FakeEmbeddings(), store=store
            ).run(rebuild=True)
            try:
                self.assertEqual(written, 0)
                self.assertEqual(store.count(), 0)
                _rev, gen, ver = _active(settings)
                self.assertEqual(gen, 2)
                self.assertEqual(ver, 0)
                self.assertTrue(
                    spans_generation_dir(
                        corpus_dir(settings.lance_dir, store.corpus_id), 2
                    ).is_dir()
                )
            finally:
                store.close()

    def test_read_only_search_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            writer = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=writer).run()
            writer.close()
            store = open_store(settings)
            try:
                table = store._open_table()
                self.assertIsNotNone(table)
                assert table is not None
                before_versions = len(table.list_versions())
                db = state_db_path(settings.lance_dir, store.corpus_id)
                before_db = db.read_bytes()
                wal = Path(str(db) + "-wal")
                before_wal = wal.read_bytes() if wal.exists() else b""
                hits = store.vector_search(
                    _FakeEmbeddings().embed_query("lockout"),
                    k=3,
                    min_cosine=0.0,
                )
                self.assertTrue(hits)
                self.assertTrue(store.lexical_search("lockout", k=3))
                store.checkout_latest()
                table = store._open_table()
                assert table is not None
                self.assertEqual(len(table.list_versions()), before_versions)
                self.assertEqual(db.read_bytes(), before_db)
                after_wal = wal.read_bytes() if wal.exists() else b""
                self.assertEqual(after_wal, before_wal)
            finally:
                store.close()

    def test_missing_fts_does_not_build_index_on_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            writer = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=writer).run()
            table = writer._open_head_table()
            assert table is not None
            for index in table.list_indices():
                table.drop_index(index.name)
            writer._con.execute(
                "UPDATE active_state SET spans_lance_version = ? WHERE one = 1",
                (int(table.version),),
            )
            writer.close()
            store = open_store(settings)
            try:
                with self.assertWarns(RuntimeWarning):
                    self.assertEqual(store.lexical_search("lockout", k=3), [])
                table = store._open_table()
                assert table is not None
                self.assertEqual(list(table.list_indices()), [])
            finally:
                store.close()

    def test_apply_needles_leaves_lance_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 2)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            before = _lance_files(store.path)
            table = store._open_table()
            assert table is not None
            version = int(table.version)
            stats = apply_needles(store, settings)
            self.assertGreater(stats["needles_written"], 0)
            table = store._open_table()
            assert table is not None
            self.assertEqual(int(table.version), version)
            self.assertEqual(_lance_files(store.path), before)
            store.close()

    def test_rebuild_fsyncs_new_generation_before_sqlite_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 2)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            events: list[tuple[str, str]] = []
            real_fsync = os.fsync

            def tracking_fsync(fd: int) -> None:
                try:
                    target = os.readlink(f"/proc/self/fd/{fd}")
                except OSError:
                    target = ""
                events.append(("fsync", target))
                return real_fsync(fd)

            store = open_store_for_write(settings, rebuild=True)

            def trace(sql: str) -> None:
                if str(sql).strip().upper() == "COMMIT":
                    events.append(("commit", sql))

            store._con.set_trace_callback(trace)
            with patch("os.fsync", side_effect=tracking_fsync):
                Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                    rebuild=True
                )
            store.close()
            gen_marker = f"{os.sep}spans_g2{os.sep}"
            fsync_at = [
                index
                for index, (kind, target) in enumerate(events)
                if kind == "fsync" and gen_marker in target
            ]
            commit_at = [
                index for index, (kind, _target) in enumerate(events) if kind == "commit"
            ]
            self.assertTrue(fsync_at)
            self.assertTrue(commit_at)
            self.assertLess(max(fsync_at), commit_at[-1])
            synced = {
                target
                for index, (kind, target) in enumerate(events)
                if kind == "fsync" and index < commit_at[-1]
            }
            live = generation_root(
                corpus_dir(settings.lance_dir, store.corpus_id), 2
            )
            for child in [live, *live.rglob("*")]:
                if child.is_symlink():
                    continue
                self.assertIn(str(child), synced)

    def test_crash_before_commit_leaves_prior_generation_live(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            before = _active(settings)
            store = open_store_for_write(settings, rebuild=True)

            class _BoomCon:
                def __init__(self, con):
                    self._con = con

                def execute(self, sql, params=()):
                    if str(sql).strip().upper() == "COMMIT":
                        raise RuntimeError("injected crash")
                    return self._con.execute(sql, params)

                def __getattr__(self, name):
                    return getattr(self._con, name)

            store._con = _BoomCon(store._con)
            with self.assertRaises(RuntimeError):
                Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                    rebuild=True
                )
            store.close()
            after = _active(settings)
            self.assertEqual(after[1], before[1])
            reader = open_store(settings)
            try:
                self.assertGreater(reader.count(), 0)
                self.assertEqual(reader._spans_gen, before[1])
            finally:
                reader.close()

    def test_failed_fsync_aborts_rebuild_publication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            before = _active(settings)
            store = open_store_for_write(settings, rebuild=True)
            with patch(
                "grain.store.corpus.fsync_tree",
                side_effect=OSError("disk"),
            ):
                with self.assertRaises(OSError):
                    Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                        rebuild=True
                    )
            store.close()
            self.assertEqual(_active(settings)[1], before[1])
            reader = open_store(settings)
            try:
                self.assertGreater(reader.count(), 0)
            finally:
                reader.close()

    def test_disk_preflight_refuses_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            store = open_store_for_write(settings, rebuild=True)

            class _NoSpace:
                free = 0
                total = 1
                used = 1

            with patch("grain.store.lifecycle.shutil.disk_usage", return_value=_NoSpace()):
                with self.assertRaises(CorpusError) as raised:
                    Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                        rebuild=True
                    )
            self.assertIn("disk", str(raised.exception))
            store.close()
            self.assertEqual(_active(settings)[1], 1)

    def test_rebuild_buffer_honors_delete_refresh_and_iter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            path = settings.raw_docs_dir / "note.txt"
            path.write_text("Lockout tagout procedure.", encoding="utf-8")
            store = open_store_for_write(settings, rebuild=True)
            chunk = {
                "id": "span-1",
                "chunk": "Lockout tagout procedure.",
                "path": str(path.resolve()),
                "page_number": 1,
                "ordinal": 0,
                "role": "body",
                "headings": ["One"],
            }
            vector = _FakeEmbeddings().embed_query("lockout")
            try:
                with store.ingest_session(settings, rebuild=True):
                    store.rebuild()
                    with patch("grain.store.lifecycle.REBUILD_BATCH_SIZE", 1):
                        store.upsert([chunk, {**chunk, "chunk": "dup"}], [vector, vector])
                        store.upsert([{**chunk, "chunk": "Updated lockout text."}], [vector])
                    self.assertEqual(store.count(), 1)
                    rows = list(store.iter_spans())
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0]["text"], "Updated lockout text.")
                    found = store.refresh_span_metadata(
                        [{**chunk, "role": "note", "headings": ["Two"]}]
                    )
                    self.assertEqual(found, {"span-1"})
                    refreshed = list(store.iter_spans())
                    self.assertEqual(refreshed[0]["role"], "note")
                    self.assertEqual(list(refreshed[0]["headings"]), ["Two"])
                    store.delete_ids(["span-1"])
                    self.assertEqual(store.count(), 0)
                    self.assertEqual(list(store.iter_spans()), [])
                    store.upsert([chunk], [vector])
                    store.delete_source(str(path.resolve()))
                    self.assertEqual(store.count(), 0)
                    raise RuntimeError("abort publication")
            except RuntimeError:
                pass
            finally:
                store.close()

    def test_failed_rebuild_keeps_live_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            cache = parse_cache_dir(settings.lance_dir, store.corpus_id)
            before = sorted(path.name for path in cache.glob("*.json"))
            store.close()
            self.assertTrue(before)
            store = open_store_for_write(settings, rebuild=True)
            with patch(
                "grain.store.corpus.fsync_tree",
                side_effect=OSError("disk"),
            ):
                with self.assertRaises(OSError):
                    Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                        rebuild=True
                    )
            store.close()
            after = sorted(path.name for path in cache.glob("*.json"))
            self.assertEqual(after, before)
            self.assertEqual(_active(settings)[1], 1)

    def test_rebuild_rereads_instead_of_reusing_parse_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            cache = parse_cache_dir(settings.lance_dir, store.corpus_id)
            import hashlib

            digest = hashlib.sha256(
                (settings.raw_docs_dir / "doc00.txt").read_bytes()
            ).hexdigest()
            stale = cache / f"{digest}-pypdf-deadbeef.json"
            stale.write_text("{}", encoding="utf-8")
            store.close()
            reads: list[str] = []
            from grain.readers import read_mill_document

            def tracking_read(path, *args, **kwargs):
                reads.append(str(path))
                return read_mill_document(path, *args, **kwargs)

            store = open_store_for_write(settings, rebuild=True)
            with patch("grain.ingest.read_mill_document", side_effect=tracking_read):
                Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                    rebuild=True
                )
            store.close()
            self.assertTrue(reads)
            self.assertFalse(stale.exists())

    def test_uncommitted_rebuild_keeps_sidecars_on_delete_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            cache = parse_cache_dir(settings.lance_dir, store.corpus_id)
            before = sorted(path.name for path in cache.glob("*.json"))
            source = str((settings.raw_docs_dir / "doc00.txt").resolve())
            store.close()
            store = open_store_for_write(settings, rebuild=True)
            try:
                with store.ingest_session(settings, rebuild=True):
                    store.rebuild()
                    store.delete_source(source)
                    raise RuntimeError("abort publication")
            except RuntimeError:
                pass
            finally:
                store.close()
            after = sorted(path.name for path in cache.glob("*.json"))
            self.assertEqual(after, before)
            self.assertEqual(_active(settings)[1], 1)

    def test_staging_failure_leaves_prior_generation_live(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            store = open_store_for_write(settings, rebuild=True)
            with patch.object(
                CorpusStore,
                "_flush_rebuild_buffer",
                side_effect=RuntimeError("stage"),
            ):
                with self.assertRaises(RuntimeError):
                    Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                        rebuild=True
                    )
            store.close()
            self.assertEqual(_active(settings)[1], 1)
            reader = open_store(settings)
            try:
                self.assertGreater(reader.count(), 0)
            finally:
                reader.close()
            root = corpus_dir(settings.lance_dir, reader.corpus_id)
            self.assertFalse(generation_root(root, 2).exists())

    def test_enospc_during_rebuild_write_aborts_publication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            real_connect = CorpusStore._connect

            def exhausting_connect(self):
                db = real_connect(self)
                if self._rebuild:
                    def boom(*_args, **_kwargs):
                        raise OSError(errno.ENOSPC, "No space left on device")

                    db.create_table = boom  # type: ignore[method-assign]
                return db

            store = open_store_for_write(settings, rebuild=True)
            with patch.object(CorpusStore, "_connect", exhausting_connect):
                with self.assertRaises(CorpusError) as raised:
                    Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                        rebuild=True
                    )
            self.assertIn("disk", str(raised.exception))
            store.close()
            self.assertEqual(_active(settings)[1], 1)

    def test_crash_after_commit_keeps_new_generation_live(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            store = open_store_for_write(settings, rebuild=True)
            with patch(
                "grain.store.corpus.mark_retired",
                side_effect=RuntimeError("after commit"),
            ):
                with self.assertRaises(RuntimeError):
                    Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                        rebuild=True
                    )
            store.close()
            self.assertEqual(_active(settings)[1], 2)
            reader = open_store(settings)
            try:
                self.assertGreater(reader.count(), 0)
                self.assertEqual(reader._spans_gen, 2)
            finally:
                reader.close()

    def test_abandoned_generation_is_swept_on_next_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            root = corpus_dir(settings.lance_dir, store.corpus_id)
            store.close()
            abandoned = ensure_generation(root, 99)
            self.assertTrue(abandoned.is_dir())
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            self.assertFalse(generation_root(root, 99).exists())
            self.assertEqual(_active(settings)[1], 1)

    def test_retired_generation_grace_and_purge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_docs(settings, 1)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            store = open_store_for_write(settings, rebuild=True)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(rebuild=True)
            root = corpus_dir(settings.lance_dir, store.corpus_id)
            store.close()
            retired = generation_root(root, 1)
            self.assertTrue(retired.is_dir())
            aged = time.time() - (11 * 60)
            os.utime(retired, (aged, aged), follow_symlinks=False)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            self.assertFalse(retired.exists())

            store = open_store_for_write(settings, rebuild=True)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(rebuild=True)
            store.close()
            previous = generation_root(root, 2)
            self.assertTrue(previous.is_dir())
            store = open_store_for_write(settings)
            try:
                removed = store.purge_retired_generations()
                self.assertIn(2, removed)
                self.assertFalse(previous.exists())
                self.assertTrue(generation_root(root, 3).is_dir())
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
