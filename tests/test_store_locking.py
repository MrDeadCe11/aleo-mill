"""Checkpoint 3A: one writer lock per corpus."""

from __future__ import annotations

import multiprocessing
import tempfile
import threading
import unittest
from pathlib import Path

from grain.ingest import Ingestor
from grain.needles import apply_needles
from grain.store import CorpusError, open_store_for_write
from grain.store.corpus import corpus_dir
from grain.store.locking import WriterBusyError, corpus_writer_lock, writer_lock_path
from tests.test_store import _FakeEmbeddings, _settings


def _hold_lock(corpus_root: str, ready, release) -> None:
    with corpus_writer_lock(Path(corpus_root), wait=True):
        ready.set()
        release.wait(10)


class StoreLockingTests(unittest.TestCase):
    def test_writer_lock_file_is_owner_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            store = open_store_for_write(settings)
            root = corpus_dir(settings.lance_dir, store.corpus_id)
            store.close()
            with corpus_writer_lock(root):
                path = writer_lock_path(root)
                self.assertTrue(path.is_file())
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_second_writer_is_rejected_while_lock_is_held(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            (settings.raw_docs_dir / "note.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            root = corpus_dir(settings.lance_dir, store.corpus_id)
            store.close()
            ctx = multiprocessing.get_context("spawn")
            ready = ctx.Event()
            release = ctx.Event()
            holder = ctx.Process(
                target=_hold_lock, args=(str(root), ready, release)
            )
            holder.start()
            try:
                self.assertTrue(ready.wait(10))
                other = open_store_for_write(settings)
                try:
                    with self.assertRaises(CorpusError) as raised:
                        Ingestor(
                            settings, embeddings=_FakeEmbeddings(), store=other
                        ).run()
                    self.assertEqual(str(raised.exception), "corpus writer is busy")
                    from grain.needles import NeedleOverrides, load_overrides

                    before = load_overrides(settings)
                    with self.assertRaises(CorpusError):
                        apply_needles(
                            other,
                            settings,
                            overrides=NeedleOverrides(exclude={"lockout"}),
                        )
                    after = load_overrides(settings)
                    self.assertEqual(after.exclude, before.exclude)
                finally:
                    other.close()
            finally:
                release.set()
                holder.join(10)
                if holder.is_alive():
                    holder.terminate()
                    holder.join(5)
            self.assertEqual(holder.exitcode, 0)

    def test_same_thread_reentry_is_busy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            store = open_store_for_write(settings)
            root = corpus_dir(settings.lance_dir, store.corpus_id)
            store.close()
            with corpus_writer_lock(root):
                with self.assertRaises(WriterBusyError):
                    with corpus_writer_lock(root, wait=True):
                        pass

    def test_resolved_path_aliases_share_the_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            store = open_store_for_write(settings)
            root = corpus_dir(settings.lance_dir, store.corpus_id)
            store.close()
            alias = root.parent / "alias-root"
            alias.symlink_to(root)
            with corpus_writer_lock(root):
                with self.assertRaises(WriterBusyError):
                    with corpus_writer_lock(alias):
                        pass

    def test_other_thread_cannot_reuse_held_writer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            (settings.raw_docs_dir / "note.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            started = threading.Event()
            release = threading.Event()

            def holder() -> None:
                with store.hold_writer_lock():
                    started.set()
                    release.wait(5)

            thread = threading.Thread(target=holder)
            thread.start()
            try:
                self.assertTrue(started.wait(5))
                with self.assertRaises(CorpusError) as raised:
                    store.replace_needles([], [])
                self.assertEqual(str(raised.exception), "corpus writer is busy")
            finally:
                release.set()
                thread.join(5)
                store.close()

    def test_in_process_contention_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            store = open_store_for_write(settings)
            root = corpus_dir(settings.lance_dir, store.corpus_id)
            store.close()
            with corpus_writer_lock(root):
                with self.assertRaises(WriterBusyError):
                    with corpus_writer_lock(root):
                        pass


if __name__ == "__main__":
    unittest.main()
