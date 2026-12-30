"""Checkpoint 3B: recoverable incremental writes, reuse, and crash recovery."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from grain.changes import (
    CHANGE_REMOVE,
    CHANGE_RENAME,
    ChangeBatch,
    ChangeError,
    ChangeOp,
    batch_from_paths,
    batch_from_reconciliation,
    ingest_changes,
    plan_reconciliation,
)
from grain.ingest import Ingestor, StampMismatchError
from grain.readers.review import ReaderReview, save_review, set_file_review
from grain.store import (
    MANIFEST_STATUS_FAILED,
    MANIFEST_STATUS_SKIPPED,
    open_store,
    open_store_for_write,
)
from mill.runtime import Mill
from tests.test_store import _FakeEmbeddings, _settings


class _CountingEmbeddings(_FakeEmbeddings):
    def __init__(self) -> None:
        self.calls = 0
        self.texts = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.texts += len(texts)
        return super().embed_documents(texts)


def _active(settings) -> tuple[int, int, int]:
    store = open_store(settings)
    try:
        row = store._con.execute(
            "SELECT revision, spans_gen, spans_lance_version FROM active_state"
        ).fetchone()
        return int(row[0]), int(row[1]), int(row[2])
    finally:
        store.close()


def _snapshot(settings) -> dict:
    store = open_store(settings)
    try:
        docs = [
            (row["source_key"], row["sha256"], row["status"], row["chunk_count"])
            for row in store.list_document_index()
        ]
        spans = sorted(
            (
                str(row.get("id") or ""),
                str(row.get("text") or ""),
                str((row.get("metadata") or {}).get("source_key") or ""),
            )
            for row in store.iter_spans()
        )
        needles = store._con.execute(
            "SELECT key, span_id, source_key FROM needles ORDER BY key, span_id"
        ).fetchall()
        return {
            "active": _active(settings),
            "docs": sorted(docs),
            "spans": spans,
            "needles": needles,
            "count": store.count(),
        }
    finally:
        store.close()


class IncrementalStoreTests(unittest.TestCase):
    def test_unchanged_rename_root_move_and_edit_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), chunk_size=40, chunk_overlap=0)
            root = settings.raw_docs_dir
            root.mkdir()
            first = root / "alpha.txt"
            first.write_text(
                "Lockout alpha procedure. Torque flange to 45 Nm. OSHA 1910.147.",
                encoding="utf-8",
            )
            embeds = _CountingEmbeddings()
            reads: list[str] = []
            from grain.readers import read_mill_document

            def tracking_read(path, *args, **kwargs):
                reads.append(str(path))
                return read_mill_document(path, *args, **kwargs)

            store = open_store_for_write(settings)
            with patch("grain.ingest.read_mill_document", side_effect=tracking_read):
                Ingestor(settings, embeddings=embeds, store=store).run()
            self.assertTrue(reads)
            self.assertGreater(embeds.texts, 0)
            store.close()

            reads.clear()
            embeds.calls = embeds.texts = 0
            store = open_store_for_write(settings)
            with patch("grain.ingest.read_mill_document", side_effect=tracking_read):
                Ingestor(settings, embeddings=embeds, store=store).run()
            self.assertEqual(reads, [])
            self.assertEqual(embeds.texts, 0)
            store.close()

            renamed = root / "renamed.txt"
            first.replace(renamed)
            reads.clear()
            embeds.calls = embeds.texts = 0
            store = open_store_for_write(settings)
            batch = ChangeBatch(
                corpus_id=store.corpus_id,
                root_id="default",
                ops=(
                    ChangeOp(
                        CHANGE_RENAME, "default:alpha.txt", "default:renamed.txt"
                    ),
                ),
            )
            with patch("grain.ingest.read_mill_document", side_effect=tracking_read):
                ingest_changes(
                    settings, batch, embeddings=embeds, store=store
                )
            self.assertEqual(reads, [])
            self.assertEqual(embeds.texts, 0)
            self.assertTrue(store.exact_search("renamed") or store.count() > 0)
            keys = {row["source_key"] for row in store.list_document_index()}
            self.assertEqual(keys, {"default:renamed.txt"})
            store.close()

            moved = Path(tmp) / "moved-raw"
            shutil.move(str(root), str(moved))
            moved_settings = replace(settings, raw_docs_dir=moved)
            from grain.store.corpus import open_corpus_store

            store = open_corpus_store(settings, require_roots=False, writable=True)
            store.relocate_root("default", moved)
            store.close()
            reads.clear()
            embeds.calls = embeds.texts = 0
            store = open_store_for_write(moved_settings)
            with patch("grain.ingest.read_mill_document", side_effect=tracking_read):
                Ingestor(moved_settings, embeddings=embeds, store=store).run()
            self.assertEqual(reads, [])
            self.assertEqual(embeds.texts, 0)
            store.close()

            target = moved / "renamed.txt"
            target.write_text(
                "Lockout alpha procedure. Torque flange to 60 Nm. OSHA 1910.147.",
                encoding="utf-8",
            )
            reads.clear()
            embeds.calls = embeds.texts = 0
            store = open_store_for_write(moved_settings)
            with patch("grain.ingest.read_mill_document", side_effect=tracking_read):
                Ingestor(moved_settings, embeddings=embeds, store=store).run()
            self.assertTrue(reads)
            self.assertGreater(embeds.texts, 0)
            store.close()

    def test_shifted_ordinals_reuse_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), chunk_size=80, chunk_overlap=0)
            settings.raw_docs_dir.mkdir()
            path = settings.raw_docs_dir / "shift.txt"
            path.write_text(
                "Alpha sentence one with extra words here.\n\n"
                "Bravo sentence two with extra words here.\n\n"
                "Charlie sentence three with extra words.",
                encoding="utf-8",
            )
            embeds = _CountingEmbeddings()
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=embeds, store=store).run()
            prior = {
                str(row.get("text") or ""): int(row.get("ordinal") or 0)
                for row in store.iter_spans()
            }
            store.close()
            path.write_text(
                "Prefix paragraph with extra words here.\n\n"
                "Alpha sentence one with extra words here.\n\n"
                "Bravo sentence two with extra words here.\n\n"
                "Charlie sentence three with extra words.",
                encoding="utf-8",
            )
            embeds.calls = embeds.texts = 0
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=embeds, store=store).run()
            current = {
                str(row.get("text") or ""): int(row.get("ordinal") or 0)
                for row in store.iter_spans()
            }
            added = set(current) - set(prior)
            self.assertTrue(added)
            self.assertEqual(embeds.texts, len(added))
            survivors = set(prior) & set(current)
            self.assertTrue(survivors)
            self.assertTrue(
                any(current[text] != prior[text] for text in survivors)
            )
            store.close()

    def test_model_change_requires_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            changed = replace(settings, embedding_model="other-embed")
            with self.assertRaises(StampMismatchError):
                open_store_for_write(changed)
            drifted = replace(settings, chunk_size=80)
            store = open_store_for_write(settings)
            with self.assertRaises(StampMismatchError):
                Ingestor(drifted, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()

    def test_crash_boundaries_match_clean_ingest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            live = settings.raw_docs_dir / "live.txt"
            live.write_text("Keep the mill dry and locked.", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            clean_settings = _settings(Path(tmp) / "clean")
            Path(tmp, "clean").mkdir()
            clean_settings.raw_docs_dir.mkdir()
            (clean_settings.raw_docs_dir / "live.txt").write_text(
                "Keep the mill dry and locked.", encoding="utf-8"
            )
            extra = clean_settings.raw_docs_dir / "added.txt"
            extra.write_text("New isolation note for bay 4.", encoding="utf-8")
            store = open_store_for_write(clean_settings)
            Ingestor(clean_settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            expected = _snapshot(clean_settings)

            def crash_after(label: str) -> None:
                work = Path(tmp) / label
                work.mkdir()
                crashed = _settings(work)
                crashed.raw_docs_dir.mkdir()
                (crashed.raw_docs_dir / "live.txt").write_text(
                    "Keep the mill dry and locked.", encoding="utf-8"
                )
                store = open_store_for_write(crashed)
                Ingestor(crashed, embeddings=_FakeEmbeddings(), store=store).run()
                store.close()
                (crashed.raw_docs_dir / "added.txt").write_text(
                    "New isolation note for bay 4.", encoding="utf-8"
                )
                before = _active(crashed)
                store = open_store_for_write(crashed)

                class Crash(BaseException):
                    pass

                if label == "before_lance":
                    # `pending_ops` is recorded at the first write, so crash
                    # between that marker and the first Lance mutation.
                    with patch(
                        "grain.store.corpus.add_span_rows",
                        side_effect=Crash("crash before lance"),
                    ):
                        with self.assertRaises(Crash):
                            Ingestor(
                                crashed, embeddings=_FakeEmbeddings(), store=store
                            ).run()
                elif label == "after_lance":
                    real_finalize = store.finalize_ingest

                    def boom():
                        real_finalize()
                        raise Crash("crash after lance")

                    with patch.object(store, "finalize_ingest", side_effect=boom):
                        with self.assertRaises(Crash):
                            Ingestor(
                                crashed, embeddings=_FakeEmbeddings(), store=store
                            ).run()
                elif label == "before_commit":

                    class _BoomCon:
                        def __init__(self, con):
                            self._con = con

                        def execute(self, sql, params=()):
                            if str(sql).strip().upper() == "COMMIT" and self._con.in_transaction:
                                raise Crash("crash before commit")
                            return self._con.execute(sql, params)

                        def __getattr__(self, name):
                            return getattr(self._con, name)

                    store._con = _BoomCon(store._con)
                    with self.assertRaises(Crash):
                        Ingestor(
                            crashed, embeddings=_FakeEmbeddings(), store=store
                        ).run()
                store.close()
                pending = open_store(crashed)
                try:
                    row = pending._con.execute(
                        "SELECT count(*) FROM pending_ops"
                    ).fetchone()
                    self.assertEqual(int(row[0]), 1)
                finally:
                    pending.close()
                reader = open_store(crashed)
                try:
                    self.assertGreater(reader.count(), 0)
                    self.assertEqual(_active(crashed), before)
                finally:
                    reader.close()
                store = open_store_for_write(crashed)
                Ingestor(crashed, embeddings=_FakeEmbeddings(), store=store).run()
                store.close()
                recovered = _snapshot(crashed)
                self.assertEqual(recovered["docs"], expected["docs"])
                self.assertEqual(recovered["count"], expected["count"])
                self.assertEqual(
                    [text for _id, text, _key in recovered["spans"]],
                    [text for _id, text, _key in expected["spans"]],
                )

            crash_after("before_lance")
            crash_after("after_lance")
            crash_after("before_commit")

            work = Path(tmp) / "after_commit"
            work.mkdir()
            crashed = _settings(work)
            crashed.raw_docs_dir.mkdir()
            (crashed.raw_docs_dir / "live.txt").write_text(
                "Keep the mill dry and locked.", encoding="utf-8"
            )
            store = open_store_for_write(crashed)
            Ingestor(crashed, embeddings=_FakeEmbeddings(), store=store).run()
            (crashed.raw_docs_dir / "added.txt").write_text(
                "New isolation note for bay 4.", encoding="utf-8"
            )
            Ingestor(crashed, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            after = _snapshot(crashed)
            self.assertEqual(after["docs"], expected["docs"])
            self.assertEqual(after["count"], expected["count"])

    def test_incremental_fsync_precedes_sqlite_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Revised lockout tagout procedure.", encoding="utf-8"
            )
            events: list[tuple[str, str]] = []
            real_fsync = os.fsync

            def tracking_fsync(fd: int) -> None:
                try:
                    target = os.readlink(f"/proc/self/fd/{fd}")
                except OSError:
                    target = ""
                events.append(("fsync", target))
                return real_fsync(fd)

            store = open_store_for_write(settings)

            def trace(sql: str) -> None:
                if str(sql).strip().upper() == "COMMIT":
                    events.append(("commit", sql))

            store._con.set_trace_callback(trace)
            with patch("os.fsync", side_effect=tracking_fsync):
                Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            gen_marker = f"{os.sep}spans_g1{os.sep}"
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

    def test_failed_fsync_leaves_previous_revision_live(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            before = _active(settings)
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Revised lockout tagout procedure.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            with patch(
                "grain.store.corpus._fsync_lance",
                side_effect=OSError("disk"),
            ):
                with self.assertRaises(OSError):
                    Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            self.assertEqual(_active(settings), before)
            pending = open_store(settings)
            try:
                row = pending._con.execute("SELECT count(*) FROM pending_ops").fetchone()
                self.assertEqual(int(row[0]), 1)
                self.assertTrue(pending.exact_search("Lockout tagout procedure."))
                self.assertFalse(pending.exact_search("Revised lockout"))
            finally:
                pending.close()
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            self.assertGreater(_active(settings)[0], before[0])
            reader = open_store(settings)
            try:
                self.assertTrue(reader.exact_search("Revised lockout"))
            finally:
                reader.close()

    def test_reader_pins_committed_version_during_pending_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            before = store.count()
            store.close()
            reader = open_store(settings)
            writer = open_store_for_write(settings)
            try:
                with writer.ingest_session(settings, rebuild=False):
                    # Raw table writes bypass the store, which arms recovery.
                    writer._arm_write()
                    tbl = writer._open_table()
                    assert tbl is not None
                    dim = tbl.schema.field("vector").type.list_size
                    tbl.add(
                        [
                            {
                                "id": "pending-span",
                                "text": "unpublished span",
                                "source_key": "default:ghost.txt",
                                "page": 1,
                                "ordinal": 0,
                                "role": "body",
                                "headings": [],
                                "vector": [0.0] * dim,
                            }
                        ]
                    )
                    self.assertEqual(reader.count(), before)
                    self.assertFalse(reader.exact_search("unpublished span"))
            finally:
                writer.close()
                reader.close()

    def test_mill_full_scan_uses_incremental_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            mill.ingest()
            gen = _active(settings)[1]
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Revised lockout tagout procedure.", encoding="utf-8"
            )
            mill.ingest()
            self.assertEqual(_active(settings)[1], gen)
            self.assertTrue(mill.store.exact_search("Revised lockout"))

    def test_confirmed_remove_and_duplicate_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            root = settings.raw_docs_dir
            root.mkdir()
            text = "Original clause: torque flange to 45 Nm."
            (root / "a.txt").write_text(text, encoding="utf-8")
            (root / "z.txt").write_text(text, encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            canonical = next(
                row["source_key"]
                for row in store.list_document_index()
                if row["status"] == "ok"
            )
            copy = next(
                row["source_key"]
                for row in store.list_document_index()
                if row["status"] == "duplicate"
            )
            Path(root / Path(canonical.split(":", 1)[1])).unlink()
            ingest_changes(
                settings,
                ChangeBatch(
                    corpus_id=store.corpus_id,
                    root_id="default",
                    ops=(ChangeOp(CHANGE_REMOVE, canonical),),
                ),
                embeddings=_FakeEmbeddings(),
                store=store,
            )
            promoted = store.document_row(copy)
            assert promoted is not None
            self.assertEqual(promoted["status"], "ok")
            store.close()

    def test_rename_rekeys_span_ids_and_needles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            root = settings.raw_docs_dir
            root.mkdir()
            path = root / "alpha.txt"
            path.write_text(
                "Lockout alpha procedure. OSHA 1910.147.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            old_ids = {str(row.get("id") or "") for row in store.iter_spans()}
            old_needles = store._con.execute(
                "SELECT span_id, source_key FROM needles"
            ).fetchall()
            store.close()
            renamed = root / "renamed.txt"
            path.replace(renamed)
            store = open_store_for_write(settings)
            ingest_changes(
                settings,
                ChangeBatch(
                    corpus_id=store.corpus_id,
                    root_id="default",
                    ops=(
                        ChangeOp(
                            CHANGE_RENAME, "default:alpha.txt", "default:renamed.txt"
                        ),
                    ),
                ),
                embeddings=_FakeEmbeddings(),
                store=store,
            )
            new_ids = {str(row.get("id") or "") for row in store.iter_spans()}
            self.assertTrue(new_ids)
            self.assertTrue(old_ids.isdisjoint(new_ids))
            keys = {row["source_key"] for row in store.list_document_index()}
            self.assertEqual(keys, {"default:renamed.txt"})
            new_needles = store._con.execute(
                "SELECT span_id, source_key FROM needles"
            ).fetchall()
            self.assertTrue(old_needles)
            self.assertTrue(new_needles)
            self.assertTrue(all(row[1] == "default:renamed.txt" for row in new_needles))
            self.assertTrue({row[0] for row in old_needles}.isdisjoint({row[0] for row in new_needles}))
            store.close()

    def test_first_write_crash_does_not_brick_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            with patch(
                "grain.store.corpus._fsync_lance",
                side_effect=OSError("disk"),
            ):
                with self.assertRaises(OSError):
                    Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            unpublished = store._open_head_table()
            self.assertIsNotNone(unpublished)
            store.close()
            reader = open_store(settings)
            try:
                self.assertEqual(reader.count(), 0)
                row = reader._con.execute("SELECT count(*) FROM pending_ops").fetchone()
                self.assertEqual(int(row[0]), 1)
                recorded = reader._con.execute(
                    "SELECT spans_lance_version FROM active_state WHERE one = 1"
                ).fetchone()
                self.assertEqual(int(recorded[0]), 0)
            finally:
                reader.close()
            before = _active(settings)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            after = _active(settings)
            self.assertGreater(after[0], before[0])
            reader = open_store(settings)
            try:
                self.assertGreater(reader.count(), 0)
                row = reader._con.execute("SELECT count(*) FROM pending_ops").fetchone()
                self.assertEqual(int(row[0]), 0)
            finally:
                reader.close()

    def test_recovery_fsyncs_before_commit_without_revision_bump(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Revised lockout tagout procedure.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            with patch(
                "grain.store.corpus._fsync_lance",
                side_effect=OSError("disk"),
            ):
                with self.assertRaises(OSError):
                    Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            before = _active(settings)
            events: list[str] = []
            real = __import__(
                "grain.store.corpus", fromlist=["_fsync_lance"]
            )._fsync_lance

            def tracking(path):
                events.append("fsync")
                return real(path)

            store = open_store_for_write(settings)

            def trace(sql: str) -> None:
                if str(sql).strip().upper() == "COMMIT":
                    events.append("commit")

            store._con.set_trace_callback(trace)
            reader = open_store(settings)
            try:
                self.assertTrue(reader.exact_search("Lockout tagout procedure."))
                with patch("grain.store.corpus._fsync_lance", side_effect=tracking):
                    store.purge_retired_generations()
                self.assertIn("fsync", events)
                self.assertIn("commit", events)
                self.assertLess(events.index("fsync"), events.index("commit"))
                after = _active(settings)
                self.assertEqual(after[0], before[0])
                self.assertGreater(after[2], before[2])
                row = reader._con.execute("SELECT count(*) FROM pending_ops").fetchone()
                self.assertEqual(int(row[0]), 0)
                self.assertTrue(reader.exact_search("Lockout tagout procedure."))
                self.assertFalse(reader.exact_search("Revised lockout"))
            finally:
                reader.close()
                store.close()

    def test_incremental_keeps_rollback_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            recorded = _active(settings)[2]
            (settings.raw_docs_dir / "doc.txt").write_text(
                "Revised lockout tagout procedure.", encoding="utf-8"
            )
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            table = store._open_head_table()
            assert table is not None
            versions = {int(item["version"]) for item in table.list_versions()}
            self.assertIn(recorded, versions)
            self.assertGreater(len(versions), 1)
            store.close()

    def test_unconfirmed_remove_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            path = settings.raw_docs_dir / "doc.txt"
            path.write_text("Lockout tagout procedure.", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            with self.assertRaises(ChangeError):
                ingest_changes(
                    settings,
                    ChangeBatch(
                        corpus_id=store.corpus_id,
                        root_id="default",
                        ops=(ChangeOp(CHANGE_REMOVE, "default:doc.txt"),),
                    ),
                    embeddings=_FakeEmbeddings(),
                    store=store,
                )
            self.assertGreater(store.count(), 0)
            store.close()

    def test_mill_picks_up_review_and_disk_rename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            root = settings.raw_docs_dir
            root.mkdir()
            path = root / "alpha.txt"
            path.write_text("Lockout alpha procedure.", encoding="utf-8")
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            mill.ingest()
            review = ReaderReview()
            set_file_review(
                review,
                path,
                tags=["skip_index"],
                raw_docs_dir=root,
            )
            save_review(review, settings)
            mill.ingest()
            entry = mill.store.get_manifest(str(path.resolve()))
            assert entry is not None
            self.assertEqual(entry.status, MANIFEST_STATUS_SKIPPED)
            self.assertEqual(mill.store.count(), 0)
            review = ReaderReview()
            save_review(review, settings)
            mill.ingest()
            self.assertGreater(mill.store.count(), 0)
            renamed = root / "renamed.txt"
            path.replace(renamed)
            mill.ingest()
            keys = {row["source_key"] for row in mill.store.list_document_index()}
            self.assertEqual(keys, {"default:renamed.txt"})
            recon = plan_reconciliation(settings, store=mill.store)
            batch = batch_from_reconciliation(settings, mill.store, recon)
            self.assertEqual(batch.ops, ())
            store = open_store(settings)
            try:
                batch_from_paths(settings, store, [renamed, renamed])
                with self.assertRaises(ChangeError):
                    batch_from_paths(settings, store, [root / "missing.txt"])
            finally:
                store.close()

    def test_remove_only_batch_keeps_surviving_documents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            root = settings.raw_docs_dir
            root.mkdir()
            keep = root / "keep.txt"
            drop = root / "drop.txt"
            keep.write_text("Keep the mill dry and locked.", encoding="utf-8")
            drop.write_text("Remove this isolation note.", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            drop.unlink()
            store = open_store_for_write(settings)
            ingest_changes(
                settings,
                ChangeBatch(
                    corpus_id=store.corpus_id,
                    root_id="default",
                    ops=(ChangeOp(CHANGE_REMOVE, "default:drop.txt"),),
                ),
                embeddings=_FakeEmbeddings(),
                store=store,
            )
            keys = {row["source_key"] for row in store.list_document_index()}
            self.assertEqual(keys, {"default:keep.txt"})
            self.assertTrue(store.exact_search("Keep the mill dry"))
            store.close()
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            mill.ingest()
            keep.unlink()
            mill.ingest()
            keys = {row["source_key"] for row in mill.store.list_document_index()}
            self.assertEqual(keys, set())

    def test_overwrite_rename_clears_destination_and_duplicate_of(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            root = settings.raw_docs_dir
            root.mkdir()
            src = root / "a.txt"
            dest = root / "m.txt"
            copy = root / "z.txt"
            src.write_text("Source lockout procedure. OSHA 1910.147.", encoding="utf-8")
            dest.write_text("Destination torque flange to 45 Nm.", encoding="utf-8")
            copy.write_text("Source lockout procedure. OSHA 1910.147.", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            dest_ids = {
                str(row.get("id") or "")
                for row in store.iter_spans()
                if str(row.get("source_key") or "") == "default:m.txt"
            }
            dest_needles = store._con.execute(
                "SELECT id FROM needles WHERE source_key = ?",
                ("default:m.txt",),
            ).fetchall()
            store.close()
            dest.write_bytes(src.read_bytes())
            src.unlink()
            store = open_store_for_write(settings)
            ingest_changes(
                settings,
                ChangeBatch(
                    corpus_id=store.corpus_id,
                    root_id="default",
                    ops=(ChangeOp(CHANGE_RENAME, "default:a.txt", "default:m.txt"),),
                ),
                embeddings=_FakeEmbeddings(),
                store=store,
            )
            keys = {row["source_key"] for row in store.list_document_index()}
            self.assertNotIn("default:a.txt", keys)
            self.assertIn("default:m.txt", keys)
            new_dest_ids = {
                str(row.get("id") or "")
                for row in store.iter_spans()
                if str(row.get("source_key") or "") == "default:m.txt"
            }
            self.assertTrue(dest_ids)
            self.assertTrue(new_dest_ids)
            self.assertTrue(dest_ids.isdisjoint(new_dest_ids))
            leftover = store._con.execute(
                "SELECT id FROM needles WHERE source_key = ?",
                ("default:m.txt",),
            ).fetchall()
            if dest_needles:
                self.assertTrue(
                    {row[0] for row in dest_needles}.isdisjoint({row[0] for row in leftover})
                )
            texts = [
                str(row.get("text") or "")
                for row in store.iter_spans()
                if str(row.get("source_key") or "") == "default:m.txt"
            ]
            self.assertTrue(any("Source lockout" in text for text in texts))
            self.assertFalse(any("Destination torque" in text for text in texts))
            dup = store.document_row("default:z.txt")
            assert dup is not None
            self.assertEqual(dup["status"], "duplicate")
            self.assertEqual(dup["duplicate_of"], "default:m.txt")
            store.close()

    def test_ingest_changes_does_not_close_caller_handle(self) -> None:
        from grain.store.corpus import open_corpus_store

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            path = settings.raw_docs_dir / "doc.txt"
            path.write_text("Lockout tagout procedure.", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            store.close()
            path.write_text("Revised lockout tagout procedure.", encoding="utf-8")
            reader = open_corpus_store(settings, require_roots=False)
            try:
                ingest_changes(
                    settings,
                    ChangeBatch(
                        corpus_id=reader.corpus_id,
                        root_id="default",
                        ops=(ChangeOp("edit", "default:doc.txt"),),
                    ),
                    embeddings=_FakeEmbeddings(),
                    store=reader,
                )
                self.assertTrue(reader.exact_search("Revised lockout"))
            finally:
                reader.close()

    def test_reconcile_skips_unchanged_failed_and_dedupes_edits(self) -> None:
        from grain.changes import CHANGE_EDIT

        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), ingest_max_file_bytes=32)
            settings.raw_docs_dir.mkdir()
            good = settings.raw_docs_dir / "good.txt"
            bad = settings.raw_docs_dir / "bad.txt"
            good.write_text("Lockout tagout procedure.", encoding="utf-8")
            bad.write_text(
                "This oversized isolation note exceeds the ingest cap.",
                encoding="utf-8",
            )
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            failed = store.get_manifest(str(bad.resolve()))
            assert failed is not None
            self.assertEqual(failed.status, MANIFEST_STATUS_FAILED)
            recon = plan_reconciliation(settings, store=store)
            batch = batch_from_reconciliation(settings, store, recon)
            self.assertEqual(batch.ops, ())
            good.write_text("Revised lockout tagout procedure.", encoding="utf-8")
            from grain.changes import ReconciliationPlan

            overlap = ReconciliationPlan(
                corpus_id=store.corpus_id,
                root_id="default",
                scanned=("default:good.txt", "default:bad.txt"),
                span_mismatches=("default:good.txt",),
                needle_mismatches=("default:good.txt",),
            )
            batch = batch_from_reconciliation(settings, store, overlap)
            edits = [op for op in batch.ops if op.kind == CHANGE_EDIT]
            self.assertEqual(len(edits), 1)
            self.assertEqual(edits[0].source_key, "default:good.txt")
            store.close()


if __name__ == "__main__":
    unittest.main()
