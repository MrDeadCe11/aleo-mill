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
from grain.ingest import (
    Ingestor,
    RebuildAbortedError,
    StampMismatchError,
    corpus_coverage_for,
    format_coverage,
)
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

    def test_rename_moves_review_and_suggestions(self) -> None:
        from grain.readers.review import (
            load_review,
            load_suggestions,
            save_suggestions,
            set_page_review,
        )

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            root = settings.raw_docs_dir
            root.mkdir()
            (root / "hidden.txt").write_text("Private lockout note.", encoding="utf-8")
            (root / "kept.txt").write_text("Bearing torque note.", encoding="utf-8")
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            mill.ingest()
            reader = mill.store.get_manifest("default:kept.txt").reader
            review = ReaderReview()
            set_file_review(
                review, root / "hidden.txt", prefer=reader, tags=["skip_index"],
                notes="private", raw_docs_dir=root,
            )
            set_page_review(review, root / "hidden.txt", 2, tags=["bad_ocr"], raw_docs_dir=root)
            set_file_review(review, root / "kept.txt", prefer=reader, tags=["ok"],
                            raw_docs_dir=root)
            save_review(review, settings)
            mill.ingest()
            # A stale decision at the destination must not drop skip_index.
            set_file_review(review, root / "moved.txt", tags=["layout_fail"], raw_docs_dir=root)
            set_page_review(review, root / "moved.txt", 5, tags=["ok"], raw_docs_dir=root)
            save_review(review, settings)
            expected = load_review(settings).files
            save_suggestions(
                settings,
                [
                    {"source": "hidden.txt", "reader_id": reader, "confidence": 0.8},
                    {"source": "moved.txt", "page": 3, "reader_id": reader},
                ],
            )

            (root / "hidden.txt").replace(root / "moved.txt")
            (root / "kept.txt").replace(root / "shifted.txt")
            for _ in range(2):
                self.assertEqual(mill.ingest(), 0)
                entry = mill.store.get_manifest("default:moved.txt")
                self.assertEqual(entry.status, MANIFEST_STATUS_SKIPPED)
                self.assertEqual(mill.store.ids_for_source("default:moved.txt"), [])
                kept = mill.store.get_manifest("default:shifted.txt")
                self.assertEqual((kept.status, kept.review_tags), ("ok", "ok"))
            merged = replace(
                expected["hidden.txt"],
                pages={**expected["hidden.txt"].pages, **expected["moved.txt"].pages},
            )
            self.assertEqual(
                load_review(settings).files,
                {"moved.txt": merged, "shifted.txt": expected["kept.txt"]},
            )
            suggestions = load_suggestions(settings)
            self.assertEqual(
                [key for key in suggestions if not key[0].startswith("/")],
                [("moved.txt", None)],
            )
            self.assertEqual(suggestions[("moved.txt", None)].confidence, 0.8)
            recon = plan_reconciliation(settings, store=mill.store)
            self.assertEqual(
                batch_from_reconciliation(settings, mill.store, recon).ops, ()
            )

    def test_rename_keeps_review_set_on_destination(self) -> None:
        from grain.readers.review import load_review

        for tag, status in (("skip_index", MANIFEST_STATUS_SKIPPED), ("bad_ocr", "ok")):
            with self.subTest(tag=tag), tempfile.TemporaryDirectory() as tmp:
                settings = _settings(Path(tmp))
                root = settings.raw_docs_dir
                root.mkdir()
                (root / "a.txt").write_text("Private lockout note.", encoding="utf-8")
                mill = Mill(settings)
                mill._embeddings = _FakeEmbeddings()
                review = ReaderReview()
                set_file_review(review, root / "a.txt", tags=["ok"], raw_docs_dir=root)
                save_review(review, settings)
                mill.ingest()
                (root / "a.txt").replace(root / "b.txt")
                set_file_review(review, root / "b.txt", tags=[tag], raw_docs_dir=root)
                save_review(review, settings)
                expected = load_review(settings).files["b.txt"]

                mill.ingest()
                entry = mill.store.get_manifest("default:b.txt")
                self.assertEqual((entry.status, entry.review_tags), (status, tag))
                self.assertEqual(
                    bool(mill.store.ids_for_source("default:b.txt")), status == "ok"
                )
                self.assertEqual(load_review(settings).files, {"b.txt": expected})
                recon = plan_reconciliation(settings, store=mill.store)
                self.assertEqual(
                    batch_from_reconciliation(settings, mill.store, recon).ops, ()
                )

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
            mill.ingest(allow_mass_delete=True)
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


class MoveAndDuplicateTests(unittest.TestCase):
    BODY = "Lockout alpha procedure. OSHA 1910.147."

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.settings = replace(_settings(Path(tmp.name)), readers=("pypdf",))
        self.root = self.settings.raw_docs_dir
        self.root.mkdir()
        self.mill = Mill(self.settings)
        self.mill._embeddings = _FakeEmbeddings()

    def _write(self, *names: str, body: str = BODY) -> None:
        for name in names:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")

    def _move(self, old: str, new: str) -> None:
        (self.root / new).parent.mkdir(parents=True, exist_ok=True)
        (self.root / old).replace(self.root / new)

    def _review(self, name: str, page: int | None = None, **fields) -> None:
        from grain.readers.review import load_review, set_page_review

        review = load_review(self.settings)
        if page is None:
            set_file_review(review, self.root / name, raw_docs_dir=self.root, **fields)
        else:
            set_page_review(
                review, self.root / name, page, raw_docs_dir=self.root, **fields
            )
        save_review(review, self.settings)

    def _reviews(self) -> dict:
        from grain.readers.review import load_review

        return load_review(self.settings).files

    def _entry(self, name: str):
        entry = self.mill.store.get_manifest(f"default:{name}")
        assert entry is not None
        return entry

    def _pending(self):
        recon = plan_reconciliation(self.settings, store=self.mill.store)
        return batch_from_reconciliation(self.settings, self.mill.store, recon).ops

    def test_page_only_destination_review_keeps_file_review(self) -> None:
        self._write("a.txt")
        self.mill.ingest()
        reader = self._entry("a.txt").reader
        self._review("a.txt", prefer=reader, tags=["ok"], notes="checked")
        self._review("a.txt", 2, tags=["bad_ocr"])
        self._review("a.txt", 3, tags=["ok"])
        self.mill.ingest()
        self._move("a.txt", "b.txt")
        self._review("b.txt", 3, tags=["layout_fail"])
        self.mill.ingest()
        merged = self._reviews()
        self.assertEqual(list(merged), ["b.txt"])
        entry = merged["b.txt"]
        self.assertEqual(
            (entry.prefer, entry.tags, entry.notes), (reader, ("ok",), "checked")
        )
        self.assertEqual(entry.pages[2].tags, ("bad_ocr",))
        self.assertEqual(entry.pages[3].tags, ("layout_fail",))
        self.assertEqual(self._entry("b.txt").review_tags, "ok")
        self.assertEqual(self._pending(), ())

    def test_folder_move_keeps_each_copy_review(self) -> None:
        self._write("old/one.txt", "old/two.txt")
        self._review("old/one.txt", tags=["skip_index"])
        self._review("old/two.txt", tags=["ok"])
        self.mill.ingest()
        self._move("old", "new")
        self.mill.ingest()
        self.assertEqual(self._entry("new/one.txt").status, MANIFEST_STATUS_SKIPPED)
        entry = self._entry("new/two.txt")
        self.assertEqual((entry.status, entry.review_tags), ("ok", "ok"))
        self.assertEqual(set(self._reviews()), {"new/one.txt", "new/two.txt"})

    def test_nested_move_pairs_repeated_filenames(self) -> None:
        self._write("old/a/manual.txt", "old/b/manual.txt")
        self._review("old/b/manual.txt", tags=["skip_index"])
        self.mill.ingest()
        self._move("old", "new")
        self.mill.ingest()
        self.assertEqual(self._entry("new/a/manual.txt").status, "ok")
        self.assertEqual(self._entry("new/b/manual.txt").status, MANIFEST_STATUS_SKIPPED)

    def test_ambiguous_move_hides_every_candidate(self) -> None:
        self._write("a.txt", "b.txt")
        self._review("a.txt", tags=["skip_index"])
        self.mill.ingest()
        self._move("a.txt", "c.txt")
        self._move("b.txt", "d.txt")
        self._review("d.txt", tags=["ok"], notes="kept note")
        self._review("d.txt", 2, tags=["bad_ocr"])
        self.mill.ingest()
        for name in ("c.txt", "d.txt"):
            self.assertEqual(self._entry(name).status, MANIFEST_STATUS_SKIPPED)
        self.assertEqual(self.mill.store.count(), 0)
        reviews = self._reviews()
        self.assertTrue(reviews["a.txt"].skip_index)
        self.assertEqual(reviews["c.txt"].tags, ("skip_index",))
        self.assertEqual(reviews["d.txt"].tags, ("ok", "skip_index"))
        self.assertEqual(reviews["d.txt"].notes, "kept note")
        self.assertEqual(reviews["d.txt"].pages[2].tags, ("bad_ocr",))
        self.assertEqual(self._pending(), ())

    def test_ambiguous_move_without_reviews_indexes_one_copy(self) -> None:
        self._write("a.txt", "b.txt", "x.txt")
        self.mill.ingest()
        (self.root / "x.txt").unlink()
        # Uneven counts first, then even counts with identical (empty) reviews.
        for moves in ((("a", "c"),), (("c", "d"), ("b", "e"))):
            for old, new in moves:
                self._move(f"{old}.txt", f"{new}.txt")
            self.mill.ingest()
            statuses = sorted(row["status"] for row in self.mill.store.list_document_index())
            self.assertEqual(statuses, ["duplicate", "ok"])
            self.assertEqual(self.mill.store.count(), 1)
            self.assertEqual(self._reviews(), {})

    def test_inherit_skip_is_limited_to_add_ops(self) -> None:
        self._write("a.txt")
        self.mill.ingest()
        for kind, new_key in (
            ("edit", ""),
            (CHANGE_REMOVE, ""),
            (CHANGE_RENAME, "default:b.txt"),
        ):
            with self.subTest(kind=kind), self.assertRaises(ChangeError):
                self.mill.ingest_changes(
                    ChangeBatch(
                        corpus_id=self.mill.store.corpus_id,
                        root_id="default",
                        ops=(ChangeOp(kind, "default:a.txt", new_key, inherit_skip=True),),
                    )
                )

    def test_skipping_canonical_promotes_duplicate(self) -> None:
        self._write("a.txt", "z.txt")
        self.mill.ingest()
        self._review("a.txt", tags=["skip_index"])
        self.mill.ingest()
        self.assertEqual(self._entry("a.txt").status, MANIFEST_STATUS_SKIPPED)
        self.assertEqual(self._entry("z.txt").status, "ok")
        self.assertEqual(self.mill.store.count(), 1)
        self.assertEqual(self._pending(), ())

    def test_skipping_renamed_canonical_promotes_duplicate(self) -> None:
        self._write("a.txt", "z.txt")
        self.mill.ingest()
        self._move("a.txt", "b.txt")
        self._review("b.txt", tags=["skip_index"])
        self.mill.ingest()
        self.assertEqual(self._entry("b.txt").status, MANIFEST_STATUS_SKIPPED)
        self.assertEqual(self._entry("z.txt").status, "ok")
        self.assertEqual(self._pending(), ())

    def test_failed_canonical_promotes_duplicate(self) -> None:
        from grain.readers import read_mill_document
        from grain.structure import active_sidecar_path

        self._write("a.txt", "z.txt")
        self.mill.ingest()
        active_sidecar_path(self.settings, self.root / "a.txt").unlink()

        def read(path, *args, **kwargs):
            if Path(path).name == "a.txt":
                raise ValueError("unreadable")
            return read_mill_document(path, *args, **kwargs)

        with patch("grain.ingest.read_mill_document", side_effect=read):
            self.mill.ingest(paths=[self.root / "a.txt"])
        self.assertEqual(self._entry("a.txt").status, MANIFEST_STATUS_FAILED)
        self.assertEqual(self._entry("z.txt").status, "ok")

    def test_promoted_duplicate_repoints_the_rest(self) -> None:
        self._write("a.txt", "b.txt", "c.txt")
        self.mill.ingest()
        canonical = next(
            name
            for name in ("a.txt", "b.txt", "c.txt")
            if self._entry(name).status == "ok"
        )
        rest = [name for name in ("a.txt", "b.txt", "c.txt") if name != canonical]
        edited, leftover = rest
        self._review(canonical, tags=["skip_index"])
        self._review(edited, tags=["ok"])
        self.mill.ingest()
        promoted = self._entry(edited)
        left = self._entry(leftover)
        self.assertEqual(promoted.status, "ok")
        self.assertEqual(
            (left.status, left.duplicate_of), ("duplicate", promoted.source)
        )
        self.assertEqual(self._pending(), ())

    def test_reused_targeted_ingestor_keeps_its_paths(self) -> None:
        self._write("a.txt", "z.txt")
        self.mill.ingest()
        self._review("a.txt", tags=["skip_index"])
        ingestor = Ingestor(
            self.settings,
            paths=[self.root / "a.txt"],
            embeddings=_FakeEmbeddings(),
            store=self.mill.store,
        )
        ingestor.run()
        self.assertEqual([Path(path).name for path in ingestor.paths], ["a.txt"])
        self.assertEqual(self._entry("z.txt").status, "ok")

    def test_unavailable_reader_on_promoted_pdf_rolls_back(self) -> None:
        from mill.models import ModelError
        from tests.helpers import synthetic_pdf

        synthetic_pdf(self.root / "a.pdf")
        shutil.copyfile(self.root / "a.pdf", self.root / "z.pdf")
        self.mill.ingest()
        before = _snapshot(self.settings)
        self._review("a.pdf", tags=["skip_index"])
        self._review("z.pdf", prefer="mineru")
        with self.assertRaises(ModelError):
            self.mill.ingest(paths=[self.root / "a.pdf"])
        after = _snapshot(self.settings)
        for field in ("docs", "spans", "needles"):
            self.assertEqual(after[field], before[field])

    def _rewrite(self, name: str, **fields) -> None:
        store = open_store_for_write(self.settings)
        try:
            with store.ingest_session(self.settings, rebuild=False):
                entry = store.get_manifest(f"default:{name}")
                if fields.get("status") == MANIFEST_STATUS_SKIPPED:
                    store.delete_ids(store.ids_for_source(entry.source))
                    store.delete_needles_for_source(entry.source)
                store.upsert_manifest(replace(entry, **fields))
        finally:
            store.close()

    def test_full_scan_repairs_existing_orphan(self) -> None:
        self._write("a.txt", "z.txt")
        self.mill.ingest()
        self._review("a.txt", tags=["skip_index"])
        self._rewrite(
            "a.txt", status=MANIFEST_STATUS_SKIPPED, chunk_count=0, review_tags="skip_index"
        )
        self.assertEqual([op.source_key for op in self._pending()], ["default:z.txt"])
        self.mill.ingest()
        self.assertEqual(self._entry("z.txt").status, "ok")
        self.assertEqual(self._pending(), ())

    def test_full_scan_repoints_dangling_duplicate(self) -> None:
        self._write("a.txt", "z.txt")
        self.mill.ingest()
        self._rewrite("z.txt", duplicate_of="default:gone.txt")
        self.assertEqual([op.source_key for op in self._pending()], ["default:z.txt"])
        self.mill.ingest()
        entry = self._entry("z.txt")
        self.assertEqual(
            (entry.status, entry.duplicate_of), ("duplicate", self._entry("a.txt").source)
        )
        self.assertEqual(self._pending(), ())

    def test_rename_with_page_preference_reuses_cache(self) -> None:
        from tests.helpers import synthetic_pdf

        synthetic_pdf(self.root / "a.pdf")
        self._review("a.pdf", 1, prefer="pypdf")
        self.mill.ingest()
        self.assertEqual(self._entry("a.pdf").status, "ok")
        self._move("a.pdf", "b.pdf")
        with (
            patch("grain.ingest.read_mill_document", side_effect=AssertionError("reread")),
            patch(
                "grain.compare.document_from_bakeoff_shadows",
                side_effect=AssertionError("reread"),
            ),
        ):
            self.assertEqual(self.mill.ingest(), 0)
        self.assertEqual(self._entry("b.pdf").status, "ok")


class IngestFailureTests(unittest.TestCase):
    OLD = "Lockout alpha procedure. OSHA 1910.147."
    NEW = "Revised bearing torque procedure. OSHA 1910.146."

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.settings = _settings(Path(tmp.name))
        self.root = self.settings.raw_docs_dir
        self.root.mkdir()
        self.mill = self._mill(self.settings)

    def _mill(self, settings) -> Mill:
        mill = Mill(settings)
        mill._embeddings = _FakeEmbeddings()
        return mill

    def _write(self, name: str, body: str) -> Path:
        path = self.root / name
        path.write_text(body, encoding="utf-8")
        return path

    def _entry(self, name: str):
        entry = self.mill.store.get_manifest(f"default:{name}")
        assert entry is not None
        return entry

    def _pending(self):
        recon = plan_reconciliation(self.settings, store=self.mill.store)
        return batch_from_reconciliation(self.settings, self.mill.store, recon).ops

    def _cache(self) -> dict[str, bytes]:
        from grain.store.corpus import parse_cache_dir

        cache = parse_cache_dir(self.settings.lance_dir, self.mill.store.corpus_id)
        return {path.name: path.read_bytes() for path in cache.glob("*.json")}

    def _fail_after_write(self):
        real = Ingestor._refresh_needles

        def boom(ingestor, chunks):
            real(ingestor, chunks)
            raise RuntimeError("embedder unavailable")

        return patch.object(Ingestor, "_refresh_needles", boom)

    def _fail_sidecar(self):
        return patch(
            "grain.ingest.write_active_sidecar", side_effect=OSError("cache unavailable")
        )

    def test_runtime_failure_keeps_prior_revision_and_retries(self) -> None:
        self._write("doc.txt", self.OLD)
        self.mill.ingest()
        entry = self._entry("doc.txt")
        before = _snapshot(self.settings)
        self.assertTrue(before["needles"])
        cache = self._cache()
        self.assertTrue(cache)
        self._write("doc.txt", self.NEW)
        # Batch size 1 forces the partial write into Lance before the failure.
        for failure, batch, error in (
            (self._fail_after_write, 2048, "upsert: embedder unavailable"),
            (self._fail_after_write, 1, "upsert: embedder unavailable"),
            (self._fail_sidecar, 1, "sidecar: cache unavailable"),
        ):
            with self.subTest(failure=failure.__name__, batch=batch):
                with failure(), patch("grain.store.lifecycle.REBUILD_BATCH_SIZE", batch):
                    self.assertEqual(self.mill.ingest(), 0)
                after = _snapshot(self.settings)
                self.assertEqual(self._entry("doc.txt"), replace(entry, error=error))
                coverage = corpus_coverage_for(self.settings, store=self.mill.store)
                self.assertEqual(coverage.stale, [(self.root / "doc.txt").resolve()])
                report = format_coverage(coverage)
                self.assertIn("kept the previous revision", report)
                self.assertIn(f"doc.txt: {error}", report)
                for field in ("docs", "spans", "needles", "count"):
                    self.assertEqual(after[field], before[field])
                self.assertEqual(self._cache(), cache)
                self.assertEqual(len(self._pending()), 1)
        self.assertGreater(self.mill.ingest(), 0)
        self.assertNotEqual(self._entry("doc.txt").sha256, entry.sha256)
        self.assertEqual(self._entry("doc.txt").error, "")
        coverage = corpus_coverage_for(self.settings, store=self.mill.store)
        self.assertEqual(coverage.stale, [])
        self.assertTrue(self.mill.store.exact_search("Revised bearing"))
        self.assertFalse(self.mill.store.exact_search("Lockout alpha"))
        self.assertEqual(self._pending(), ())

    def test_runtime_failure_on_new_file_is_retried(self) -> None:
        self._write("doc.txt", self.OLD)
        for failure, batch, prefix in (
            (self._fail_after_write, 1, "upsert:"),
            (self._fail_sidecar, 2048, "sidecar:"),
        ):
            with failure(), patch("grain.store.lifecycle.REBUILD_BATCH_SIZE", batch):
                self.assertEqual(self.mill.ingest(), 0)
            entry = self._entry("doc.txt")
            self.assertEqual(entry.status, MANIFEST_STATUS_FAILED)
            self.assertTrue(entry.error.startswith(prefix), entry.error)
            self.assertEqual(self.mill.store.count(), 0)
            self.assertEqual(len(self._pending()), 1)
        self.assertGreater(self.mill.ingest(), 0)
        self.assertEqual(self._entry("doc.txt").status, "ok")

    def test_runtime_failure_aborts_rebuild(self) -> None:
        self._write("a.txt", self.NEW)
        self._write("doc.txt", self.OLD)
        self.mill.ingest()
        before = _snapshot(self.settings)
        cache = self._cache()
        for failure, prefix in (
            (self._fail_only("doc.txt"), "upsert:"),
            (self._fail_sidecar(), "sidecar:"),
        ):
            with self.subTest(prefix=prefix):
                with failure, patch("grain.store.lifecycle.REBUILD_BATCH_SIZE", 1):
                    with self.assertRaisesRegex(RebuildAbortedError, prefix):
                        self.mill.ingest(rebuild=True)
                self.assertEqual(_snapshot(self.settings), before)
                self.assertEqual(self._cache().keys(), cache.keys())
                # The same handle still serves the live generation.
                self.assertEqual(self.mill.store.count(), before["count"])
                self.assertEqual(self._entry("doc.txt").status, "ok")
        self.assertGreater(self.mill.ingest(rebuild=True), 0)
        self.assertEqual(self._entry("doc.txt").status, "ok")
        self.assertEqual(_active(self.settings)[1], before["active"][1] + 1)

    def test_cli_reports_aborted_rebuild(self) -> None:
        from typer.testing import CliRunner

        from app.cli import app
        from grain.store.corpus import CorpusError

        self._write("doc.txt", self.OLD)
        self.mill.ingest()
        for patch_target, expected in (
            (self._fail_after_write(), ("rebuild aborted", "upsert: embedder unavailable")),
            (
                patch.object(
                    Ingestor,
                    "_refresh_needles",
                    side_effect=CorpusError("disk exhausted during rebuild"),
                ),
                ("disk exhausted during rebuild",),
            ),
        ):
            with self.subTest(expected=expected):
                with (
                    patch_target,
                    patch("app.cli.load_settings", return_value=self.settings),
                    patch("app.cli.open_mill", return_value=(self.mill, None)),
                ):
                    result = CliRunner().invoke(app, ["ingest", "--rebuild"])
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIsInstance(result.exception, SystemExit)
                for text in expected:
                    self.assertIn(text, result.output)

    def test_corpus_error_mid_rebuild_is_not_wrapped(self) -> None:
        from grain.store.corpus import CorpusError

        self._write("doc.txt", self.OLD)
        self.mill.ingest()
        before = _snapshot(self.settings)
        with patch.object(
            Ingestor,
            "_refresh_needles",
            side_effect=CorpusError("disk exhausted during rebuild"),
        ):
            with self.assertRaises(CorpusError) as raised:
                self.mill.ingest(rebuild=True)
        self.assertNotIsInstance(raised.exception, RebuildAbortedError)
        self.assertIn("disk exhausted", str(raised.exception))
        self.assertEqual(_snapshot(self.settings), before)

    def test_content_failure_does_not_abort_rebuild(self) -> None:
        from grain.readers import read_mill_document

        self._write("doc.txt", self.OLD)
        self._write("big.txt", self.NEW * 3)
        self._write("bad.txt", "Corrupt draft note.")
        self.mill.ingest()
        gen_before = _active(self.settings)[1]
        self.mill = self._mill(
            replace(self.settings, ingest_max_file_bytes=len(self.OLD))
        )

        def fail_bad(path, *args, **kwargs):
            if Path(path).name == "bad.txt":
                raise ValueError("unreadable draft")
            return read_mill_document(path, *args, **kwargs)

        with patch("grain.ingest.read_mill_document", side_effect=fail_bad):
            self.assertGreater(self.mill.ingest(rebuild=True), 0)
        self.assertEqual(_active(self.settings)[1], gen_before + 1)
        self.assertEqual(self._entry("doc.txt").status, "ok")
        self.assertEqual(self._entry("big.txt").status, MANIFEST_STATUS_FAILED)
        self.assertTrue(self._entry("big.txt").error.startswith("file too large:"))
        self.assertEqual(self._entry("bad.txt").status, MANIFEST_STATUS_FAILED)
        self.assertTrue(self._entry("bad.txt").error.startswith("read:"))

    def test_runtime_failure_keeps_duplicates_consistent(self) -> None:
        canonical = self._write("a.txt", self.OLD)
        self._write("z.txt", self.OLD)
        self.mill.ingest()
        self.assertEqual(self._entry("z.txt").status, "duplicate")
        canonical.write_text(self.NEW, encoding="utf-8")
        with self._fail_after_write():
            self.mill.ingest()
        self.assertEqual(self._entry("a.txt").status, "ok")
        self.assertEqual(self._entry("z.txt").status, "duplicate")
        canonical.unlink()
        with self._fail_after_write():
            self.mill.ingest()
        entry = self._entry("z.txt")
        self.assertEqual(entry.status, "duplicate")
        self.assertTrue(entry.error.startswith("upsert:"))
        self.mill.ingest()
        entry = self._entry("z.txt")
        self.assertEqual((entry.status, entry.error), ("ok", ""))

    def _fail_only(self, name: str):
        real = Ingestor._refresh_needles

        def boom(ingestor, chunks):
            if Path(chunks[0]["path"]).name == name:
                raise RuntimeError("embedder unavailable")
            return real(ingestor, chunks)

        return patch.object(Ingestor, "_refresh_needles", boom)

    def test_kept_revision_yields_to_matching_content(self) -> None:
        for targeted in (False, True):
            with self.subTest(targeted=targeted):
                other = self._write("a.txt", "Unrelated gasket inspection note.")
                kept = self._write("m.txt", self.OLD)
                copy = self._write("z.txt", self.OLD)
                self.mill.ingest()
                self.assertEqual(
                    self._entry("z.txt").duplicate_of, self._entry("m.txt").source
                )
                other.write_text(self.OLD, encoding="utf-8")
                kept.write_text(self.NEW, encoding="utf-8")
                if targeted:
                    self.mill.ingest(paths=[other])
                with self._fail_only("m.txt"):
                    self.mill.ingest(paths=[kept] if targeted else None)
                winner = self._entry("a.txt").source
                entry = self._entry("m.txt")
                self.assertEqual((entry.status, entry.duplicate_of), ("duplicate", winner))
                self.assertTrue(entry.error.startswith("upsert:"))
                self.assertEqual(self._entry("z.txt").duplicate_of, winner)
                self.assertEqual(self.mill.store.ids_for_source("default:m.txt"), [])
                self.assertEqual(self.mill.store.count(), 1)
                needles = _snapshot(self.settings)["needles"]
                self.assertEqual({row[2] for row in needles}, {"default:a.txt"})

                kept.write_text(self.OLD, encoding="utf-8")
                self.mill.ingest()
                entry = self._entry("m.txt")
                self.assertEqual(
                    (entry.status, entry.duplicate_of, entry.error),
                    ("duplicate", winner, ""),
                )
                self.assertEqual(self.mill.store.count(), 1)
                kept.unlink()
                copy.unlink()
                self.mill.ingest()
                other.unlink()
                self.mill.ingest()

    def test_stale_reason_is_one_short_line(self) -> None:
        path = self._write("doc.txt", self.OLD).resolve()
        self.mill.ingest()
        coverage = replace(
            corpus_coverage_for(self.settings, store=self.mill.store),
            stale=[path],
            stale_errors={path: "upsert: first\nsecond " + "x" * 400},
        )
        line = next(
            line for line in format_coverage(coverage).splitlines() if "upsert:" in line
        )
        self.assertIn("doc.txt: upsert: first second", line)
        self.assertTrue(line.endswith("..."))
        self.assertLess(len(line), len(str(path)) + 200)

    def test_kept_revision_ignores_deleted_outside_copy(self) -> None:
        other = self._write("a.txt", "Unrelated gasket inspection note.")
        kept = self._write("m.txt", self.OLD)
        self.mill.ingest()
        other.write_text(self.OLD, encoding="utf-8")
        kept.write_text(self.NEW, encoding="utf-8")
        self.mill.ingest(paths=[other])
        other.unlink()
        with self._fail_only("m.txt"):
            self.mill.ingest(paths=[kept])
        entry = self._entry("m.txt")
        self.assertEqual((entry.status, entry.duplicate_of), ("ok", ""))
        self.assertTrue(self.mill.store.ids_for_source("default:m.txt"))

    def test_size_cap_failure_is_retried_when_cap_allows(self) -> None:
        body = "This oversized isolation note exceeds the ingest cap."
        for raised in (len(body), 0):
            with self.subTest(cap=raised):
                name = f"big{raised}.txt"
                text = body + str(raised)
                self._write(name, text)
                self.settings = replace(self.settings, ingest_max_file_bytes=16)
                self.mill = self._mill(self.settings)
                self.mill.ingest()
                self.assertTrue(self._entry(name).error.startswith("file too large:"))
                self.assertEqual(self._pending(), ())
                self.settings = replace(
                    self.settings, ingest_max_file_bytes=len(text) if raised else 0
                )
                self.mill = self._mill(self.settings)
                self.assertGreater(self.mill.ingest(), 0)
                self.assertEqual(self._entry(name).status, "ok")
                (self.root / name).unlink()
                self.mill.ingest(allow_mass_delete=True)


if __name__ == "__main__":
    unittest.main()
