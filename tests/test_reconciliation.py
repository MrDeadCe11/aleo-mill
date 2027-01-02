"""Read-only reconciliation: independent stores, empty root, missing mount."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from grain.changes import ChangeError, plan_reconciliation
from grain.ingest import Ingestor
from grain.store import open_store, open_store_for_write
from grain.store.corpus import parse_cache_dir, state_db_path
from tests.test_store import _FakeEmbeddings, _settings


def _ingest(settings):
    store = open_store_for_write(settings)
    Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
    return store


class ReconciliationTests(unittest.TestCase):
    def test_orphans_despite_populated_documents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "live.txt").write_text(
                "OSHA 29 CFR 1910.147 requires lockout.", encoding="utf-8"
            )
            store = _ingest(settings)
            self.assertTrue(store.list_document_index())
            tbl = store._open_table()
            dim = tbl.schema.field("vector").type.list_size
            with store.ingest_session(settings, rebuild=False):
                live = store._open_table()
                live.add(
                    [
                        {
                            "id": "orphan-span",
                            "text": "orphan span text",
                            "source_key": "default:ghost.txt",
                            "page": 1,
                            "ordinal": 0,
                            "role": "body",
                            "headings": [],
                            "vector": [0.0] * dim,
                        }
                    ]
                )
            db = state_db_path(settings.lance_dir, store.corpus_id)
            con = sqlite3.connect(db)
            try:
                con.execute("PRAGMA foreign_keys=OFF")
                con.execute(
                    "INSERT INTO needles ("
                    "id, key, raw, kind, span_id, source_key, is_alt, confidence"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        "orphan-span|ghost|0",
                        "ghost",
                        "ghost",
                        "custom",
                        "orphan-span",
                        "default:ghost.txt",
                        0,
                        1.0,
                    ),
                )
                con.commit()
            finally:
                con.close()
            blob = parse_cache_dir(settings.lance_dir, store.corpus_id) / (
                f"{'a' * 64}-text-{'b' * 16}.json"
            )
            blob.write_text("{}", encoding="utf-8")
            store.close()

            plan = plan_reconciliation(settings)
            self.assertIn("default:live.txt", plan.scanned)
            self.assertEqual(plan.missing_documents, ())
            self.assertIn("default:ghost.txt", plan.orphan_spans)
            self.assertIn("default:ghost.txt", plan.orphan_needles)
            self.assertIn(blob.stem, plan.orphan_parse_cache)
            self.assertNotIn("default:live.txt", plan.needle_mismatches)
            self.assertFalse(plan.prune_suppressed)

    def test_stale_spans_on_duplicate_and_needles_without_spans(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            root = settings.raw_docs_dir
            root.mkdir(parents=True)
            text = "OSHA 29 CFR 1910.147 requires lockout tagout before servicing."
            (root / "a.txt").write_text(text, encoding="utf-8")
            (root / "z.txt").write_text(text, encoding="utf-8")
            store = _ingest(settings)
            duplicate = next(
                row["source_key"]
                for row in store.list_document_index()
                if row["status"] == "duplicate"
            )
            canonical = next(
                row["source_key"]
                for row in store.list_document_index()
                if row["status"] == "ok"
            )
            tbl = store._open_table()
            dim = tbl.schema.field("vector").type.list_size
            with store.ingest_session(settings, rebuild=False):
                live = store._open_table()
                live.add(
                    [
                        {
                            "id": "dup-span",
                            "text": "stale duplicate span",
                            "source_key": duplicate,
                            "page": 1,
                            "ordinal": 0,
                            "role": "body",
                            "headings": [],
                            "vector": [0.0] * dim,
                        }
                    ]
                )
                live.delete(f"source_key = '{canonical}'")
            db = state_db_path(settings.lance_dir, store.corpus_id)
            con = sqlite3.connect(db)
            try:
                con.execute(
                    "UPDATE documents SET chunk_count = 0 WHERE source_key = ?",
                    (canonical,),
                )
                if not store.list_needle_source_keys():
                    con.execute(
                        "INSERT INTO needles ("
                        "id, key, raw, kind, span_id, source_key, is_alt, confidence"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            "canon|1910.147|0",
                            "1910.147",
                            "1910.147",
                            "custom",
                            "missing-span",
                            canonical,
                            0,
                            1.0,
                        ),
                    )
                con.commit()
            finally:
                con.close()
            store.close()
            plan = plan_reconciliation(settings)
            self.assertIn(duplicate, plan.orphan_spans)
            self.assertNotIn(canonical, plan.span_mismatches)
            self.assertIn(canonical, plan.needle_mismatches)

    def test_confirmed_empty_root_prunes_missing_mount_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            raw = settings.raw_docs_dir
            raw.mkdir(parents=True)
            target = raw / "live.txt"
            target.write_text("Indexed mill note.", encoding="utf-8")
            store = _ingest(settings)
            cache_key = store.parse_cache_key_for(str(target.resolve()))
            store.close()

            target.unlink()
            empty = plan_reconciliation(settings, allow_mass_delete=True)
            self.assertTrue(empty.empty_root)
            self.assertFalse(empty.prune_suppressed)
            self.assertEqual(empty.uncertainty, "")
            self.assertIn("default:live.txt", empty.prune)
            self.assertIn(cache_key, empty.orphan_parse_cache)

            moved = raw.with_name("raw-unmounted")
            raw.rename(moved)
            missing = plan_reconciliation(settings)
            self.assertTrue(missing.prune_suppressed)
            self.assertEqual(missing.uncertainty, "missing_mount")
            self.assertEqual(missing.prune, ())
            self.assertEqual(missing.extra_files, ())
            self.assertEqual(missing.missing_documents, ())
            self.assertFalse(missing.empty_root)
            moved.rename(raw)

    def test_changed_identity_permission_and_partial_scan_suppress_prune(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            raw = settings.raw_docs_dir
            raw.mkdir(parents=True)
            (raw / "live.txt").write_text("Indexed mill note.", encoding="utf-8")
            ingested = _ingest(settings)
            ingested.close()
            store = open_store(settings)
            original = store.recorded_root_identity("default")
            self.assertIsNotNone(original)
            raw.rename(raw.with_name("raw-old"))
            raw.mkdir()
            changed = plan_reconciliation(settings, store=store)
            self.assertEqual(changed.uncertainty, "changed_identity")
            self.assertTrue(changed.prune_suppressed)
            self.assertEqual(changed.prune, ())
            self.assertEqual(changed.extra_files, ())
            store.close()

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "live.txt").write_text("Indexed mill note.", encoding="utf-8")
            store = _ingest(settings)
            store.close()
            with patch.object(Path, "walk", side_effect=OSError("scan interrupted")):
                partial = plan_reconciliation(settings)
            self.assertEqual(partial.uncertainty, "partial_scan")
            self.assertTrue(partial.prune_suppressed)
            self.assertEqual(partial.prune, ())
            self.assertEqual(partial.extra_files, ())

    def test_permission_error_suppresses_prune(self) -> None:
        if os.geteuid() == 0:
            self.skipTest("permission bits are ignored by root")
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            raw = settings.raw_docs_dir
            raw.mkdir(parents=True)
            nested = raw / "nested"
            nested.mkdir()
            (nested / "live.txt").write_text("Indexed mill note.", encoding="utf-8")
            store = _ingest(settings)
            store.close()
            nested.chmod(0)
            try:
                denied = plan_reconciliation(settings)
            finally:
                nested.chmod(0o700)
            self.assertEqual(denied.uncertainty, "permission_error")
            self.assertTrue(denied.prune_suppressed)
            self.assertEqual(denied.prune, ())
            self.assertEqual(denied.extra_files, ())

    def test_unrelated_root_inside_corpus_is_not_pruned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "a.txt").write_text("Corpus note.", encoding="utf-8")
            store = _ingest(settings)
            db = state_db_path(settings.lance_dir, store.corpus_id)
            con = sqlite3.connect(db)
            try:
                con.execute(
                    "INSERT INTO documents ("
                    "source_key, sha256, mtime, size, chunk_count, status"
                    ") VALUES (?, ?, 0, 0, 0, 'ok')",
                    ("other:note.txt", "c" * 64),
                )
                con.commit()
            finally:
                con.close()
            store.close()
            (settings.raw_docs_dir / "a.txt").unlink()
            plan = plan_reconciliation(settings, allow_mass_delete=True)
            self.assertIn("other", plan.unrelated_roots)
            self.assertIn("default:a.txt", plan.prune)
            self.assertNotIn("other:note.txt", plan.prune)
            self.assertNotIn("other:note.txt", plan.extra_files)

    def test_stale_store_handle_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            first = _settings(base / "one")
            second = _settings(base / "two")
            first.raw_docs_dir.mkdir(parents=True)
            second.raw_docs_dir.mkdir(parents=True)
            (first.raw_docs_dir / "a.txt").write_text("One", encoding="utf-8")
            (second.raw_docs_dir / "b.txt").write_text("Two", encoding="utf-8")
            store_a = _ingest(first)
            store_b = _ingest(second)
            try:
                with self.assertRaises(ChangeError):
                    plan_reconciliation(first, store=store_b)
            finally:
                store_a.close()
                store_b.close()
