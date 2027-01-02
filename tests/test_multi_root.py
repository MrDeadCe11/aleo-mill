"""Checkpoint 7A: multi-root binding, offline queries, and share-scan safety."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from app.open_doc import corpus_doc_path
from grain.changes import (
    CHANGE_ADD,
    ChangeBatch,
    ChangeError,
    ChangeOp,
    batch_from_paths,
    ingest_changes,
    plan_changes,
    plan_reconciliation,
)
from grain.compare import _pdf_paths
from grain.ingest import Ingestor, corpus_coverage_for
from grain.readers.review import (
    file_review_for,
    load_review,
    save_review,
    set_file_review,
)
from grain.retrieve import retrieve
from grain.spans import to_span_ref
from grain.store import CorpusError, init_corpus, open_store, open_store_for_write
from grain.store.corpus import configured_roots, open_corpus_store
from grain.store.sqlite import STATE_USER_VERSION, open_state_db, user_version
from mill.config import Settings, require_local_lance_dir
from mill.runtime import Mill
from tests.test_store import _FakeEmbeddings, _settings


def _two_roots(tmp: Path) -> tuple[Settings, Path, Path]:
    raw = tmp / "raw"
    share = tmp / "share"
    raw.mkdir()
    share.mkdir()
    settings = replace(
        _settings(tmp),
        corpus_roots=f"default={raw},share={share}",
    )
    return settings, raw, share


def _ingest(settings: Settings) -> None:
    store = open_store_for_write(settings)
    try:
        Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
    finally:
        store.close()


class MultiRootConfigTests(unittest.TestCase):
    def test_unset_corpus_roots_binds_raw_docs_as_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            roots = configured_roots(settings)
            self.assertEqual(set(roots), {"default"})
            self.assertEqual(roots["default"], settings.raw_docs_dir)

    def test_overlapping_roots_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent = base / "parent"
            child = parent / "child"
            child.mkdir(parents=True)
            settings = replace(
                _settings(base),
                raw_docs_dir=parent,
                corpus_roots=f"default={parent},nested={child}",
            )
            with self.assertRaises(CorpusError):
                configured_roots(settings)

    def test_state_schema_is_version_3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.db"
            con = open_state_db(path)
            try:
                self.assertEqual(user_version(con), STATE_USER_VERSION)
                self.assertEqual(STATE_USER_VERSION, 3)
                cols = {
                    row[1]
                    for row in con.execute("PRAGMA table_info(corpus_roots)")
                }
                for name in (
                    "device_id",
                    "inode",
                    "last_seen_utc",
                    "status",
                    "mount_sentinel",
                ):
                    self.assertIn(name, cols)
            finally:
                con.close()

    def test_network_filesystem_lance_dir_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch("mill.config.filesystem_type", return_value="nfs"):
                with self.assertRaises(ValueError):
                    require_local_lance_dir(Path(tmp))


class MultiRootRuntimeTests(unittest.TestCase):
    def test_two_roots_ingest_and_offline_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, raw, share = _two_roots(Path(tmp))
            (raw / "alpha.txt").write_text(
                "OSHA 1910.147 lockout alpha.", encoding="utf-8"
            )
            (share / "bravo.txt").write_text(
                "Share conveyor bravo checklist.", encoding="utf-8"
            )
            _ingest(settings)
            store = open_store(settings)
            try:
                keys = {row["source_key"] for row in store.list_document_index()}
                self.assertIn("default:alpha.txt", keys)
                self.assertIn("share:bravo.txt", keys)
            finally:
                store.close()

            moved = share.with_name("share-offline")
            share.rename(moved)
            store = open_store(settings)
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            mill._store = store
            try:
                hits = retrieve(
                    settings,
                    "lockout alpha",
                    embeddings=mill.embeddings,
                    store=store,
                )
                self.assertTrue(hits)
                ref = to_span_ref(hits[0])
                self.assertEqual(ref.get("corpus_id"), store.corpus_id)
                self.assertTrue(str(ref.get("source_key") or ""))
                resolved = store.resolve([hits[0]["id"]])
                self.assertTrue(resolved)
            finally:
                mill.close()
            moved.rename(share)

    def test_empty_mountpoint_and_changed_identity_isolate_prune(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, raw, share = _two_roots(Path(tmp))
            (raw / "keep.txt").write_text("Healthy root keep file.", encoding="utf-8")
            (share / "gone.txt").write_text("Share file that vanishes.", encoding="utf-8")
            _ingest(settings)
            (share / "gone.txt").unlink()
            with patch("os.path.ismount", side_effect=lambda path: Path(path) == share):
                empty = plan_reconciliation(settings, root_id="share")
            self.assertEqual(empty.uncertainty, "empty_mount")
            self.assertTrue(empty.prune_suppressed)
            self.assertEqual(empty.prune, ())

            share.rename(share.with_name("share-old"))
            share.mkdir()
            store = open_store_for_write(settings)
            try:
                changed = plan_reconciliation(
                    settings, root_id="share", store=store
                )
            finally:
                store.close()
            self.assertEqual(changed.uncertainty, "changed_identity")
            self.assertTrue(changed.prune_suppressed)

            (raw / "keep.txt").write_text(
                "Healthy root keep file updated.", encoding="utf-8"
            )
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            try:
                mill.ingest()
                store = open_store(settings)
                try:
                    keys = {row["source_key"] for row in store.list_document_index()}
                    self.assertIn("share:gone.txt", keys)
                    self.assertIn("default:keep.txt", keys)
                finally:
                    store.close()
            finally:
                mill.close()

    def test_mass_delete_guard_and_stat_fast_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, raw, share = _two_roots(Path(tmp))
            for name in ("a.txt", "b.txt", "c.txt"):
                (raw / name).write_text(f"Document {name} lockout.", encoding="utf-8")
            (share / "s.txt").write_text("Share note.", encoding="utf-8")
            _ingest(settings)
            (raw / "a.txt").unlink()
            (raw / "b.txt").unlink()
            paused = plan_reconciliation(settings, root_id="default")
            self.assertTrue(paused.prune_suppressed)
            self.assertTrue(paused.mass_delete_paused)
            allowed = plan_reconciliation(
                settings, root_id="default", allow_mass_delete=True
            )
            self.assertFalse(allowed.prune_suppressed)
            self.assertIn("default:a.txt", allowed.prune)

            aged = time.time() - 30
            os.utime(share / "s.txt", (aged, aged))
            store = open_store_for_write(settings)
            store._con.execute(
                "UPDATE documents SET mtime = ? WHERE source_key = ?",
                (aged, "share:s.txt"),
            )
            store._con.commit()
            calls = {"n": 0}
            real = __import__("grain.changes", fromlist=["file_fingerprint"]).file_fingerprint

            def counted(path):
                calls["n"] += 1
                return real(path)

            try:
                with patch("grain.changes.file_fingerprint", side_effect=counted):
                    plan = plan_reconciliation(
                        settings,
                        root_id="share",
                        store=store,
                        allow_mass_delete=True,
                    )
                    from grain.changes import batch_from_reconciliation

                    batch_from_reconciliation(settings, store, plan)
                fast = calls["n"]
                calls["n"] = 0
                with patch("grain.changes.file_fingerprint", side_effect=counted):
                    plan = plan_reconciliation(
                        settings,
                        root_id="share",
                        store=store,
                        allow_mass_delete=True,
                    )
                    batch_from_reconciliation(
                        settings, store, plan, verify_hashes=True
                    )
                self.assertGreater(calls["n"], fast)
            finally:
                store.close()

    def test_transient_io_and_vanished_mid_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, raw, share = _two_roots(Path(tmp))
            target = raw / "keep.txt"
            target.write_text("Keep previous indexed spans.", encoding="utf-8")
            (share / "other.txt").write_text("Other root file.", encoding="utf-8")
            _ingest(settings)
            target.write_text("Keep previous indexed spans, now unreadable.", encoding="utf-8")
            store = open_store_for_write(settings)
            before = store.ids_for_source(str(target))
            self.assertTrue(before)

            def boom(_path):
                raise OSError("share timeout")

            try:
                with patch("grain.ingest.file_fingerprint", side_effect=boom):
                    Ingestor(
                        settings, embeddings=_FakeEmbeddings(), store=store
                    ).run()
                after = store.ids_for_source(str(target))
                self.assertEqual(set(after), set(before))
                row = store.document_row("default:keep.txt")
                self.assertIsNotNone(row)
                manifest = store.get_manifest("default:keep.txt")
                self.assertTrue(str(manifest.error).startswith("io:"))
            finally:
                store.close()

            store = open_store_for_write(settings)
            try:
                target.unlink()
                batch = ChangeBatch(
                    corpus_id=store.corpus_id,
                    root_id="default",
                    ops=(ChangeOp(CHANGE_ADD, "default:keep.txt"),),
                )
                with self.assertRaises(ChangeError):
                    plan_changes(settings, batch, store=store)
                ingest_changes(
                    settings,
                    ChangeBatch(corpus_id=store.corpus_id, root_id="default", ops=()),
                    embeddings=_FakeEmbeddings(),
                    store=store,
                )
                self.assertTrue(store.ids_for_source("default:keep.txt"))
            finally:
                store.close()

    def test_cross_root_dedup_relocation_and_removal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, raw, share = _two_roots(Path(tmp))
            body = "Identical lockout text across roots."
            (raw / "canon.txt").write_text(body, encoding="utf-8")
            (share / "copy.txt").write_text(body, encoding="utf-8")
            _ingest(settings)
            store = open_store(settings)
            try:
                rows = {row["source_key"]: row for row in store.list_document_index()}
                statuses = {rows["default:canon.txt"]["status"], rows["share:copy.txt"]["status"]}
                self.assertEqual(statuses, {"ok", "duplicate"})
            finally:
                store.close()

            (raw / "canon.txt").unlink()
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            try:
                mill.ingest(allow_mass_delete=True)
                store = open_store(settings)
                try:
                    promoted = store.document_row("share:copy.txt")
                    self.assertIsNotNone(promoted)
                    self.assertEqual(promoted["status"], "ok")
                finally:
                    store.close()

                moved = share.with_name("share-moved")
                share.rename(moved)
                mill.relocate_root(moved, root_id="share")
                self.assertIn(str(moved), mill.settings.corpus_roots)
                extra = Path(tmp) / "extra"
                extra.mkdir()
                mill.add_root("extra", extra)
                mill.remove_root("extra", prune=True)
            finally:
                mill.close()

    def test_remove_root_prune_and_rebuild_refuses_offline_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, raw, share = _two_roots(Path(tmp))
            (raw / "keep.txt").write_text("Default keep.", encoding="utf-8")
            (share / "share.txt").write_text("Share keep.", encoding="utf-8")
            _ingest(settings)
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            try:
                mill.remove_root("share", prune=True)
                store = open_store(mill.settings)
                try:
                    keys = {row["source_key"] for row in store.list_document_index()}
                    self.assertEqual(keys, {"default:keep.txt"})
                    self.assertNotIn("share", store._roots)
                finally:
                    store.close()
            finally:
                mill.close()

            rebuild_tmp = Path(tmp) / "rebuild"
            rebuild_tmp.mkdir()
            settings, raw, share = _two_roots(rebuild_tmp)
            (raw / "keep.txt").write_text("Default keep.", encoding="utf-8")
            (share / "share.txt").write_text("Share keep.", encoding="utf-8")
            _ingest(settings)
            share.rename(share.with_name("share-offline"))
            store = open_store_for_write(settings)
            try:
                with self.assertRaises(CorpusError):
                    Ingestor(
                        settings, embeddings=_FakeEmbeddings(), store=store
                    ).run(rebuild=True)
                self.assertTrue(store.ids_for_source("share:share.txt"))
            finally:
                store.close()

    def test_coverage_review_paths_and_offline_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, raw, share = _two_roots(Path(tmp))
            (raw / "alpha.txt").write_text("Default alpha.", encoding="utf-8")
            target = share / "bravo.txt"
            target.write_text("Share bravo.", encoding="utf-8")
            _ingest(settings)
            store = open_store(settings)
            try:
                coverage = corpus_coverage_for(settings, store=store)
                ingested = {path.name for path in coverage.ingested}
                self.assertEqual(ingested, {"alpha.txt", "bravo.txt"})
                self.assertEqual(coverage.missing, [])
            finally:
                store.close()

            review = load_review(settings)
            set_file_review(
                review,
                "share:bravo.txt",
                tags=["skip_index"],
            )
            save_review(review, settings)
            review = load_review(settings)
            entry = file_review_for(
                review,
                target,
                raw_docs_dir=settings.raw_docs_dir,
                roots={"default": raw, "share": share},
            )
            self.assertIsNotNone(entry)
            self.assertTrue(entry.skip_index)

            store = open_store_for_write(settings)
            try:
                batch = batch_from_paths(settings, store, [target])
                self.assertEqual(batch.root_id, "*")
                self.assertEqual(batch.ops[0].source_key, "share:bravo.txt")
            finally:
                store.close()

            self.assertEqual(
                corpus_doc_path(target, raw, settings=settings),
                target.resolve(),
            )
            pdf = share / "note.pdf"
            pdf.write_bytes(b"%PDF-1.4")
            self.assertEqual(_pdf_paths(settings, [pdf]), [pdf.resolve()])

            moved = share.with_name("share-offline")
            share.rename(moved)
            store = open_store(settings)
            try:
                row = store.document_row("share:bravo.txt")
                self.assertIsNotNone(row)
                manifest = store.get_manifest("share:bravo.txt")
                self.assertIsNotNone(manifest)
            finally:
                store.close()
            moved.rename(share)

    def test_corpus_roots_without_default_and_relocate_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            share = base / "share"
            share.mkdir()
            settings = replace(_settings(base), corpus_roots=f"share={share}")
            roots = configured_roots(settings)
            self.assertEqual(set(roots), {"share"})
            reloc = base / "reloc"
            reloc.mkdir()
            settings, raw, share = _two_roots(reloc)
            (raw / "a.txt").write_text("A", encoding="utf-8")
            (share / "b.txt").write_text("B", encoding="utf-8")
            _ingest(settings)
            store = open_corpus_store(settings, require_roots=False, writable=True)
            try:
                with self.assertRaises(CorpusError):
                    store.relocate_root("share", raw)
            finally:
                store.close()

    def test_remove_root_prune_promotes_duplicate_and_clears_reviews(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, raw, share = _two_roots(Path(tmp))
            body = "Identical lockout text across roots."
            (raw / "canon.txt").write_text(body, encoding="utf-8")
            survivor = share / "copy.txt"
            survivor.write_text(body, encoding="utf-8")
            (share / "only.txt").write_text("Share only.", encoding="utf-8")
            _ingest(settings)
            store = open_store(settings)
            try:
                rows = {row["source_key"]: row for row in store.list_document_index()}
                host_key = (
                    "default:canon.txt"
                    if rows["default:canon.txt"]["status"] == "ok"
                    else "share:copy.txt"
                )
            finally:
                store.close()
            if host_key != "default:canon.txt":
                self.skipTest("canonical host landed on share")

            review = load_review(settings)
            set_file_review(
                review,
                survivor,
                tags=["ok"],
                raw_docs_dir=settings.raw_docs_dir,
                roots={"default": raw, "share": share},
            )
            set_file_review(review, "default:canon.txt", tags=["bad_ocr"])
            save_review(review, settings)
            before = survivor.stat()

            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            try:
                mill.remove_root("default", prune=True)
            finally:
                mill.close()

            store = open_store(mill.settings)
            try:
                promoted = store.document_row("share:copy.txt")
                self.assertIsNotNone(promoted)
                self.assertEqual(promoted["status"], "ok")
                self.assertEqual(int(promoted["size"]), int(before.st_size))
                self.assertAlmostEqual(float(promoted["mtime"]), float(before.st_mtime), places=3)
                self.assertIsNone(store.document_row("default:canon.txt"))
                self.assertTrue(store.ids_for_source("share:copy.txt"))
            finally:
                store.close()

            loaded = load_review(mill.settings)
            kept = file_review_for(
                loaded,
                survivor,
                raw_docs_dir=mill.settings.raw_docs_dir,
                roots={"share": share},
            )
            self.assertIsNotNone(kept)
            self.assertIn("ok", kept.tags)
            self.assertNotIn("bad_ocr", kept.tags)
            save_review(loaded, mill.settings)

    def test_coverage_skips_offline_root_and_compare_rejects_hidden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, raw, share = _two_roots(Path(tmp))
            (raw / "alpha.txt").write_text("Default alpha.", encoding="utf-8")
            (share / "bravo.txt").write_text("Share bravo.", encoding="utf-8")
            hidden = raw / ".hidden.pdf"
            hidden.write_bytes(b"%PDF-1.4")
            lock = raw / "~$lock.pdf"
            lock.write_bytes(b"%PDF-1.4")
            _ingest(settings)
            share.rename(share.with_name("share-offline"))
            store = open_store(settings)
            try:
                coverage = corpus_coverage_for(settings, store=store)
                extra_names = {path.name for path in coverage.extra}
                self.assertNotIn("bravo.txt", extra_names)
            finally:
                store.close()
            with self.assertRaises(FileNotFoundError):
                _pdf_paths(settings, [hidden])
            with self.assertRaises(FileNotFoundError):
                _pdf_paths(settings, [lock])

    def test_mill_ingest_notifies_mass_delete_and_records_io(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, raw, share = _two_roots(Path(tmp))
            for name in ("a.txt", "b.txt", "c.txt"):
                (raw / name).write_text(f"Document {name} lockout.", encoding="utf-8")
            target = share / "s.txt"
            target.write_text("Share note.", encoding="utf-8")
            _ingest(settings)
            (raw / "a.txt").unlink()
            (raw / "b.txt").unlink()
            messages: list[str] = []
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            try:
                mill.ingest(on_status=messages.append)
            finally:
                mill.close()
            self.assertTrue(any("prune paused" in item for item in messages))
            store = open_store(settings)
            try:
                self.assertIsNotNone(store.document_row("default:a.txt"))
            finally:
                store.close()

            target.write_text("Share note, now unreadable.", encoding="utf-8")
            store = open_store_for_write(settings)
            before = store.ids_for_source(str(target))
            store.close()
            target.chmod(0)
            try:
                mill = Mill(settings)
                mill._embeddings = _FakeEmbeddings()
                try:
                    mill.ingest(allow_mass_delete=True)
                finally:
                    mill.close()
                store = open_store(settings)
                try:
                    after = store.ids_for_source(str(target))
                    self.assertEqual(set(after), set(before))
                    manifest = store.get_manifest("share:s.txt")
                    self.assertTrue(str(manifest.error).startswith("io:"))
                finally:
                    store.close()
            finally:
                target.chmod(0o600)

    def test_open_doc_offline_and_relative_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, raw, share = _two_roots(Path(tmp))
            (raw / "manual.pdf").write_bytes(b"%PDF-default")
            (share / "manual.pdf").write_bytes(b"%PDF-share")
            outside = Path(tmp) / "secret.pdf"
            outside.write_bytes(b"%PDF-secret")
            self.assertEqual(
                corpus_doc_path("manual.pdf", raw, settings=settings),
                (raw / "manual.pdf").resolve(),
            )
            with self.assertRaises(FileNotFoundError):
                corpus_doc_path("../secret.pdf", raw, settings=settings)
            moved = share.with_name("share-offline")
            share.rename(moved)
            with self.assertRaises(FileNotFoundError) as raised:
                corpus_doc_path("share:manual.pdf", raw, settings=settings)
            self.assertIn("unavailable", str(raised.exception))
            with self.assertRaises(FileNotFoundError) as raised_host:
                corpus_doc_path(share / "manual.pdf", raw, settings=settings)
            self.assertIn("unavailable", str(raised_host.exception))

    def test_single_root_relocate_keeps_corpus_roots_unset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            settings = _settings(base)
            settings.raw_docs_dir.mkdir()
            (settings.raw_docs_dir / "a.txt").write_text("A", encoding="utf-8")
            _ingest(settings)
            moved = base / "moved"
            settings.raw_docs_dir.rename(moved)
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            try:
                mill.relocate_root(moved, root_id="default")
                self.assertEqual(mill.settings.raw_docs_dir, moved.resolve())
                self.assertEqual(str(mill.settings.corpus_roots or ""), "")
            finally:
                mill.close()
