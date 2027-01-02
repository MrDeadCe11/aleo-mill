"""Phase 5: active Mill structure sidecars on ingest, rebuild, and delete."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from grain.ingest import Ingestor
from grain.readers.codec import document_from_dict
from grain.store import MANIFEST_STATUS_OK, open_store_for_write
from grain.structure import (
    active_sidecar_path,
    atomic_write_text,
    delete_sidecars_for_source,
    drop_orphan_active_sidecars,
    drop_stale_write_temps,
    load_active_sidecar,
    ok_sidecar_coverage,
    write_active_sidecar,
)
from tests.test_store import _FakeEmbeddings, _settings


class StructureSidecarTests(unittest.TestCase):
    def test_ingest_writes_sidecar_rebuild_recreates_delete_removes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "safety.txt"
            doc.write_text(
                "OSHA 29 CFR 1910.147 requires lockout tagout before servicing.",
                encoding="utf-8",
            )
            store = open_store_for_write(settings)
            ingestor = Ingestor(
                settings, embeddings=_FakeEmbeddings(), store=store
            )
            self.assertGreaterEqual(ingestor.run(), 1)

            sidecar = active_sidecar_path(settings, doc)
            self.assertTrue(sidecar.is_file())
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(payload["reader_id"], "text")
            self.assertEqual(payload["source"], str(doc.resolve()))
            self.assertTrue(payload["items"])
            loaded = load_active_sidecar(settings, doc)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.reader_id, "text")
            present, missing = ok_sidecar_coverage(settings, store)
            self.assertEqual(len(present), 1)
            self.assertEqual(missing, [])

            entry = store.get_manifest(str(doc.resolve()))
            self.assertEqual(entry and entry.status, MANIFEST_STATUS_OK)
            self.assertEqual(entry and entry.reader, "text")

            sidecar.unlink()
            present, missing = ok_sidecar_coverage(settings, store)
            self.assertEqual(len(missing), 1)
            # Missing sidecar forces a re-read even when the file hash is unchanged.
            self.assertGreaterEqual(ingestor.run(), 0)
            self.assertTrue(active_sidecar_path(settings, doc).is_file())

            from grain.store.corpus import compare_cache_dir, resolve_corpus_id

            shadow_dir = compare_cache_dir(
                Path(settings.lance_dir), resolve_corpus_id(settings)
            )
            shadow_dir.mkdir(parents=True, exist_ok=True)
            leftover = shadow_dir / f"{'a' * 64}-docling-deadbeef.json"
            leftover.write_text("{}", encoding="utf-8")
            store.rebuild()
            self.assertTrue(active_sidecar_path(settings, doc).is_file())
            self.assertTrue(leftover.is_file())
            self.assertGreaterEqual(ingestor.run(rebuild=False), 1)
            self.assertTrue(active_sidecar_path(settings, doc).is_file())
            self.assertFalse(leftover.is_file())

            store.delete_source(str(doc.resolve()))
            self.assertFalse(active_sidecar_path(settings, doc).is_file())
            self.assertIsNone(store.get_manifest(str(doc.resolve())))

    def test_sidecar_records_review_tags_and_stays_mill_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir(parents=True)
            doc_path = settings.raw_docs_dir / "note.txt"
            doc_path.write_text("Lockout tagout energy isolation.", encoding="utf-8")
            store = open_store_for_write(settings)
            from grain.readers.review import ReaderReview, save_review, set_file_review

            review = ReaderReview()
            set_file_review(
                review,
                "note.txt",
                prefer="text",
                tags=["ok"],
                notes="keep text reader",
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(review, settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            payload = json.loads(
                active_sidecar_path(settings, doc_path).read_text(encoding="utf-8")
            )
            self.assertEqual(payload["schema_version"], 1)
            self.assertNotIn("review_prefer", payload)
            self.assertNotIn("review_tags", payload)
            self.assertNotIn("review_notes", payload)
            self.assertNotIn("docling_document", payload)
            restored = document_from_dict(payload)
            self.assertEqual(restored.reader_id, "text")
            entry = store.get_manifest(str(doc_path.resolve()))
            self.assertEqual(entry and entry.review_tags, "ok")
            from grain.readers.review import file_review_for, load_review

            stored = file_review_for(
                load_review(settings), doc_path, raw_docs_dir=settings.raw_docs_dir
            )
            self.assertIsNotNone(stored)
            assert stored is not None
            self.assertEqual(stored.prefer, "text")
            self.assertEqual(stored.tags, ("ok",))

    def test_delete_source_drops_bakeoff_shadow_for_same_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True, exist_ok=True)
            source_path = settings.raw_docs_dir / "manual.pdf"
            source_path.write_bytes(b"%PDF-1.4\n")
            source = str(source_path.resolve())
            store = open_store_for_write(settings)
            sha256 = __import__("hashlib").sha256(source_path.read_bytes()).hexdigest()
            from grain.store.corpus import compare_cache_dir, resolve_corpus_id

            shadow_dir = compare_cache_dir(
                Path(settings.lance_dir), resolve_corpus_id(settings)
            )
            shadow_dir.mkdir(parents=True, exist_ok=True)
            shadow = shadow_dir / f"{sha256}-docling-deadbeef.json"
            shadow.write_text("{}", encoding="utf-8")
            write_active_sidecar(
                settings,
                document_from_dict(
                    {
                        "source": source,
                        "reader_id": "docling",
                        "locator_type": "page",
                        "items": [],
                    }
                ),
                sha256=sha256,
            )
            self.assertTrue(active_sidecar_path(settings, source).is_file())
            from grain.store.corpus import resolve_corpus_id as _resolve

            removed = delete_sidecars_for_source(
                settings.lance_dir,
                source,
                corpus_id=_resolve(settings),
                settings=settings,
            )
            self.assertGreaterEqual(removed, 2)
            self.assertFalse(shadow.is_file())
            self.assertFalse(active_sidecar_path(settings, source).is_file())
            store.close() if hasattr(store, "close") else None

    def test_drop_orphan_sidecars_removes_stale_shadows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            keep = settings.raw_docs_dir / "keep.pdf"
            keep.parent.mkdir(parents=True, exist_ok=True)
            keep.write_bytes(b"%PDF-1.4\n")
            open_store_for_write(settings)
            import hashlib
            from grain.store.corpus import compare_cache_dir, resolve_corpus_id

            keep_digest = hashlib.sha256(keep.read_bytes()).hexdigest()
            stale_digest = hashlib.sha256(b"removed").hexdigest()
            shadow_dir = compare_cache_dir(
                Path(settings.lance_dir), resolve_corpus_id(settings)
            )
            shadow_dir.mkdir(parents=True, exist_ok=True)
            keep_shadow = shadow_dir / f"{keep_digest}-docling-deadbeef.json"
            stale_shadow = shadow_dir / f"{stale_digest}-docling-deadbeef.json"
            keep_shadow.write_text("{}", encoding="utf-8")
            stale_shadow.write_text("{}", encoding="utf-8")
            removed = drop_orphan_active_sidecars(settings, [keep])
            self.assertGreaterEqual(removed, 1)
            self.assertTrue(keep_shadow.is_file())
            self.assertFalse(stale_shadow.is_file())

    def test_atomic_write_removes_temp_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "sidecar.json"
            dest.write_text("old\n", encoding="utf-8")

            def boom(*_args, **_kwargs):
                raise OSError("disk full")

            with patch("grain.structure.os.replace", side_effect=boom):
                with self.assertRaises(OSError):
                    atomic_write_text(dest, "new\n")
            self.assertEqual(dest.read_text(encoding="utf-8"), "old\n")
            leftovers = list(Path(tmp).glob(".*.tmp"))
            self.assertEqual(leftovers, [])

    def test_stale_write_temps_are_swept(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stale = root / ".sidecar.abc.tmp"
            stale.write_text("partial", encoding="utf-8")
            fresh = root / ".sidecar.def.tmp"
            fresh.write_text("in-flight", encoding="utf-8")
            os.utime(stale, (1, 1))
            removed = drop_stale_write_temps(root, max_age_s=60)
            self.assertEqual(removed, 1)
            self.assertFalse(stale.exists())
            self.assertTrue(fresh.exists())

    def test_rename_hits_parse_cache_without_reread(self) -> None:
        from grain.readers import read_document

        calls: list[str] = []
        real = read_document

        def counting(path: Path):
            calls.append(str(path))
            return real(path)

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            original = settings.raw_docs_dir / "alpha.txt"
            original.write_text("Lockout tagout energy isolation.", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(
                settings, embeddings=_FakeEmbeddings(), store=store, reader=counting
            ).run()
            self.assertEqual(len(calls), 1)
            renamed = settings.raw_docs_dir / "bravo.txt"
            original.rename(renamed)
            calls.clear()
            Ingestor(
                settings, embeddings=_FakeEmbeddings(), store=store, reader=counting
            ).run()
            self.assertEqual(calls, [])
            self.assertTrue(active_sidecar_path(settings, renamed).is_file())

    def test_unsupported_parse_cache_schema_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "note.txt"
            doc.write_text("Lockout tagout.", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            cache = active_sidecar_path(settings, doc)
            payload = json.loads(cache.read_text(encoding="utf-8"))
            payload["schema_version"] = 99
            cache.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            from grain.structure import ParseCacheError, read_active_sidecar_payload

            with self.assertRaises(ParseCacheError):
                read_active_sidecar_payload(settings, doc)

    def test_sibling_roots_do_not_share_parse_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = _settings(root / "left")
            right = _settings(root / "right")
            for settings, name in ((left, "left.txt"), (right, "right.txt")):
                settings.raw_docs_dir.mkdir(parents=True)
                (settings.raw_docs_dir / name).write_text(name, encoding="utf-8")
                store = open_store_for_write(settings)
                Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            left_cache = list((Path(left.lance_dir) / "corpora").glob("*/parse_cache/*.json"))
            right_cache = list((Path(right.lance_dir) / "corpora").glob("*/parse_cache/*.json"))
            self.assertEqual(len(left_cache), 1)
            self.assertEqual(len(right_cache), 1)
            self.assertNotEqual(left_cache[0].resolve(), right_cache[0].resolve())
            left_cache[0].unlink()
            present, missing = ok_sidecar_coverage(
                right, open_store_for_write(right)
            )
            self.assertEqual(missing, [])
            self.assertEqual(len(present), 1)

    def test_pdf_rename_hits_parse_cache_without_reread(self) -> None:
        from dataclasses import replace
        from unittest.mock import patch

        from grain.readers import read_mill_document
        from tests.helpers import synthetic_pdf

        calls: list[str] = []
        real = read_mill_document

        def counting(path, *args, **kwargs):
            calls.append(str(path))
            return real(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), readers=("pypdf",))
            settings.raw_docs_dir.mkdir(parents=True)
            original = settings.raw_docs_dir / "alpha.pdf"
            synthetic_pdf(original)
            store = open_store_for_write(settings)
            with patch("grain.ingest.read_mill_document", side_effect=counting):
                Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            self.assertGreaterEqual(len(calls), 1)
            renamed = settings.raw_docs_dir / "bravo.pdf"
            original.rename(renamed)
            calls.clear()
            with patch("grain.ingest.read_mill_document", side_effect=counting):
                Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            self.assertEqual(calls, [])
            self.assertTrue(active_sidecar_path(settings, renamed).is_file())

    def test_ingest_records_parse_cache_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "note.txt"
            doc.write_text("Lockout tagout energy isolation.", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            sidecar = active_sidecar_path(settings, doc)
            self.assertTrue(sidecar.is_file())
            self.assertEqual(store.parse_cache_key_for(str(doc.resolve())), sidecar.stem)

    def test_skip_index_of_duplicate_keeps_shared_cache(self) -> None:
        from grain.readers.review import ReaderReview, save_review, set_file_review

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            keep = settings.raw_docs_dir / "keep.txt"
            dup = settings.raw_docs_dir / "dup.txt"
            body = "Lockout tagout energy isolation."
            keep.write_text(body, encoding="utf-8")
            dup.write_text(body, encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            self.assertTrue(active_sidecar_path(settings, keep).is_file())
            review = ReaderReview()
            set_file_review(
                review,
                "dup.txt",
                tags=["skip_index"],
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(review, settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            self.assertTrue(active_sidecar_path(settings, keep).is_file())
            self.assertTrue(load_active_sidecar(settings, keep) is not None)

    def test_shared_lance_dir_rebuild_stays_in_bound_corpus(self) -> None:
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lance = root / "lance"
            left = _settings(root / "left")
            right = replace(_settings(root / "right"), lance_dir=lance, collection_name="right")
            left = replace(left, lance_dir=lance, collection_name="left")
            from grain.store.corpus import init_corpus

            for settings, name in ((left, "left.txt"), (right, "right.txt")):
                settings.raw_docs_dir.mkdir(parents=True)
                (settings.raw_docs_dir / name).write_text(name, encoding="utf-8")
                init_corpus(settings)
                store = open_store_for_write(settings)
                Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            right_cache = active_sidecar_path(right, right.raw_docs_dir / "right.txt")
            self.assertTrue(right_cache.is_file())
            left_store = open_store_for_write(left)
            left_store.rebuild()
            self.assertTrue(right_cache.is_file())
            present, missing = ok_sidecar_coverage(
                right, open_store_for_write(right)
            )
            self.assertEqual(missing, [])
            self.assertEqual(len(present), 1)

    def test_read_paths_do_not_initialize_corpus(self) -> None:
        from grain.compare import sidecar_path
        from mill.runs import corpus_runs_directory

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            missing = settings.raw_docs_dir / "missing.pdf"
            cache = active_sidecar_path(settings, missing)
            self.assertFalse(cache.is_file())
            shadow = sidecar_path(settings, "pypdf", str(missing))
            self.assertFalse(shadow.is_file())
            self.assertFalse(settings.raw_docs_dir.exists())
            self.assertFalse((Path(settings.lance_dir) / "corpora").exists())
            with self.assertRaises(Exception):
                corpus_runs_directory(settings)
            self.assertFalse(settings.raw_docs_dir.exists())

    def test_timeout_change_misses_parse_cache(self) -> None:
        from grain.readers import read_document

        calls: list[str] = []
        real = read_document

        def counting(path: Path):
            calls.append(str(path))
            return real(path)

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "note.txt"
            doc.write_text("Lockout tagout energy isolation.", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(
                settings, embeddings=_FakeEmbeddings(), store=store, reader=counting
            ).run()
            self.assertEqual(len(calls), 1)
            changed = replace(settings, reader_timeout_s=9)
            calls.clear()
            Ingestor(
                changed, embeddings=_FakeEmbeddings(), store=store, reader=counting
            ).run()
            self.assertEqual(len(calls), 1)

    def test_edited_file_does_not_reuse_old_parse_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "note.txt"
            doc.write_text("Original lockout text.", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            old = active_sidecar_path(settings, doc)
            old_payload = json.loads(old.read_text(encoding="utf-8"))
            doc.write_text("Replacement lockout text.", encoding="utf-8")
            current = active_sidecar_path(settings, doc)
            self.assertNotEqual(current, old)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            payload = json.loads(active_sidecar_path(settings, doc).read_text(encoding="utf-8"))
            self.assertNotEqual(payload["sha256"], old_payload["sha256"])
            texts = [str(row["text"]) for row in store.iter_spans()]
            self.assertTrue(any("Replacement lockout" in text for text in texts))

    def test_skip_index_of_last_live_copy_drops_cache(self) -> None:
        from grain.readers.review import ReaderReview, save_review, set_file_review

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            keep = settings.raw_docs_dir / "keep.txt"
            dup = settings.raw_docs_dir / "dup.txt"
            body = "Lockout tagout energy isolation."
            keep.write_text(body, encoding="utf-8")
            dup.write_text(body, encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            review = ReaderReview()
            set_file_review(
                review, "dup.txt", tags=["skip_index"], raw_docs_dir=settings.raw_docs_dir
            )
            set_file_review(
                review, "keep.txt", tags=["skip_index"], raw_docs_dir=settings.raw_docs_dir
            )
            save_review(review, settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            cache_files = list(
                (Path(settings.lance_dir) / "corpora").glob("*/parse_cache/*.json")
            )
            self.assertEqual(cache_files, [])

    def test_deleting_both_duplicate_copies_drops_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            keep = settings.raw_docs_dir / "keep.txt"
            dup = settings.raw_docs_dir / "dup.txt"
            body = "Lockout tagout energy isolation."
            keep.write_text(body, encoding="utf-8")
            dup.write_text(body, encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            self.assertTrue(active_sidecar_path(settings, keep).is_file())
            keep.unlink()
            dup.unlink()
            ingest = Ingestor(settings, embeddings=_FakeEmbeddings(), store=store)
            ingest.allow_mass_delete = True
            ingest.run()
            cache_files = list(
                (Path(settings.lance_dir) / "corpora").glob("*/parse_cache/*.json")
            )
            self.assertEqual(cache_files, [])

    def test_compare_does_not_create_missing_raw_root(self) -> None:
        from grain.compare import compare_readers
        from grain.store.corpus import CorpusError

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            with self.assertRaises(CorpusError):
                compare_readers(settings, readers_raw=".pdf:pypdf")
            self.assertFalse(settings.raw_docs_dir.exists())
            self.assertFalse((Path(settings.lance_dir) / "corpora").exists())

    def test_list_parse_cache_blobs_does_not_create_cache(self) -> None:
        from grain.structure import list_parse_cache_blobs
        from grain.store.corpus import parse_cache_dir

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            store = open_store_for_write(settings)
            cache = parse_cache_dir(settings.lance_dir, store.corpus_id)
            self.assertFalse(cache.exists())
            self.assertEqual(list_parse_cache_blobs(settings), ())
            self.assertFalse(cache.exists())
            store.close()

    def test_reusable_parse_cache_key_requires_current_page_prefers(self) -> None:
        from grain.readers.review import ReaderReview, save_review, set_page_review
        from grain.structure import reusable_parse_cache_key

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            path = settings.raw_docs_dir / "note.txt"
            path.write_text("Lockout tagout energy isolation.", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            stored = store.parse_cache_key_for(str(path.resolve()))
            sha256 = store.get_manifest(str(path.resolve())).sha256
            self.assertEqual(
                reusable_parse_cache_key(
                    settings, sha256, stored, source=path, reader_id="text"
                ),
                stored,
            )
            review = ReaderReview()
            set_page_review(
                review,
                "note.txt",
                1,
                prefer="text",
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(review, settings)
            self.assertEqual(
                reusable_parse_cache_key(
                    settings, sha256, stored, source=path, reader_id="text"
                ),
                "",
            )
            store.close()


if __name__ == "__main__":
    unittest.main()
