"""Phase 5: active Mill structure sidecars on ingest, rebuild, and delete."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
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
    source_digest,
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

            shadow_dir = Path(settings.lance_dir) / "structure" / "docling"
            shadow_dir.mkdir(parents=True, exist_ok=True)
            leftover = shadow_dir / f"stale-{source_digest('/docs/gone.pdf')}.json"
            leftover.write_text("{}", encoding="utf-8")
            store.rebuild()
            self.assertFalse(active_sidecar_path(settings, doc).is_file())
            self.assertFalse(leftover.is_file())
            self.assertGreaterEqual(ingestor.run(rebuild=False), 1)
            self.assertTrue(active_sidecar_path(settings, doc).is_file())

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
            review = settings.raw_docs_dir.parent / "readers.review.yaml"
            review.write_text(
                "files:\n"
                "  note.txt:\n"
                "    prefer: text\n"
                "    tags: [ok]\n"
                "    notes: keep text reader\n",
                encoding="utf-8",
            )
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            payload = json.loads(
                active_sidecar_path(settings, doc_path).read_text(encoding="utf-8")
            )
            self.assertEqual(payload["review_prefer"], "text")
            self.assertEqual(payload["review_tags"], ["ok"])
            self.assertNotIn("docling_document", payload)
            restored = document_from_dict(payload)
            self.assertEqual(restored.reader_id, "text")
            entry = store.get_manifest(str(doc_path.resolve()))
            self.assertEqual(entry and entry.review_tags, "ok")

    def test_delete_source_drops_bakeoff_shadow_for_same_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            source = "/docs/manual.pdf"
            digest = source_digest(source)
            shadow_dir = Path(settings.lance_dir) / "structure" / "docling"
            shadow_dir.mkdir(parents=True)
            shadow = shadow_dir / f"manual-{digest}.json"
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
            )
            self.assertTrue(active_sidecar_path(settings, source).is_file())
            removed = delete_sidecars_for_source(settings.lance_dir, source)
            self.assertGreaterEqual(removed, 2)
            self.assertFalse(shadow.is_file())
            self.assertFalse(active_sidecar_path(settings, source).is_file())

    def test_drop_orphan_sidecars_removes_stale_shadows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            keep = settings.raw_docs_dir / "keep.pdf"
            keep.parent.mkdir(parents=True, exist_ok=True)
            keep.write_bytes(b"%PDF-1.4\n")
            keep_source = str(keep.resolve())
            keep_digest = source_digest(keep_source)
            stale_digest = source_digest("/docs/removed.pdf")
            shadow_dir = Path(settings.lance_dir) / "structure" / "docling"
            shadow_dir.mkdir(parents=True)
            keep_shadow = shadow_dir / f"keep-{keep_digest}.json"
            stale_shadow = shadow_dir / f"removed-{stale_digest}.json"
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


if __name__ == "__main__":
    unittest.main()
