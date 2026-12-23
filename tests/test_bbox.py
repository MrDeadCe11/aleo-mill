"""Phase 9: resolve() attaches on-demand page-local boxes from the sidecar."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from app.cli import app
from grain.bbox import attach_bboxes, boxes_for_chunk
from grain.ingest import Ingestor
from grain.readers import MillDocument, MillItem, register_reader, unregister_reader
from grain.readers.base import BBox
from grain.spans import to_span, to_span_ref
from grain.store import LanceStore
from mill.runtime import Mill, WarmupReport
from tests.test_reader_review import _StubEmbeddings, _temp_settings
from tests.test_store import _FakeEmbeddings, _settings

LOCKOUT_BOX = BBox(x=72.0, y=96.0, w=240.0, h=18.0, page_w=612.0, page_h=792.0)
CLAUSE_BOX = BBox(x=72.0, y=120.0, w=400.0, h=36.0, page_w=612.0, page_h=792.0)
STARTUP_BOX = BBox(x=72.0, y=200.0, w=380.0, h=24.0, page_w=612.0, page_h=792.0)


class _BoxedPdfReader:
    extensions = frozenset({".pdf"})
    id = "bboxpdf"

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
        return MillDocument(
            source=str(path.resolve()),
            reader_id=self.id,
            locator_type="page",
            items=(
                MillItem(
                    kind="heading",
                    text="Lockout procedure",
                    headings=("Safety", "Lockout procedure"),
                    locator=1,
                    bbox=LOCKOUT_BOX,
                    prov={"page": 1, "bbox": True},
                ),
                MillItem(
                    kind="paragraph",
                    text=(
                        "CLAUSE_LOCKOUT Isolate every energy source before "
                        "servicing the mixer and verify zero energy."
                    ),
                    headings=("Safety", "Lockout procedure"),
                    locator=1,
                    bbox=CLAUSE_BOX,
                    prov={"page": 1, "bbox": True},
                ),
                MillItem(
                    kind="heading",
                    text="Startup",
                    headings=("Safety", "Startup"),
                    locator=1,
                    bbox=STARTUP_BOX,
                    prov={"page": 1, "bbox": True},
                ),
                MillItem(
                    kind="paragraph",
                    text="STARTUP_ONLY Clear the area and remove locks after work.",
                    headings=("Safety", "Startup"),
                    locator=1,
                    bbox=STARTUP_BOX,
                    prov={"page": 1, "bbox": True},
                ),
            ),
        )


class BBoxLookupTests(unittest.TestCase):
    def test_boxes_follow_overlapping_items_only(self) -> None:
        items = _BoxedPdfReader().read(Path("/tmp/manual.pdf")).items
        boxes = boxes_for_chunk(
            "Lockout procedure\n\nCLAUSE_LOCKOUT Isolate every energy source "
            "before servicing the mixer and verify zero energy.",
            items,
            1,
        )
        self.assertIsNotNone(boxes)
        assert boxes is not None
        xs = {(box["x"], box["y"], box["w"], box["h"]) for box in boxes}
        self.assertIn((72.0, 96.0, 240.0, 18.0), xs)
        self.assertIn((72.0, 120.0, 400.0, 36.0), xs)
        self.assertNotIn((72.0, 200.0, 380.0, 24.0), xs)

    def test_missing_item_boxes_stay_null(self) -> None:
        items = (
            MillItem(kind="paragraph", text="Flat page text only.", locator=1),
        )
        self.assertIsNone(boxes_for_chunk("Flat page text only.", items, 1))

    def test_short_items_do_not_false_match_unrelated_chunks(self) -> None:
        short_box = BBox(x=10.0, y=10.0, w=8.0, h=8.0, page_w=612.0, page_h=792.0)
        items = (
            MillItem(kind="paragraph", text="1", locator=1, bbox=short_box),
            MillItem(kind="paragraph", text="Note", locator=1, bbox=short_box),
            MillItem(
                kind="paragraph",
                text="OSHA 1910.147 Note: lockout tagout isolates energy.",
                locator=1,
                bbox=CLAUSE_BOX,
            ),
        )
        boxes = boxes_for_chunk(
            "OSHA 1910.147 Note: lockout tagout isolates energy.",
            items,
            1,
        )
        self.assertEqual(boxes is not None and len(boxes), 1)
        assert boxes is not None
        self.assertEqual(boxes[0]["y"], 120.0)

    def test_oversized_prefixed_and_stripped_header_items_still_match(self) -> None:
        long_line = "Lockout energy isolation procedure " * 12
        items = (
            MillItem(
                kind="paragraph",
                text=long_line.strip(),
                locator=1,
                bbox=CLAUSE_BOX,
            ),
            MillItem(
                kind="paragraph",
                text="RUNNING HEADER\nKeep the lockbox key with the authorized employee.",
                locator=1,
                bbox=STARTUP_BOX,
            ),
        )
        prefixed_chunk = "Lockout\n\n" + long_line[:120].strip()
        boxes_a = boxes_for_chunk(prefixed_chunk, items, 1)
        self.assertIsNotNone(boxes_a)
        assert boxes_a is not None
        self.assertEqual(boxes_a[0]["y"], 120.0)

        stripped_chunk = "Keep the lockbox key with the authorized employee."
        boxes_b = boxes_for_chunk(stripped_chunk, items, 1)
        self.assertIsNotNone(boxes_b)
        assert boxes_b is not None
        self.assertEqual(boxes_b[0]["y"], 200.0)

    def test_page_zero_is_not_coerced_to_page_one(self) -> None:
        from grain.bbox import _page_of

        self.assertEqual(_page_of({"metadata": {"page": 0}}), 0)
        self.assertEqual(_page_of({"metadata": {}}), 1)


class BBoxResolveTests(unittest.TestCase):
    def test_structured_pdf_resolve_returns_sidecar_boxes(self) -> None:
        register_reader(_BoxedPdfReader())
        try:
            with tempfile.TemporaryDirectory() as tmp:
                settings = replace(
                    _temp_settings(Path(tmp)),
                    readers=("bboxpdf",),
                    readers_disable=(),
                    pdf_reader_fallback="",
                    chunk_size=200,
                    chunk_overlap=20,
                )
                pdf = settings.raw_docs_dir / "manual.pdf"
                pdf.write_bytes(b"%PDF-1.4\n")
                store = LanceStore(settings.lance_dir, settings.collection_name)
                Ingestor(
                    settings, embeddings=_StubEmbeddings(), store=store
                ).run(rebuild=True)
                rows = list(store.iter_spans())
                clause = next(row for row in rows if "CLAUSE_LOCKOUT" in str(row["text"]))
                mill = Mill(settings)
                mill._store = store
                hit = mill.resolve([str(clause["id"])])[0]
                self.assertIn("bbox", hit)
                self.assertIsInstance(hit["bbox"], list)
                self.assertTrue(hit["bbox"])
                clause_box = hit["bbox"][-1]
                self.assertEqual(clause_box["x"], 72.0)
                self.assertEqual(clause_box["y"], 120.0)
                self.assertEqual(clause_box["w"], 400.0)
                self.assertEqual(clause_box["h"], 36.0)
                self.assertEqual(clause_box["page_w"], 612.0)
                self.assertEqual(clause_box["page_h"], 792.0)
                span = to_span(hit)
                self.assertEqual(span["bbox"], hit["bbox"])
                ref = to_span_ref(hit)
                self.assertNotIn("bbox", ref)
                store_hit = store.resolve([str(clause["id"])])[0]
                self.assertNotIn("bbox", store_hit)
        finally:
            unregister_reader("bboxpdf")

    def test_thin_txt_resolve_bbox_is_null(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "note.txt").write_text(
                "OSHA 29 CFR 1910.147 requires lockout tagout before servicing.",
                encoding="utf-8",
            )
            store = LanceStore(settings.lance_dir, settings.collection_name)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            mill = Mill(settings)
            mill._store = store
            span_id = str(list(store.iter_spans())[0]["id"])
            hit = mill.resolve([span_id])[0]
            self.assertIn("bbox", hit)
            self.assertIsNone(hit["bbox"])
            self.assertIsNone(to_span(hit)["bbox"])
            self.assertNotIn("bbox", to_span_ref(hit))

    def test_missing_sidecar_is_null_not_invented(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            hit = {
                "id": "deadbeefcafebabe",
                "text": "Isolate every energy source.",
                "metadata": {"source": str(Path(tmp) / "missing.pdf"), "page": 1},
            }
            out = attach_bboxes([hit], settings)
            self.assertIsNone(out[0]["bbox"])


class BBoxCliTests(unittest.TestCase):
    def test_resolve_json_includes_explicit_bbox(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            mill = Mill(settings)
            mill.resolve = MagicMock(  # type: ignore[method-assign]
                return_value=[
                    {
                        "id": "deadbeefcafebabe",
                        "text": "LOTO isolates energy.",
                        "bbox": None,
                        "metadata": {"source": "/raw/osha.pdf", "page": 2},
                    }
                ]
            )
            report = WarmupReport(index_ok=True)
            with patch("app.cli.open_mill", return_value=(mill, report)):
                result = runner.invoke(app, ["resolve", "deadbeefcafebabe", "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        payload = json.loads(result.stdout)
        self.assertIn("bbox", payload["spans"][0])
        self.assertIsNone(payload["spans"][0]["bbox"])


if __name__ == "__main__":
    unittest.main()
