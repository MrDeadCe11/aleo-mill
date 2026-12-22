"""Phase 0: MillDocument schema, DocumentReader registry, thin wrap round-trip."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from grain.readers import (
    BBOX_ORIGIN,
    MillDocument,
    MillItem,
    get_reader,
    list_readers,
    mill_document_to_pages,
    pages_to_document,
    read_document,
    read_mill_document,
    reader_for_path,
    register_reader,
    unregister_reader,
)
from grain.readers.base import BBox, FunctionReader
from mill.stamp import index_stamp_for
from mill.version import INDEX_VERSION
from mill.config import Settings


class ReaderContractTests(unittest.TestCase):
    def test_bbox_origin_is_top_left(self):
        self.assertEqual(BBOX_ORIGIN, "top-left")

    def test_index_version_is_shared(self):
        self.assertTrue(INDEX_VERSION)
        settings = Settings(
            openai_base_url="http://127.0.0.1:9/v1",
            openai_api_key="x",
            llm_model="dummy",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            raw_docs_dir=Path("/tmp"),
            collection_name="corpus",
            top_k=5,
            min_cosine=0.1,
            chunk_size=400,
            chunk_overlap=40,
            llm_temperature=0.0,
            llm_max_tokens=64,
            llm_thinking_budget=None,
            context_window=None,
            allow_external_calls=False,
            embedding_refresh=False,
        )
        self.assertEqual(index_stamp_for(settings)["index_version"], INDEX_VERSION)

    def test_thin_wrap_round_trip_preserves_page_text(self):
        pages = [
            {"path": "/tmp/a.txt", "page_number": 1, "content": "Alpha line\n\nBeta line"},
            {"path": "/tmp/a.txt", "page_number": 2, "content": "Gamma"},
        ]
        doc = pages_to_document("/tmp/a.txt", pages, reader_id="text", locator_type="page")
        self.assertEqual(doc.reader_id, "text")
        self.assertEqual(len(doc.items), 2)
        self.assertEqual(doc.items[0].kind, "paragraph")
        self.assertEqual(doc.items[0].headings, ())
        self.assertIsNone(doc.items[0].bbox)
        flat = mill_document_to_pages(doc)
        self.assertEqual([p["content"] for p in flat], [p["content"] for p in pages])
        self.assertEqual([p["page_number"] for p in flat], [1, 2])

    def test_mill_item_rejects_unknown_kind(self):
        with self.assertRaises(ValueError):
            MillItem(kind="chapter", text="x")

    def test_registry_lists_builtin_readers(self):
        ids = {r.id for r in list_readers()}
        for expected in ("pypdf", "epub", "text", "html", "docx", "pptx", "csv", "image"):
            self.assertIn(expected, ids)
        self.assertTrue(get_reader("pypdf").available())
        preferred_pdf = reader_for_path("manual.pdf")
        self.assertIn(".pdf", preferred_pdf.extensions)
        self.assertTrue(preferred_pdf.available())
        self.assertEqual(reader_for_path("notes.md").id, "text")

    def test_read_mill_document_txt_then_pages_match_read_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sop.txt"
            path.write_text("Wear gloves before service.", encoding="utf-8")
            doc = read_mill_document(path)
            pages = read_document(path)
        self.assertIsInstance(doc, MillDocument)
        self.assertEqual(doc.reader_id, "text")
        self.assertEqual(len(doc.items), 1)
        self.assertEqual(doc.items[0].headings, ())
        self.assertEqual(pages[0]["content"], "Wear gloves before service.")
        self.assertEqual(mill_document_to_pages(doc)[0]["content"], pages[0]["content"])

    def test_register_reader_overrides_lookup(self):
        class _Stub:
            id = "stub-phase0"
            extensions = frozenset({".stub0"})

            def available(self) -> bool:
                return True

            def read(self, path: Path) -> MillDocument:
                return MillDocument(
                    source=str(path),
                    reader_id=self.id,
                    locator_type="page",
                    items=(MillItem(kind="paragraph", text="stub"),),
                )

        register_reader(_Stub())
        self.addCleanup(unregister_reader, "stub-phase0")
        self.assertEqual(get_reader("stub-phase0").id, "stub-phase0")

    def test_index_stamp_has_structure_and_reader(self):
        settings = Settings(
            openai_base_url="http://127.0.0.1:9/v1",
            openai_api_key="x",
            llm_model="dummy",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            raw_docs_dir=Path("/tmp"),
            collection_name="corpus",
            top_k=5,
            min_cosine=0.1,
            chunk_size=400,
            chunk_overlap=40,
            llm_temperature=0.0,
            llm_max_tokens=64,
            llm_thinking_budget=None,
            context_window=None,
            allow_external_calls=False,
            embedding_refresh=False,
        )
        stamp = index_stamp_for(settings)
        self.assertEqual(stamp["index_version"], INDEX_VERSION)
        self.assertEqual(stamp["readers"], [])
        self.assertEqual(stamp["pdf_reader_fallback"], "pypdf")
        self.assertNotIn("structure_version", stamp)
        self.assertNotIn("hygiene_version", stamp)
        self.assertNotIn("normalizer_version", stamp)

    def test_bbox_fields_are_mill_only(self):
        box = BBox(x=1.0, y=2.0, w=3.0, h=4.0, page_w=612.0, page_h=792.0)
        item = MillItem(kind="figure", text="", locator=1, bbox=box)
        self.assertEqual(item.bbox.origin if hasattr(item.bbox, "origin") else BBOX_ORIGIN, "top-left")
        self.assertEqual(item.bbox.x, 1.0)

    def test_function_reader_emits_mill_document(self):
        def extract(path: Path) -> list[dict]:
            return [{"path": str(path), "page_number": 1, "content": "hello"}]

        reader = FunctionReader(
            id="fn",
            extensions=frozenset({".fn"}),
            locator_type="page",
            extract=extract,
        )
        doc = reader.read(Path("/tmp/x.fn"))
        self.assertEqual(doc.items[0].text, "hello")
        self.assertIsNone(doc.items[0].bbox)


if __name__ == "__main__":
    unittest.main()
