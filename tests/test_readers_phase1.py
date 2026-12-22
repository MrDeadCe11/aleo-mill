"""Phase 1: builtin split, optional module availability, enable/disable."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from grain.readers import (
    MillDocument,
    MillItem,
    enabled_readers_for_path,
    get_reader,
    list_readers,
    parse_reader_ids,
    read_mill_document,
    reader_state,
    register_reader,
    unregister_reader,
)
from grain.readers.mapping import (
    bbox_from_xyxy,
    items_from_page_boxes,
    markdown_to_items,
    push_heading,
)
from mill.version import INDEX_VERSION

SEED_PDF = Path("data/raw/osha/osha3075-controlling-electrical-hazards.pdf")


class ReaderPhase1Tests(unittest.TestCase):
    def test_index_version_is_present(self):
        self.assertTrue(INDEX_VERSION)

    def test_optional_pdf_modules_registered(self):
        ids = {r.id for r in list_readers()}
        for expected in (
            "pypdf",
            "pymupdf4llm",
            "docling",
            "unstructured",
            "marker",
            "mineru",
        ):
            self.assertIn(expected, ids)

    def test_optional_unavailable_when_dep_missing(self):
        for reader_id in ("pymupdf4llm", "docling", "unstructured", "marker", "mineru"):
            reader = get_reader(reader_id)
            if not reader.available():
                self.assertEqual(
                    reader_state(reader, disabled=set(), allow=None),
                    "unavailable",
                )

    def test_disable_drops_reader_without_unregistering(self):
        enabled = enabled_readers_for_path(
            "manual.pdf", disable_raw="pypdf", readers_raw=""
        )
        self.assertNotIn("pypdf", [r.id for r in enabled])
        self.assertIn("pypdf", {r.id for r in list_readers()})

    def test_allow_list_pdf_prefix(self):
        self.assertEqual(parse_reader_ids(".pdf:pypdf,docling"), ("pypdf", "docling"))
        enabled = enabled_readers_for_path(
            "manual.pdf", readers_raw=".pdf:pypdf", disable_raw=""
        )
        self.assertEqual([r.id for r in enabled], ["pypdf"])

    def test_pdf_allow_list_does_not_disable_txt(self):
        enabled = enabled_readers_for_path(
            "sop.txt", readers_raw=".pdf:pypdf", disable_raw=""
        )
        self.assertEqual([r.id for r in enabled], ["text"])
        enabled = enabled_readers_for_path(
            "sop.txt", readers_raw="pypdf", disable_raw=""
        )
        self.assertEqual([r.id for r in enabled], ["text"])

    def test_txt_still_reads_via_builtin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sop.txt"
            path.write_text("Isolate energy.", encoding="utf-8")
            doc = read_mill_document(path, readers_raw="", disable_raw="")
        self.assertEqual(doc.reader_id, "text")
        self.assertIn("Isolate energy.", doc.items[0].text)

    def test_markdown_headings_become_mill_headings(self):
        items = markdown_to_items("# Scope\n\nBody text.", locator=1)
        kinds = [i.kind for i in items]
        self.assertIn("heading", kinds)
        self.assertEqual(items[0].headings, ("Scope",))

    def test_bbox_bottom_left_converts_to_top_left(self):
        box = bbox_from_xyxy(10, 20, 30, 50, page_h=100, origin="bottom-left")
        self.assertIsNotNone(box)
        assert box is not None
        self.assertEqual(box.y, 50.0)
        self.assertEqual(box.h, 30.0)

    def test_bbox_bottom_left_without_page_h_is_none(self):
        self.assertIsNone(
            bbox_from_xyxy(10, 80, 30, 50, origin="bottom-left")
        )

    def test_empty_txt_returns_empty_mill_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blank.txt"
            path.write_text("   \n", encoding="utf-8")
            doc = read_mill_document(path, readers_raw="", disable_raw="")
        self.assertEqual(doc.reader_id, "text")
        self.assertEqual(doc.items, ())

    def test_heading_crumb_replaces_leaf_without_level(self):
        crumb = push_heading([], "One")
        crumb = push_heading(crumb, "Two")
        self.assertEqual(crumb, ["Two"])
        crumb = push_heading([], "A", 1)
        crumb = push_heading(crumb, "B", 2)
        crumb = push_heading(crumb, "C", 1)
        self.assertEqual(crumb, ["C"])

    def test_page_boxes_skip_underscore_headers(self):
        items = items_from_page_boxes(
            "Header\n\nBody",
            [
                {"class": "page_header", "text": "Header", "bbox": [0, 0, 10, 10]},
                {"class": "text", "text": "Body", "bbox": [0, 20, 10, 40]},
            ],
            locator=1,
        )
        self.assertEqual([i.text for i in items], ["Body"])

    def test_config_selects_pypdf(self):
        enabled = enabled_readers_for_path(
            "a.pdf", readers_raw="docling,pypdf", disable_raw=""
        )
        ids = [r.id for r in enabled]
        self.assertIn("pypdf", ids)
        if get_reader("docling").available():
            self.assertEqual(ids[0], "docling")
        else:
            self.assertEqual(ids, ["pypdf"])

    def test_legacy_pypdf_emits_mill_structure_for_seed_pdf(self):
        if not SEED_PDF.is_file():
            self.skipTest("seed PDF missing")
        doc = read_mill_document(
            SEED_PDF, readers_raw=".pdf:pypdf", disable_raw="", fallback="pypdf"
        )
        self.assertEqual(doc.reader_id, "pypdf")
        self.assertGreater(len(doc.items), 0)
        self.assertTrue(any(item.text.strip() for item in doc.items))
        self.assertEqual(doc.readers_ran, ("pypdf",))

    def test_sequential_stubs_and_fallback(self):
        ran: list[str] = []

        class _Fail:
            id = "failpdf"
            extensions = frozenset({".pdf"})

            def available(self) -> bool:
                return True

            def read(self, path: Path) -> MillDocument:
                ran.append(self.id)
                raise RuntimeError("boom")

        class _Ok:
            id = "okpdf"
            extensions = frozenset({".pdf"})

            def available(self) -> bool:
                return True

            def read(self, path: Path) -> MillDocument:
                ran.append(self.id)
                return MillDocument(
                    source=str(path),
                    reader_id=self.id,
                    locator_type="page",
                    items=(MillItem(kind="paragraph", text="ok"),),
                )

        register_reader(_Fail())
        register_reader(_Ok())
        self.addCleanup(unregister_reader, "failpdf")
        self.addCleanup(unregister_reader, "okpdf")

        doc = read_mill_document(
            "manual.pdf",
            readers_raw=".pdf:failpdf,okpdf",
            disable_raw="",
            fallback="pypdf",
        )
        self.assertEqual(ran, ["failpdf", "okpdf"])
        self.assertEqual(doc.reader_id, "okpdf")
        self.assertEqual(doc.fallback_from, "failpdf")
        self.assertEqual(doc.readers_ran, ("okpdf",))

        ran.clear()
        if not SEED_PDF.is_file():
            self.skipTest("seed PDF missing")
        doc = read_mill_document(
            SEED_PDF,
            readers_raw=".pdf:okpdf",
            disable_raw="",
            fallback="pypdf",
        )
        self.assertEqual(ran, ["okpdf"])
        self.assertEqual(doc.reader_id, "okpdf")
        self.assertEqual(doc.fallback_from, "")

    def test_disabled_fallback_is_not_used(self):
        with self.assertRaises(RuntimeError):
            read_mill_document(
                "manual.pdf",
                readers_raw="",
                disable_raw="pypdf,docling,marker,mineru,unstructured,pymupdf4llm",
                fallback="pypdf",
            )

    def test_unavailable_allow_list_records_fallback_from(self):
        if get_reader("docling").available():
            self.skipTest("docling installed")
        if not SEED_PDF.is_file():
            self.skipTest("seed PDF missing")
        doc = read_mill_document(
            SEED_PDF,
            readers_raw=".pdf:docling",
            disable_raw="",
            fallback="pypdf",
        )
        self.assertEqual(doc.reader_id, "pypdf")
        self.assertEqual(doc.fallback_from, "docling")

    def test_docling_seed_pdf_when_installed(self):
        if not get_reader("docling").available():
            self.skipTest("docling not installed")
        if not SEED_PDF.is_file():
            self.skipTest("seed PDF missing")
        doc = get_reader("docling").read(SEED_PDF)
        self.assertEqual(doc.reader_id, "docling")
        self.assertGreater(len(doc.items), 0)

    def test_marker_pagination_and_markdown_tables(self):
        from grain.readers.marker import split_marker_pages

        md = (
            "\n\n{0}------------------------------------------------\n\n"
            "# Scope\n\n| Col | Val |\n| --- | --- |\n| A | 1 |\n"
            "\n\n{1}------------------------------------------------\n\n"
            "Page two text."
        )
        pages = split_marker_pages(md)
        self.assertEqual([p for p, _ in pages], [1, 2])
        items_p1 = markdown_to_items(pages[0][1], locator=1)
        self.assertEqual([i.kind for i in items_p1], ["heading", "table"])
        self.assertIn("A", items_p1[1].text)
        # Unpaginated fallback lands on page 1.
        self.assertEqual(split_marker_pages("Plain text"), [(1, "Plain text")])

    def test_mineru_extracts_tables_lists_and_skips_running_headers(self):
        from grain.readers.mineru import _mineru_items

        payload = [
            {"type": "header", "text": "Running Header", "page_idx": 0},
            {"type": "text", "text": "Chemical Limits", "text_level": 1, "page_idx": 0},
            {
                "type": "table",
                "table_caption": ["Table 1"],
                "table_body": "<table><tr><th>Chem</th><th>PEL</th></tr><tr><td>Cl2</td><td>1 ppm</td></tr></table>",
                "page_idx": 0,
            },
            {"type": "list", "list_items": ["Item one", "Item two"], "page_idx": 1},
            {"type": "page_footnote", "text": "Note A", "page_idx": 1},
            {"type": "footer", "text": "Page 2", "page_idx": 1},
        ]
        items = _mineru_items(payload)
        self.assertEqual([i.kind for i in items], ["heading", "table", "list", "footnote"])
        self.assertEqual([i.locator for i in items], [1, 1, 2, 2])
        self.assertIn("Cl2 | 1 ppm", items[1].text)
        self.assertIn("Table 1", items[1].text)
        self.assertIn("Item one", items[2].text)


if __name__ == "__main__":
    unittest.main()
