"""Phase 7: structure-aware chunking with window fallback."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from grain.ingest import (
    Ingestor,
    has_usable_structure,
    pack_structure_items,
    split_table_chunks,
)
from grain.readers import MillDocument, MillItem, register_reader, unregister_reader
from grain.store import open_store_for_write
from tests.test_reader_review import _StubEmbeddings, _temp_settings
from tests.test_store import _FakeEmbeddings, _settings


class _StructuredPdfReader:
    extensions = frozenset({".pdf"})
    id = "chunkpdf"

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
        source = str(path.resolve())
        condition = (
            "If the mixer is still energized, lock out the disconnect "
            "before opening the guard."
        )
        table = "\n".join(
            [
                "| Step | Action |",
                "| --- | --- |",
                "| 1 | Notify affected employees |",
                "| 2 | Shut down the mixer |",
                "| 3 | Isolate energy sources |",
                "| 4 | Apply locks and tags |",
                "| 5 | Verify zero energy |",
            ]
        )
        return MillDocument(
            source=source,
            reader_id=self.id,
            locator_type="page",
            items=(
                MillItem(
                    kind="heading",
                    text="Lockout procedure",
                    headings=("Safety", "Lockout procedure"),
                    locator=1,
                ),
                MillItem(
                    kind="paragraph",
                    text=condition,
                    headings=("Safety", "Lockout procedure"),
                    locator=1,
                ),
                MillItem(
                    kind="heading",
                    text="Startup",
                    headings=("Safety", "Startup"),
                    locator=1,
                ),
                MillItem(
                    kind="paragraph",
                    text="Clear the area and remove locks only after the work is complete.",
                    headings=("Safety", "Startup"),
                    locator=1,
                ),
                MillItem(
                    kind="table",
                    text=table,
                    headings=("Safety", "Startup"),
                    locator=1,
                ),
            ),
        )


class _ThinPdfReader:
    extensions = frozenset({".pdf"})
    id = "thinpdf"

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
        text = (
            "Page text without headings. " * 40
            + "\n\n"
            + "Second block of unstructured scan text. " * 40
        )
        return MillDocument(
            source=str(path.resolve()),
            reader_id=self.id,
            locator_type="page",
            items=(
                MillItem(
                    kind="paragraph",
                    text=text,
                    headings=(),
                    locator=1,
                ),
            ),
        )


class StructureChunkingTests(unittest.TestCase):
    def test_usable_structure_detects_headings_not_flat_pages(self) -> None:
        structured = (
            MillItem(kind="heading", text="Scope", headings=("Scope",), locator=1),
        )
        thin = (
            MillItem(kind="paragraph", text="Flat page.", headings=(), locator=1),
        )
        self.assertTrue(has_usable_structure(structured))
        self.assertFalse(has_usable_structure(thin))

    def test_heading_boundary_keeps_condition_with_clause(self) -> None:
        condition = (
            "If the mixer is still energized, lock out the disconnect "
            "before opening the guard."
        )
        items = (
            MillItem(
                kind="heading",
                text="Lockout procedure",
                headings=("Lockout procedure",),
                locator=1,
            ),
            MillItem(
                kind="paragraph",
                text=condition,
                headings=("Lockout procedure",),
                locator=1,
            ),
            MillItem(
                kind="heading",
                text="Startup",
                headings=("Startup",),
                locator=1,
            ),
            MillItem(
                kind="paragraph",
                text="Remove locks only after the work is complete.",
                headings=("Startup",),
                locator=1,
            ),
        )
        packed = pack_structure_items(items, size=200)
        texts = [text for text, _crumb in packed]
        self.assertTrue(any(condition in text for text in texts))
        mixed = [
            text
            for text in texts
            if "lock out the disconnect" in text and "Remove locks only" in text
        ]
        self.assertEqual(mixed, [])
        lockout = next(text for text in texts if condition in text)
        self.assertIn("Lockout procedure", lockout)

    def test_oversized_structured_item_uses_chunk_overlap(self) -> None:
        body = " ".join(f"token{i:02d}" for i in range(40))
        items = (
            MillItem(kind="paragraph", text=body, headings=("Scope",), locator=1),
        )
        packed = pack_structure_items(items, size=40, overlap=12)
        texts = [text for text, _crumb in packed]
        self.assertGreater(len(texts), 1)
        self.assertTrue(
            any(texts[0][-8:] in later for later in texts[1:]),
            texts,
        )

    def test_split_table_repeats_header(self) -> None:
        table = "\n".join(
            [
                "| Step | Action |",
                "| --- | --- |",
                "| 1 | Notify affected employees |",
                "| 2 | Shut down the mixer |",
                "| 3 | Isolate energy sources |",
                "| 4 | Apply locks and tags |",
            ]
        )
        chunks = split_table_chunks(table, size=70)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk.startswith("| Step | Action |"))
            self.assertIn("| --- | --- |", chunk)

    def test_unstructured_table_fallback_uses_chunk_overlap(self) -> None:
        body = " ".join(f"cell{i:02d}" for i in range(40))
        chunks = split_table_chunks(body, size=40, overlap=12)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(any(chunks[0][-8:] in later for later in chunks[1:]), chunks)

    def test_structured_ingest_emits_item_bounded_chunks(self) -> None:
        register_reader(_StructuredPdfReader())
        try:
            with tempfile.TemporaryDirectory() as tmp:
                settings = replace(
                    _temp_settings(Path(tmp)),
                    readers=("chunkpdf",),
                    readers_disable=(),
                    pdf_reader_fallback="",
                    chunk_size=120,
                    chunk_overlap=20,
                )
                pdf = settings.raw_docs_dir / "manual.pdf"
                pdf.write_bytes(b"%PDF-1.4\n")
                store = open_store_for_write(settings)
                wrote = Ingestor(
                    settings, embeddings=_StubEmbeddings(), store=store
                ).run(rebuild=True)
                self.assertGreater(wrote, 0)
                texts = [str(row["text"]) for row in store.iter_spans()]
                self.assertTrue(
                    any(
                        "If the mixer is still energized, lock out the disconnect"
                        in text
                        and "before opening the guard." in text
                        for text in texts
                    )
                )
                self.assertFalse(
                    any(
                        "before opening the guard." in text
                        and "remove locks only" in text.lower()
                        for text in texts
                    )
                )
                table_chunks = [text for text in texts if "| Step | Action |" in text]
                self.assertGreater(len(table_chunks), 1)
                header_chunks = [
                    chunk
                    for chunk in table_chunks
                    if chunk.startswith("| Step | Action |")
                ]
                self.assertGreaterEqual(len(header_chunks), 1)
                for chunk in table_chunks:
                    self.assertIn("| --- | --- |", chunk)
        finally:
            unregister_reader("chunkpdf")

    def test_thin_pdf_and_txt_still_ingest_with_window_fallback(self) -> None:
        register_reader(_ThinPdfReader())
        try:
            with tempfile.TemporaryDirectory() as tmp:
                settings = replace(
                    _temp_settings(Path(tmp)),
                    readers=("thinpdf",),
                    readers_disable=(),
                    pdf_reader_fallback="",
                    chunk_size=180,
                    chunk_overlap=20,
                )
                pdf = settings.raw_docs_dir / "scan.pdf"
                pdf.write_bytes(b"%PDF-1.4\n")
                note = settings.raw_docs_dir / "note.txt"
                note.write_text(
                    "Plain text note. " * 30 + "\n\n" + "Second paragraph. " * 30,
                    encoding="utf-8",
                )
                store = open_store_for_write(settings)
                wrote = Ingestor(
                    settings, embeddings=_StubEmbeddings(), store=store
                ).run(rebuild=True)
                self.assertGreater(wrote, 1)
                rows = list(store.iter_spans())
                sources = {Path(str(row["source"])).name for row in rows}
                self.assertEqual(sources, {"scan.pdf", "note.txt"})
                scan_chunks = [
                    row for row in rows if Path(str(row["source"])).name == "scan.pdf"
                ]
                note_chunks = [
                    row for row in rows if Path(str(row["source"])).name == "note.txt"
                ]
                self.assertGreater(len(scan_chunks), 1)
                self.assertGreater(len(note_chunks), 1)
                self.assertTrue(all(not row.get("headings") for row in scan_chunks))
                self.assertTrue(all(not row.get("headings") for row in note_chunks))
        finally:
            unregister_reader("thinpdf")

    def test_niosh_scan_still_ingests(self) -> None:
        import pymupdf
        from pypdf import PdfReader

        from grain.readers.builtin.ocr import ocr_tools_available

        self.assertTrue(ocr_tools_available(), "scan test needs pdftoppm and Tesseract")
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(
                _settings(Path(tmp)),
                readers=("pypdf",),
                readers_disable=(),
                pdf_reader_fallback="",
            )
            settings.raw_docs_dir.mkdir(parents=True, exist_ok=True)
            pdf = settings.raw_docs_dir / "scan-niosh.pdf"
            # Rasterize into a second PDF, discarding the original text layer.
            with pymupdf.open() as source, pymupdf.open() as scan:
                page = source.new_page(width=520, height=180)
                page.insert_text(
                    (32, 55), "Confined space entry procedure\n"
                    "Check oxygen before entering the tank.", fontsize=21,
                )
                image = page.get_pixmap(dpi=200)
                target = scan.new_page(width=520, height=180)
                target.insert_image(target.rect, pixmap=image)
                scan.save(pdf, deflate=True)
            self.assertFalse(PdfReader(pdf).pages[0].extract_text().strip())
            store = open_store_for_write(settings)
            wrote = Ingestor(
                settings, embeddings=_FakeEmbeddings(), store=store
            ).run(rebuild=True)
            self.assertGreater(wrote, 0)
            spans = list(store.iter_spans())
            self.assertTrue(spans)
            self.assertIn("oxygen", " ".join(row["text"] for row in spans).lower())


if __name__ == "__main__":
    unittest.main()
