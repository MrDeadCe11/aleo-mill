"""Document readers for txt, md, html, docx, pptx, csv, and OCR images."""

from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch
import zipfile
from pathlib import Path

from grain.ingest import corpus_files
from grain.readers import (
    read_csv,
    read_document,
    read_docx,
    read_html,
    read_image,
    read_pptx,
    read_text,
)


class ReaderTests(unittest.TestCase):
    def test_text_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "notes.md"
            p.write_text("# Safety\n\nAlways wear eye protection.", encoding="utf-8")
            pages = read_document(p)
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["page_number"], 1)
        self.assertIn("Always wear eye protection.", pages[0]["content"])

    def test_html_strips_script_and_style(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sop.html"
            p.write_text(
                "<html><head><style>.x{}</style></head>"
                "<body><h1>SOP 12</h1><script>alert(1)</script>"
                "<p>Shut off main valve.</p></body></html>",
                encoding="utf-8",
            )
            pages = read_html(p)
        self.assertEqual(len(pages), 1)
        self.assertIn("SOP 12", pages[0]["content"])
        self.assertIn("Shut off main valve.", pages[0]["content"])
        self.assertNotIn("alert(1)", pages[0]["content"])

    def test_docx_paragraphs_and_table(self):
        doc_xml = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Lockout Procedure</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Step</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Action</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>1</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Disconnect power</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "proc.docx"
            with zipfile.ZipFile(p, "w") as zf:
                zf.writestr("word/document.xml", doc_xml)
            pages = read_docx(p)
        self.assertEqual(len(pages), 1)
        self.assertIn("Lockout Procedure", pages[0]["content"])
        self.assertIn("1 | Disconnect power", pages[0]["content"])

    def test_pptx_slides_ordered_numerically(self):
        slide = lambda text: (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f"<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
            "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "deck.pptx"
            with zipfile.ZipFile(p, "w") as zf:
                zf.writestr("ppt/slides/slide10.xml", slide("Slide Ten"))
                zf.writestr("ppt/slides/slide2.xml", slide("Slide Two"))
                zf.writestr("ppt/slides/slide1.xml", slide("Slide One"))
            pages = read_pptx(p)
        self.assertEqual([pg["content"] for pg in pages], ["Slide One", "Slide Two", "Slide Ten"])
        self.assertEqual([pg["page_number"] for pg in pages], [1, 2, 3])

    def test_csv_preserves_headers_per_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "limits.csv"
            p.write_text("Chemical,PEL\nAmmonia,50 ppm\nChlorine,1 ppm\n", encoding="utf-8")
            pages = read_csv(p)
        self.assertEqual(len(pages), 1)
        self.assertIn("Chemical: Ammonia; PEL: 50 ppm", pages[0]["content"])
        self.assertIn("Chemical: Chlorine; PEL: 1 ppm", pages[0]["content"])

    def test_image_uses_tesseract(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sign.jpg"
            p.write_bytes(b"\xff\xd8\xff")
            with (
                patch(
                    "grain.readers.builtin.ocr.tesseract_available",
                    return_value=True,
                ),
                patch(
                    "grain.readers.builtin.ocr.tesseract_file",
                    return_value="DANGER HIGH VOLTAGE\n",
                ),
            ):
                pages = read_image(p)
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["content"], "DANGER HIGH VOLTAGE")

    def test_corpus_files_discovers_all_supported_extensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["a.pdf", "b.epub", "c.txt", "d.md", "e.docx", "f.pptx", "g.csv", "h.jpg", "skip.bin"]:
                (root / name).write_bytes(b"x")
            found = [p.name for p in corpus_files(root)]
        self.assertNotIn("skip.bin", found)
        self.assertEqual(
            found,
            ["a.pdf", "b.epub", "c.txt", "d.md", "e.docx", "f.pptx", "g.csv", "h.jpg"],
        )


if __name__ == "__main__":
    unittest.main()
