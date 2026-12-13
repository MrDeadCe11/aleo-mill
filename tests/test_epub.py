"""EPUB extraction, discovery, and chunking (stdlib only)."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from grain.ingest import corpus_files, read_document, read_epub


def _make_epub(dest: Path) -> None:
    container = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"""
    opf = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <manifest>
    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
    <item id="css" href="style.css" media-type="text/css"/>
  </manifest>
  <spine>
    <itemref idref="ch1"/>
    <itemref idref="ch2"/>
  </spine>
</package>"""
    ch1 = """<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>Ignored Title</title><style>body { color: red; }</style></head>
<body>
  <h1>Chapter 1: Lockout</h1>
  <p>Isolate all hazardous energy sources before servicing.</p>
</body></html>"""
    ch2 = """<html xmlns="http://www.w3.org/1999/xhtml">
<body>
  <h2>Chapter 2: Verification</h2>
  <p>Verify zero energy state before starting work.</p>
</body></html>"""
    with zipfile.ZipFile(dest, "w") as zf:
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/style.css", "body {}")
        zf.writestr("OEBPS/ch1.xhtml", ch1)
        zf.writestr("OEBPS/ch2.xhtml", ch2)


class EpubTests(unittest.TestCase):
    def test_corpus_files_finds_pdf_and_epub(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.pdf").write_bytes(b"%PDF")
            (root / "b.epub").write_bytes(b"PK")
            (root / "notes.txt").write_text("ignore", encoding="utf-8")
            found = [p.name for p in corpus_files(root)]
        self.assertEqual(found, ["a.pdf", "b.epub"])

    def test_read_epub_extracts_spine_chapters_without_styles(self):
        with tempfile.TemporaryDirectory() as tmp:
            epub = Path(tmp) / "manual.epub"
            _make_epub(epub)
            pages = read_epub(epub)
        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0]["page_number"], 1)
        self.assertIn("Chapter 1: Lockout", pages[0]["content"])
        self.assertIn("Isolate all hazardous energy sources", pages[0]["content"])
        self.assertNotIn("color: red", pages[0]["content"])
        self.assertNotIn("Ignored Title", pages[0]["content"])
        self.assertEqual(pages[1]["page_number"], 2)
        self.assertIn("Verify zero energy state", pages[1]["content"])

    def test_read_document_dispatches_epub(self):
        with tempfile.TemporaryDirectory() as tmp:
            epub = Path(tmp) / "book.epub"
            _make_epub(epub)
            pages = read_document(epub)
        self.assertEqual(len(pages), 2)


if __name__ == "__main__":
    unittest.main()
