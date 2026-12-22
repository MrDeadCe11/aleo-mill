"""Always-on builtin extractors (no optional heavy PDF deps)."""

from __future__ import annotations

from grain.readers.builtin.csv import read_csv
from grain.readers.builtin.docx import read_docx
from grain.readers.builtin.epub import read_epub
from grain.readers.builtin.html import read_html
from grain.readers.builtin.image import read_image
from grain.readers.builtin.ocr import (
    tesseract_available,
    tesseract_file,
)
from grain.readers.builtin.pypdf import page_needs_ocr, read_pdf
from grain.readers.builtin.pptx import read_pptx
from grain.readers.builtin.text import read_text

TEXT_EXTENSIONS = frozenset({".txt", ".md"})
HTML_EXTENSIONS = frozenset({".html", ".htm", ".xhtml"})
CSV_EXTENSIONS = frozenset({".csv", ".tsv"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"})

SUPPORTED_EXTENSIONS = (
    frozenset({".pdf", ".epub", ".docx", ".pptx"})
    | TEXT_EXTENSIONS
    | HTML_EXTENSIONS
    | CSV_EXTENSIONS
    | IMAGE_EXTENSIONS
)

__all__ = [
    "CSV_EXTENSIONS",
    "HTML_EXTENSIONS",
    "IMAGE_EXTENSIONS",
    "SUPPORTED_EXTENSIONS",
    "TEXT_EXTENSIONS",
    "page_needs_ocr",
    "read_csv",
    "read_docx",
    "read_epub",
    "read_html",
    "read_image",
    "read_pdf",
    "read_pptx",
    "read_text",
    "tesseract_available",
    "tesseract_file",
]
