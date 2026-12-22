"""Legacy PDF extract via pypdf + Tesseract OCR fallback."""

from __future__ import annotations

import subprocess
from pathlib import Path

from pypdf import PdfReader

from grain.readers.builtin import ocr
from grain.spans import normalize_source


def page_image_count(page: object) -> int:
    try:
        images = getattr(page, "images", None)
        if images is not None:
            return len(list(images))
    except Exception:
        pass
    try:
        resources = page["/Resources"].get_object()  # type: ignore[index]
        xobject = resources.get("/XObject")
        if xobject is None:
            return 0
        xobject = xobject.get_object()
        return sum(
            1
            for key in xobject
            if xobject[key].get_object().get("/Subtype") == "/Image"
        )
    except Exception:
        return 0


def page_needs_ocr(page: object, text: str) -> bool:
    """True for blank pages and mixed native+image pages with thin text."""
    stripped = text.strip()
    if not stripped:
        return True
    images = page_image_count(page)
    if images <= 0:
        return False
    if len(stripped) < 120:
        return True
    try:
        box = page.mediabox  # type: ignore[attr-defined]
        area = float(box.width) * float(box.height)
        if area > 0 and (len(stripped) / area) < 0.00035:
            return True
    except Exception:
        pass
    return False


def read_pdf(path: Path) -> list[dict]:
    """Pages from one PDF. OCR blank pages and mixed native+image pages."""
    reader = PdfReader(str(path))
    source = normalize_source(path)
    pages = []
    ocr_available = ocr.ocr_tools_available()
    warned = False
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        page_number = index + 1
        if page_needs_ocr(page, text):
            if not ocr_available:
                if not text.strip():
                    if not warned:
                        print(f"skip ocr {path}: pdftoppm or tesseract not installed")
                        warned = True
                    continue
            else:
                try:
                    ocr_text = ocr.ocr_pdf_page(path, page_number)
                except (OSError, subprocess.CalledProcessError) as exc:
                    print(f"skip ocr {path} page {page_number}: {exc}")
                    ocr_text = ""
                if ocr_text.strip():
                    if not text.strip() or len(ocr_text.strip()) >= len(text.strip()):
                        text = ocr_text
                    else:
                        text = f"{text.rstrip()}\n\n{ocr_text.strip()}"
        if not text.strip():
            continue
        pages.append({
            "path": source,
            "page_number": page_number,
            "content": text,
        })
    return pages
