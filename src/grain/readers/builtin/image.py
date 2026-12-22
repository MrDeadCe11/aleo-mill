"""Standalone image OCR via Tesseract."""

from __future__ import annotations

import subprocess
from pathlib import Path

from grain.readers.builtin import ocr
from grain.spans import normalize_source


def read_image(path: Path) -> list[dict]:
    if not ocr.tesseract_available():
        print(f"skip ocr {path}: tesseract not installed")
        return []
    try:
        text = ocr.tesseract_file(path).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"skip ocr {path}: {exc}")
        return []
    if not text:
        return []
    return [{"path": normalize_source(path), "page_number": 1, "content": text}]
