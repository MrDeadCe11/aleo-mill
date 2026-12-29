"""Tesseract / pdftoppm helpers shared by PDF fallback and image readers."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from grain.procenv import child_env


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def ocr_tools_available() -> bool:
    return shutil.which("pdftoppm") is not None and tesseract_available()


def tesseract_file(path: Path) -> str:
    result = subprocess.run(
        ["tesseract", str(path), "stdout", "-l", "eng"],
        check=True,
        capture_output=True,
        text=True,
        env=child_env(),
    )
    return result.stdout


def ocr_pdf_page(path: Path, page_number: int) -> str:
    """Rasterize one 1-based PDF page and read it with Tesseract."""
    from grain.readers.timed import scratch_directory

    with scratch_directory("mill-ocr-") as tmp:
        prefix = str(Path(tmp) / "page")
        subprocess.run(
            [
                "pdftoppm",
                "-f",
                str(page_number),
                "-l",
                str(page_number),
                "-png",
                "-r",
                "200",
                str(path),
                prefix,
            ],
            check=True,
            capture_output=True,
            env=child_env(),
        )
        images = sorted(Path(tmp).glob("page*.png"))
        if not images:
            return ""
        return tesseract_file(images[0])
