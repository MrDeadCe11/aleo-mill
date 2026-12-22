"""PPTX slides."""

from __future__ import annotations

import re
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from grain.readers.builtin.docx import _xml_text
from grain.spans import normalize_source


def _slide_sort_key(name: str) -> tuple[int, str]:
    match = re.search(r"slide(\d+)\.xml$", name, re.IGNORECASE)
    return (int(match.group(1)) if match else 0, name)


def read_pptx(path: Path) -> list[dict]:
    source = normalize_source(path)
    pages: list[dict] = []
    with zipfile.ZipFile(path, "r") as zf:
        slides = sorted(
            (
                n
                for n in zf.namelist()
                if re.match(r"^ppt/slides/slide\d+\.xml$", n, re.IGNORECASE)
            ),
            key=_slide_sort_key,
        )
        for slide_num, member in enumerate(slides, 1):
            root = ET.fromstring(zf.read(member))
            paragraphs: list[str] = []
            for elem in root.iter():
                if elem.tag.rsplit("}", 1)[-1] == "p":
                    line = _xml_text(elem, "}t")
                    if line:
                        paragraphs.append(line)
            content = "\n\n".join(paragraphs).strip()
            if not content:
                continue
            pages.append({
                "path": source,
                "page_number": slide_num,
                "content": content,
            })
    return pages
