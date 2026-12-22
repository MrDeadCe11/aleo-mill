"""EPUB spine chapters."""

from __future__ import annotations

import posixpath
from pathlib import Path
from urllib.parse import unquote
import xml.etree.ElementTree as ET
import zipfile

from grain.readers.builtin.html import xhtml_to_text
from grain.spans import normalize_source


def _epub_spine_members(zf: zipfile.ZipFile) -> list[str]:
    names = set(zf.namelist())
    opf_path: str | None = None
    if "META-INF/container.xml" in names:
        try:
            root = ET.fromstring(zf.read("META-INF/container.xml"))
            for elem in root.iter():
                if elem.tag.endswith("rootfile") and elem.attrib.get("full-path"):
                    opf_path = elem.attrib["full-path"]
                    break
        except ET.ParseError:
            opf_path = None
    if opf_path is None:
        opf_path = next((n for n in sorted(names) if n.lower().endswith(".opf")), None)

    members: list[str] = []
    if opf_path and opf_path in names:
        try:
            opf = ET.fromstring(zf.read(opf_path))
            opf_dir = posixpath.dirname(opf_path)
            manifest: dict[str, tuple[str, str]] = {}
            for elem in opf.iter():
                if elem.tag.endswith("item"):
                    item_id = elem.attrib.get("id")
                    href = elem.attrib.get("href")
                    media = elem.attrib.get("media-type", "")
                    if item_id and href:
                        manifest[item_id] = (href, media)
            for elem in opf.iter():
                if elem.tag.endswith("itemref"):
                    idref = elem.attrib.get("idref")
                    if not idref or idref not in manifest:
                        continue
                    href, media = manifest[idref]
                    if media and "html" not in media and "xml" not in media:
                        continue
                    rel = unquote(href.split("#", 1)[0])
                    member = posixpath.normpath(posixpath.join(opf_dir, rel)).lstrip("/")
                    if member in names and member not in members:
                        members.append(member)
        except ET.ParseError:
            members = []

    if not members:
        members = sorted(
            n for n in names if n.lower().endswith((".xhtml", ".html", ".htm"))
        )
    return members


def read_epub(path: Path) -> list[dict]:
    """Chapters from one EPUB. `page_number` is the 1-based spine chapter index."""
    source = normalize_source(path)
    pages: list[dict] = []
    with zipfile.ZipFile(path, "r") as zf:
        for chapter_num, member in enumerate(_epub_spine_members(zf), 1):
            raw = zf.read(member).decode("utf-8", errors="replace")
            text = xhtml_to_text(raw)
            if not text:
                continue
            pages.append({
                "path": source,
                "page_number": chapter_num,
                "content": text,
            })
    return pages
