"""DOCX paragraphs and table rows."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from grain.spans import normalize_source


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_text(elem: ET.Element, text_tag_suffix: str) -> str:
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        if _local_tag(node.tag) in {"del", "moveFrom"}:
            return
        if node.tag.endswith(text_tag_suffix) and node.text:
            parts.append(node.text)
        for child in node:
            walk(child)

    walk(elem)
    return "".join(parts).strip()


def read_docx(path: Path) -> list[dict]:
    source = normalize_source(path)
    blocks: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return []
        root = ET.fromstring(zf.read("word/document.xml"))
        body = next((el for el in root if el.tag.endswith("}body") or el.tag == "body"), root)
        for child in body:
            tag = _local_tag(child.tag)
            if tag == "p":
                line = _xml_text(child, "}t")
                if line:
                    blocks.append(line)
            elif tag == "tbl":
                for row in child:
                    if _local_tag(row.tag) != "tr":
                        continue
                    cells = [
                        _xml_text(cell, "}t")
                        for cell in row
                        if _local_tag(cell.tag) == "tc"
                    ]
                    row_text = " | ".join(c for c in cells if c)
                    if row_text:
                        blocks.append(row_text)
    content = "\n\n".join(blocks).strip()
    if not content:
        return []
    return [{"path": source, "page_number": 1, "content": content}]
