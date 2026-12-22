"""HTML/XHTML extraction."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from grain.spans import normalize_source

_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "blockquote",
        "li",
        "tr",
        "br",
        "hr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
    }
)
_SKIP_TAGS = frozenset({"script", "style", "head"})


class _XHTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._chunks.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._chunks.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def text(self) -> str:
        raw = "".join(self._chunks)
        paragraphs = [
            re.sub(r"[ \t]+", " ", part).strip()
            for part in re.split(r"\n{2,}", raw)
        ]
        return "\n\n".join(p for p in paragraphs if p)


def xhtml_to_text(raw: str) -> str:
    parser = _XHTMLTextExtractor()
    parser.feed(raw)
    parser.close()
    return parser.text()


def read_html(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    text = xhtml_to_text(raw)
    if not text:
        return []
    return [{"path": normalize_source(path), "page_number": 1, "content": text}]
