"""Plain text or Markdown (.txt, .md)."""

from __future__ import annotations

from pathlib import Path

from grain.spans import normalize_source


def read_text(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [{"path": normalize_source(path), "page_number": 1, "content": text}]
