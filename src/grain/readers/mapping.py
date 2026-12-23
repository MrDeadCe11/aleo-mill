"""Map vendor / markdown output into Mill items. No vendor types leave this module."""

from __future__ import annotations

import re
from typing import Any

from grain.readers.base import BBox, MillItem

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_TABLE_SEP_RE = re.compile(
    r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+(?:\s*:?-{3,}:?\s*)?\|?\s*$"
)
_CLASS_KIND = {
    "section-header": "heading",
    "title": "heading",
    "text": "paragraph",
    "paragraph": "paragraph",
    "list-item": "list",
    "table": "table",
    "picture": "figure",
    "image": "figure",
    "caption": "paragraph",
    "page-header": "other",
    "page-footer": "other",
    "footnote": "footnote",
}


def bbox_from_xyxy(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    page_w: float | None = None,
    page_h: float | None = None,
    origin: str = "top-left",
) -> BBox | None:
    """Convert an (x0,y0,x1,y1) box into Mill top-left origin.

    Bottom-left boxes without page height cannot be converted; return None
    rather than emit wrong-origin geometry.
    """
    left, right = (x0, x1) if x0 <= x1 else (x1, x0)
    if origin == "bottom-left":
        if page_h is None:
            return None
        top = page_h - max(y0, y1)
        bottom = page_h - min(y0, y1)
        y = top
        h = max(0.0, bottom - top)
    else:
        top, bottom = (y0, y1) if y0 <= y1 else (y1, y0)
        y = top
        h = max(0.0, bottom - top)
    return BBox(
        x=left,
        y=y,
        w=max(0.0, right - left),
        h=h,
        page_w=page_w,
        page_h=page_h,
    )


def markdown_to_items(
    text: str,
    *,
    locator: int,
    locator_type: str = "page",
    headings: tuple[str, ...] = (),
) -> list[MillItem]:
    """Split markdown-ish text on ATX headings. Does not invent headings."""
    items: list[MillItem] = []
    crumb = list(headings)
    buf: list[str] = []

    def flush(kind: str = "paragraph") -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        items.append(
            MillItem(
                kind=kind,
                text=body,
                headings=tuple(crumb),
                locator=locator,
                locator_type=locator_type,
            )
        )

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        match = _HEADING_RE.match(line)
        if match:
            flush()
            title = match.group(2).strip()
            level = len(match.group(1))
            crumb = crumb[: level - 1] + [title]
            items.append(
                MillItem(
                    kind="heading",
                    text=title,
                    headings=tuple(crumb),
                    locator=locator,
                    locator_type=locator_type,
                )
            )
            i += 1
            continue
        if (
            i + 1 < len(lines)
            and "|" in line
            and "|" in lines[i + 1]
            and _TABLE_SEP_RE.match(lines[i + 1])
        ):
            flush()
            tbl = [line, lines[i + 1]]
            i += 2
            while i < len(lines) and lines[i].strip() and "|" in lines[i]:
                tbl.append(lines[i])
                i += 1
            items.append(
                MillItem(
                    kind="table",
                    text="\n".join(tbl).strip(),
                    headings=tuple(crumb),
                    locator=locator,
                    locator_type=locator_type,
                )
            )
            continue
        buf.append(line)
        i += 1
    flush()
    if not items and text.strip():
        items.append(
            MillItem(
                kind="paragraph",
                text=text.strip(),
                headings=headings,
                locator=locator,
                locator_type=locator_type,
            )
        )
    return items


def label_key(label: object) -> str:
    """Normalize vendor labels, including `(str, Enum)` members."""
    raw = getattr(label, "value", label)
    return str(raw or "").strip().lower().replace("_", "-")


def kind_from_label(label: str) -> str:
    key = label_key(label)
    return _CLASS_KIND.get(key, "paragraph" if key else "other")


def push_heading(crumb: list[str], title: str, level: int | None = None) -> list[str]:
    """Advance a heading breadcrumb. Unknown depth keeps only the current leaf."""
    text = (title or "").strip()
    if not text:
        return crumb
    if level is None or int(level) < 1:
        return [text]
    depth = int(level)
    return crumb[: depth - 1] + [text]


def items_from_page_boxes(
    page_text: str,
    boxes: list[Any],
    *,
    locator: int,
    page_w: float | None = None,
    page_h: float | None = None,
) -> list[MillItem]:
    items: list[MillItem] = []
    crumb: list[str] = []
    for box in boxes:
        if isinstance(box, dict):
            cls = str(box.get("class") or "text")
            raw_bbox = box.get("bbox")
            pos = box.get("pos")
            snippet = ""
            if isinstance(pos, (list, tuple)) and len(pos) == 2:
                start, end = int(pos[0]), int(pos[1])
                snippet = page_text[start:end]
            snippet = snippet.strip() or str(box.get("text") or "").strip()
        elif isinstance(box, (list, tuple)) and len(box) >= 5:
            raw_bbox = box[:4]
            cls = str(box[4])
            snippet = ""
        else:
            continue
        kind = kind_from_label(cls)
        if kind in {"other"} and label_key(cls) in {"page-header", "page-footer"}:
            continue
        if not snippet and kind != "figure":
            continue
        bbox = None
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
            bbox = bbox_from_xyxy(
                float(raw_bbox[0]),
                float(raw_bbox[1]),
                float(raw_bbox[2]),
                float(raw_bbox[3]),
                page_w=page_w,
                page_h=page_h,
            )
        if kind == "heading":
            crumb = push_heading(crumb, snippet)
        items.append(
            MillItem(
                kind=kind,
                text=snippet,
                headings=tuple(crumb),
                locator=locator,
                locator_type="page",
                bbox=bbox,
            )
        )
    return items
