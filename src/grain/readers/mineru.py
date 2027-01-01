"""Complex-layout PDF parse via MinerU (optional dep, local)."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from grain.readers.base import MillDocument, MillItem
from grain.readers.mapping import bbox_from_xyxy, markdown_to_items, push_heading
from grain.readers.optional import OptionalPdfReader, module_available, reader_setting
from grain.spans import normalize_source

_SKIP_TYPES = frozenset(
    {
        "header",
        "footer",
        "page_header",
        "page_footer",
        "page_number",
        "discarded",
    }
)


class _HtmlTableParser(HTMLParser):
    """Flatten HTML table markup into pipe-delimited rows."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._row = []
        elif t in {"td", "th"}:
            if self._row is None:
                self._row = []
            self._cell = []
        elif t == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"td", "th"} and self._cell is not None:
            text = re.sub(r"\s+", " ", "".join(self._cell)).strip()
            if self._row is not None:
                self._row.append(text)
            self._cell = None
        elif t == "tr" and self._row is not None:
            if any(c for c in self._row):
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def html_table_to_text(raw: str) -> str:
    """Convert an HTML table fragment into compact pipe-delimited text."""
    s = (raw or "").strip()
    if not s:
        return ""
    low = s.lower()
    if "<tr" not in low and "<td" not in low and "<th" not in low:
        return s
    parser = _HtmlTableParser()
    parser.feed(s)
    parser.close()
    if not parser.rows:
        return re.sub(r"<[^>]+>", " ", s).strip()
    return "\n".join(" | ".join(row) for row in parser.rows)


def _join_lines(value: Any) -> str:
    if isinstance(value, list):
        parts = [str(v).strip() for v in value if str(v).strip()]
        return "\n".join(parts)
    if value is None:
        return ""
    return str(value).strip()


def _row_text(row: dict[str, Any], kind_raw: str) -> str:
    direct = str(row.get("text") or row.get("content") or "").strip()
    if kind_raw == "table":
        parts = [
            _join_lines(row.get("table_caption")),
            html_table_to_text(str(row.get("table_body") or "")) or direct,
            _join_lines(row.get("table_footnote")),
        ]
        return "\n".join(p for p in parts if p).strip()
    if kind_raw in {"list", "index"}:
        return direct or _join_lines(row.get("list_items"))
    if kind_raw == "code":
        parts = [
            _join_lines(row.get("code_caption")),
            str(row.get("code_body") or "").strip() or direct,
            _join_lines(row.get("code_footnote")),
        ]
        return "\n".join(p for p in parts if p).strip()
    if kind_raw in {"image", "chart"}:
        parts = [
            _join_lines(row.get("image_caption") or row.get("chart_caption")),
            direct,
            _join_lines(row.get("image_footnote") or row.get("chart_footnote")),
        ]
        return "\n".join(p for p in parts if p).strip()
    return direct


class MineruReader(OptionalPdfReader):
    id = "mineru"
    unpinned_downloads = True

    def available(self) -> bool:
        return module_available("mineru") or module_available("magic_pdf")

    def read(self, path: Path) -> MillDocument:
        self.prepare()
        payload = _mineru_payload(path)
        items = _mineru_items(payload)
        return MillDocument(
            source=normalize_source(path),
            reader_id=self.id,
            locator_type="page",
            items=tuple(items),
        )


def _mineru_payload(path: Path) -> Any:
    if module_available("mineru"):
        return _mineru4_payload(path)
    return _magic_pdf_payload(path)


def _mineru4_payload(path: Path) -> Any:
    from mineru.parser import parse  # type: ignore
    from mineru.render import RenderFormat, render  # type: ignore

    tier = reader_setting("MINERU_TIER", "standard").strip() or "standard"
    ocr_mode = reader_setting("MINERU_OCR_MODE", "auto").strip() or "auto"
    result = parse(path, tier=tier, ocr_mode=ocr_mode)
    try:
        return render(result.middle_json, RenderFormat.CONTENT_LIST)
    except Exception:
        markdown = ""
        if hasattr(result, "markdown"):
            markdown = str(result.markdown() or "")
        return markdown


def _magic_pdf_payload(path: Path) -> Any:
    from magic_pdf.data.data_reader_writer import FileBasedDataWriter  # type: ignore
    from magic_pdf.data.dataset import PymuDocDataset  # type: ignore
    from magic_pdf.model.doc_analyze_by_custom_model import doc_analyze  # type: ignore

    pdf_bytes = path.read_bytes()
    dataset = PymuDocDataset(pdf_bytes)
    infer = dataset.apply(doc_analyze, ocr=True)
    from grain.readers.timed import scratch_directory

    with scratch_directory("mill-mineru-") as tmp:
        image_dir = reader_setting("MINERU_IMAGE_DIR", "").strip() or tmp
        pipe = infer.pipe_ocr_mode(FileBasedDataWriter(tmp))
        return pipe.get_content_list(image_dir)


def _mineru_items(payload: Any) -> list[MillItem]:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return markdown_to_items(payload, locator=1)
    items: list[MillItem] = []
    crumb: list[str] = []
    rows = payload if isinstance(payload, list) else payload.get("pdf_info") or []
    for row in rows:
        if not isinstance(row, dict):
            continue
        kind_raw = str(row.get("type") or row.get("category") or "text").strip().lower()
        if kind_raw in _SKIP_TYPES:
            continue
        level = row.get("text_level")
        heading_level = None
        try:
            heading_level = int(level) if level is not None else None
        except (TypeError, ValueError):
            heading_level = None
        kind = {
            "text": "heading" if heading_level else "paragraph",
            "title": "heading",
            "table": "table",
            "image": "figure",
            "chart": "figure",
            "list": "list",
            "index": "list",
            "page_footnote": "footnote",
        }.get(kind_raw, "paragraph")
        text = _row_text(row, kind_raw)
        page = int(row.get("page_idx", row.get("page", 0)) or 0) + (
            1 if "page_idx" in row else 0
        )
        if page <= 0:
            page = int(row.get("page_number") or 1)
        bbox = None
        raw_bbox = row.get("bbox")
        # MinerU content_list boxes are 0–1000 normalized, not PDF points.
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
            coords = [float(raw_bbox[i]) for i in range(4)]
            if max(coords) > 1000:
                bbox = bbox_from_xyxy(*coords)
        if kind == "heading" and text:
            crumb = push_heading(crumb, text, heading_level)
        if not text and kind != "figure":
            continue
        items.append(
            MillItem(
                kind=kind,
                text=text,
                headings=tuple(crumb),
                locator=max(1, page),
                locator_type="page",
                bbox=bbox,
            )
        )
    return items
