"""Complex-layout PDF parse via MinerU / magic-pdf (optional dep, local)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from grain.readers.base import MillDocument, MillItem
from grain.readers.mapping import bbox_from_xyxy, markdown_to_items, push_heading
from grain.readers.optional import OptionalPdfReader, module_available
from grain.spans import normalize_source


class MineruReader(OptionalPdfReader):
    id = "mineru"

    def available(self) -> bool:
        return module_available("magic_pdf")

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
    from magic_pdf.data.data_reader_writer import FileBasedDataWriter  # type: ignore
    from magic_pdf.data.dataset import PymuDocDataset  # type: ignore
    from magic_pdf.model.doc_analyze_by_custom_model import doc_analyze  # type: ignore

    pdf_bytes = path.read_bytes()
    dataset = PymuDocDataset(pdf_bytes)
    infer = dataset.apply(doc_analyze, ocr=True)
    with tempfile.TemporaryDirectory(prefix="mill-mineru-") as tmp:
        image_dir = os.getenv("MINERU_IMAGE_DIR", tmp)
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
        kind_raw = str(row.get("type") or row.get("category") or "text")
        kind = {
            "text": "paragraph",
            "title": "heading",
            "table": "table",
            "image": "figure",
            "list": "list",
        }.get(kind_raw, "paragraph")
        text = str(row.get("text") or row.get("content") or "").strip()
        page = int(row.get("page_idx", row.get("page", 0)) or 0) + (
            1 if "page_idx" in row else 0
        )
        if page <= 0:
            page = int(row.get("page_number") or 1)
        bbox = None
        raw_bbox = row.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
            bbox = bbox_from_xyxy(
                float(raw_bbox[0]),
                float(raw_bbox[1]),
                float(raw_bbox[2]),
                float(raw_bbox[3]),
            )
        if kind == "heading" and text:
            level = row.get("text_level")
            try:
                heading_level = int(level) if level is not None else None
            except (TypeError, ValueError):
                heading_level = None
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
