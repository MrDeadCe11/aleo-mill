"""Primary PDF candidate via Docling (optional dep, local OCR)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from grain.readers.base import BBox, MillDocument, MillItem
from grain.readers.mapping import bbox_from_xyxy, kind_from_label, label_key, push_heading
from grain.readers.optional import (
    OptionalPdfReader,
    module_available,
    reader_setting,
    release_memory,
)
from grain.spans import normalize_source


class DoclingReader(OptionalPdfReader):
    id = "docling"
    component = "docling"

    def __init__(self) -> None:
        self._converter: Any = None
        self._converter_key: tuple[str, str, bool] | None = None

    def available(self) -> bool:
        return module_available("docling")

    def models_path(self) -> Path:
        """`DOCLING_ARTIFACTS_PATH` may relocate the pinned files, not replace them."""
        from mill.models import check_library, get_component
        from mill.models.store import verify_folder

        component = get_component(self.component)
        check_library(component)
        override = reader_setting("DOCLING_ARTIFACTS_PATH").strip()
        if not override:
            return super().models_path()
        root = Path(override).expanduser().absolute()
        verify_folder(root, component.manifest)
        return root

    def unload(self) -> None:
        self._converter = None
        self._converter_key = None
        release_memory()

    def _get_converter(self) -> Any:
        from docling.datamodel.base_models import InputFormat  # type: ignore
        from docling.datamodel.pipeline_options import (  # type: ignore
            PdfPipelineOptions,
            TesseractCliOcrOptions,
        )
        from docling.document_converter import (  # type: ignore
            DocumentConverter,
            PdfFormatOption,
        )

        from grain.readers.builtin.ocr import ocr_languages

        languages = ocr_languages()
        key = (reader_setting("DOCLING_ARTIFACTS_PATH").strip(), languages, True)
        if self._converter is not None and self._converter_key == key:
            return self._converter
        artifacts = self.models_path()
        pipeline = PdfPipelineOptions()
        pipeline.do_ocr = True
        langs = [
            part.strip()
            for part in languages.replace("+", ",").split(",")
            if part.strip()
        ] or ["eng"]
        try:
            pipeline.ocr_options = TesseractCliOcrOptions(lang=langs)
        except Exception:
            pipeline.ocr_options = TesseractCliOcrOptions()
        pipeline.artifacts_path = artifacts
        self._converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline)
            }
        )
        self._converter_key = key
        return self._converter

    def read(self, path: Path) -> MillDocument:
        self.prepare()
        converter = self._get_converter()
        result = converter.convert(str(path))
        doc = result.document
        items: list[MillItem] = []
        crumb: list[str] = []
        for item, level in doc.iterate_items():
            raw_label = getattr(item, "label", "")
            label = label_key(raw_label)
            kind = {
                "section-header": "heading",
                "title": "heading",
                "table": "table",
                "picture": "figure",
                "list-item": "list",
                "footnote": "footnote",
                "page-header": "other",
                "page-footer": "other",
            }.get(label, kind_from_label(label))
            if kind == "other" and label in {"page-header", "page-footer"}:
                continue
            text = str(getattr(item, "text", "") or "")
            if not text and hasattr(item, "export_to_markdown"):
                try:
                    text = str(item.export_to_markdown() or "")
                except Exception:
                    text = ""
            if not text.strip() and kind != "figure":
                continue
            page = 1
            bbox: BBox | None = None
            prov_list = list(getattr(item, "prov", None) or [])
            if prov_list:
                page = int(getattr(prov_list[0], "page_no", 1) or 1)
                page_w = None
                page_h = None
                try:
                    size = doc.pages[page].size
                    page_w = float(size.width)
                    page_h = float(size.height)
                except Exception:
                    page_w = None
                    page_h = None
                page_boxes: list[BBox] = []
                for prov in prov_list:
                    if int(getattr(prov, "page_no", page) or page) != page:
                        continue
                    raw = getattr(prov, "bbox", None)
                    if raw is None:
                        continue
                    origin = str(
                        getattr(getattr(raw, "coord_origin", "TOPLEFT"), "value", None)
                        or getattr(raw, "coord_origin", "TOPLEFT")
                        or "TOPLEFT"
                    )
                    converted = bbox_from_xyxy(
                        float(raw.l),
                        float(raw.t),
                        float(raw.r),
                        float(raw.b),
                        page_w=page_w,
                        page_h=page_h,
                        origin="bottom-left" if "BOTTOM" in origin.upper() else "top-left",
                    )
                    if converted is not None:
                        page_boxes.append(converted)
                if len(page_boxes) == 1:
                    bbox = page_boxes[0]
                elif len(page_boxes) > 1:
                    x0 = min(b.x for b in page_boxes)
                    y0 = min(b.y for b in page_boxes)
                    x1 = max(b.x + b.w for b in page_boxes)
                    y1 = max(b.y + b.h for b in page_boxes)
                    bbox = BBox(
                        x=x0,
                        y=y0,
                        w=max(0.0, x1 - x0),
                        h=max(0.0, y1 - y0),
                        page_w=page_w,
                        page_h=page_h,
                    )
            if kind == "heading":
                heading_level = getattr(item, "level", None)
                try:
                    heading_level = int(heading_level) if heading_level is not None else int(level or 1)
                except (TypeError, ValueError):
                    heading_level = int(level or 1)
                crumb = push_heading(crumb, text, heading_level)
            items.append(
                MillItem(
                    kind=kind if kind != "other" else "paragraph",
                    text=text.strip(),
                    headings=tuple(crumb),
                    locator=page,
                    locator_type="page",
                    bbox=bbox,
                    prov={"page": page} if bbox is None else {"page": page, "bbox": True},
                )
            )
        return MillDocument(
            source=normalize_source(path),
            reader_id=self.id,
            locator_type="page",
            items=tuple(items),
        )
