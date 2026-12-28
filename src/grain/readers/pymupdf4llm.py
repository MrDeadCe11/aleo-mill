"""Traditional PDF baseline via pymupdf4llm (optional dep)."""

from __future__ import annotations

from pathlib import Path

from grain.readers.base import MillDocument, MillItem
from grain.readers.mapping import items_from_page_boxes, markdown_to_items
from grain.readers.optional import OptionalPdfReader, module_available
from grain.spans import normalize_source


class Pymupdf4llmReader(OptionalPdfReader):
    id = "pymupdf4llm"
    unpinned_downloads = True

    def available(self) -> bool:
        return module_available("pymupdf4llm")

    def read(self, path: Path) -> MillDocument:
        self.prepare()
        import pymupdf4llm  # type: ignore[import-not-found]

        chunks = pymupdf4llm.to_markdown(str(path), page_chunks=True)
        page_sizes: dict[int, tuple[float, float]] = {}
        try:
            import pymupdf  # type: ignore[import-not-found]

            with pymupdf.open(str(path)) as pdf_doc:
                for idx, page_obj in enumerate(pdf_doc, 1):
                    rect = page_obj.rect
                    page_sizes[idx] = (float(rect.width), float(rect.height))
        except Exception:
            page_sizes = {}
        items: list[MillItem] = []
        crumb: tuple[str, ...] = ()
        if isinstance(chunks, str):
            items.extend(markdown_to_items(chunks, locator=1))
        else:
            for chunk in chunks:
                meta = chunk.get("metadata") or {}
                page = int(meta.get("page_number") or meta.get("page") or 1)
                text = str(chunk.get("text") or "")
                boxes = chunk.get("page_boxes") or []
                page_w, page_h = page_sizes.get(page, (None, None))
                page_items = items_from_page_boxes(
                    text,
                    list(boxes),
                    locator=page,
                    page_w=page_w,
                    page_h=page_h,
                )
                if page_items:
                    items.extend(page_items)
                    if page_items[-1].headings:
                        crumb = page_items[-1].headings
                elif text.strip():
                    page_items = markdown_to_items(
                        text, locator=page, headings=crumb
                    )
                    items.extend(page_items)
                    if page_items:
                        crumb = page_items[-1].headings
        return MillDocument(
            source=normalize_source(path),
            reader_id=self.id,
            locator_type="page",
            items=tuple(items),
        )
