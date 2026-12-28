"""Semantic PDF elements via Unstructured local partition (optional dep)."""

from __future__ import annotations

from pathlib import Path

from grain.readers.base import MillDocument, MillItem
from grain.readers.mapping import push_heading
from grain.readers.optional import OptionalPdfReader, module_available, reader_setting
from grain.spans import normalize_source


class UnstructuredReader(OptionalPdfReader):
    id = "unstructured"
    unpinned_downloads = True

    def available(self) -> bool:
        return module_available("unstructured")

    def read(self, path: Path) -> MillDocument:
        self.prepare()
        from unstructured.partition.pdf import partition_pdf  # type: ignore

        strategy = reader_setting("UNSTRUCTURED_STRATEGY", "auto").strip() or "auto"
        langs_raw = reader_setting("UNSTRUCTURED_LANGUAGES", "eng").strip()
        languages = [s.strip() for s in langs_raw.split(",") if s.strip()] or ["eng"]
        elements = partition_pdf(
            filename=str(path), strategy=strategy, languages=languages
        )
        items: list[MillItem] = []
        crumb: list[str] = []
        for el in elements:
            category = str(getattr(el, "category", "") or type(el).__name__)
            kind = {
                "Title": "heading",
                "Header": "other",
                "Table": "table",
                "ListItem": "list",
                "Image": "figure",
                "FigureCaption": "paragraph",
                "Footer": "other",
            }.get(category, "paragraph")
            if kind == "other":
                continue
            text = str(el).strip()
            if not text and kind != "figure":
                continue
            meta = getattr(el, "metadata", None)
            page = int(getattr(meta, "page_number", 1) or 1)
            if kind == "heading":
                crumb = push_heading(crumb, text)
            items.append(
                MillItem(
                    kind=kind,
                    text=text,
                    headings=tuple(crumb),
                    locator=page,
                    locator_type="page",
                )
            )
        return MillDocument(
            source=normalize_source(path),
            reader_id=self.id,
            locator_type="page",
            items=tuple(items),
        )
