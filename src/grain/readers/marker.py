"""Local Marker PDF conversion (optional dep; no hosted Datalab API)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from grain.readers.base import MillDocument
from grain.readers.mapping import markdown_to_items
from grain.readers.optional import OptionalPdfReader, module_available
from grain.spans import normalize_source


class MarkerReader(OptionalPdfReader):
    id = "marker"

    def __init__(self) -> None:
        self._models: Any = None
        self._converter: Any = None

    def available(self) -> bool:
        return module_available("marker")

    def unload(self) -> None:
        self._models = None
        self._converter = None

    def read(self, path: Path) -> MillDocument:
        self.prepare()
        markdown = self._marker_markdown(path)
        items = markdown_to_items(markdown, locator=1)
        return MillDocument(
            source=normalize_source(path),
            reader_id=self.id,
            locator_type="page",
            items=tuple(items),
        )

    def _marker_markdown(self, path: Path) -> str:
        try:
            from marker.converters.pdf import PdfConverter  # type: ignore
            from marker.models import create_model_dict  # type: ignore
            from marker.output import text_from_rendered  # type: ignore

            if self._models is None:
                self._models = create_model_dict()
            if self._converter is None:
                self._converter = PdfConverter(artifact_dict=self._models)
            rendered = self._converter(str(path))
            text, _, _ = text_from_rendered(rendered)
            return str(text or "")
        except Exception:
            from marker.convert import convert_single_pdf  # type: ignore
            from marker.models import load_all_models  # type: ignore

            if self._models is None:
                self._models = load_all_models()
            text, _, _ = convert_single_pdf(str(path), self._models)
            return str(text or "")
