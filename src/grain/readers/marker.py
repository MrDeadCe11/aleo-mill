"""Local Marker PDF conversion (optional dep; no hosted Datalab API)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from grain.readers.base import MillDocument, MillItem
from grain.readers.mapping import markdown_to_items
from grain.readers.optional import OptionalPdfReader, module_available, release_memory
from grain.spans import normalize_source

# Marker Markdownify emits `\n\n{0}------------------------------------------------\n\n`
# (0-based page_id) when `paginate_output=True`.
_PAGE_MARKER_RE = re.compile(r"(?:^|\n)\{(\d+)\}-{10,}\s*(?:\n|$)")


def split_marker_pages(markdown: str) -> list[tuple[int, str]]:
    """Split paginated Marker markdown into `(1-based page, text)` pairs."""
    matches = list(_PAGE_MARKER_RE.finditer(markdown))
    if not matches:
        return [(1, markdown)] if markdown.strip() else []
    pages: list[tuple[int, str]] = []
    for idx, match in enumerate(matches):
        page_num = int(match.group(1)) + 1
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown)
        body = markdown[start:end].strip()
        if body:
            pages.append((page_num, body))
    return pages


def _use_pinned_models(models: Path) -> None:
    """Point Marker at local files. Its settings are read once, when it is imported."""
    os.environ["INDRA_OCR_MODEL_DIR"] = str(models)
    # Marker downloads a font from its own host unless this file exists. Only its
    # HTML and debug output use the font, so any existing file will do.
    os.environ["FONT_PATH"] = str(models / "LICENSE")
    # The Surya model needs a server that outlives the reader worker, or a pulled
    # container image. `fast` mode does not use it; never start one.
    os.environ["SURYA_INFERENCE_AUTOSTART"] = "false"


class MarkerReader(OptionalPdfReader):
    id = "marker"
    component = "marker"

    def __init__(self) -> None:
        self._models: Any = None
        self._converter: Any = None

    def library_installed(self) -> bool:
        return module_available("marker")

    def available(self) -> bool:
        """Marker models are an optional install, so a missing set means unavailable."""
        from mill.models import get_component, is_installed

        return self.library_installed() and is_installed(get_component(self.component))

    def unload(self) -> None:
        self._models = None
        self._converter = None
        release_memory()

    def read(self, path: Path) -> MillDocument:
        self.prepare()
        markdown = self._marker_markdown(path)
        items: list[MillItem] = []
        crumb: tuple[str, ...] = ()
        for page_num, body in split_marker_pages(markdown):
            page_items = markdown_to_items(body, locator=page_num, headings=crumb)
            if page_items:
                items.extend(page_items)
                crumb = page_items[-1].headings
        return MillDocument(
            source=normalize_source(path),
            reader_id=self.id,
            locator_type="page",
            items=tuple(items),
        )

    def _marker_markdown(self, path: Path) -> str:
        from mill.models import get_component

        [repo] = get_component(self.component).manifest["repos"]
        _use_pinned_models(self.models_path() / repo["dest"])
        from marker.converters.pdf import PdfConverter  # type: ignore
        from marker.models import create_model_dict  # type: ignore
        from marker.output import text_from_rendered  # type: ignore

        if self._models is None:
            self._models = create_model_dict()
        if self._converter is None:
            self._converter = PdfConverter(
                artifact_dict=self._models,
                # Marker's in-process models only; see `_use_pinned_models`.
                config={"paginate_output": True, "mode": "fast"},
            )
        rendered = self._converter(str(path))
        text, _, _ = text_from_rendered(rendered)
        return str(text or "")
