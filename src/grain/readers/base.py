"""Canonical Mill document structure + DocumentReader protocol.

BBox origin (Mill geometry only):
  page-local, origin at the **top-left** of the page, x increases right,
  y increases down. Units are PDF points (1/72 inch) when page size is known.
  Adapters convert vendor boxes into this origin. Clients never see vendor coords.
  Missing boxes stay ``None`` — never invent geometry.

Flat / thin structure is allowed (one paragraph item per page, empty headings,
null bbox). Invented headings or boxes are not.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from grain.spans import normalize_source

# Documented once; adapters must convert into this origin.
BBOX_ORIGIN = "top-left"
BBOX_UNITS = "pt"

ITEM_KINDS = frozenset(
    {"heading", "paragraph", "table", "list", "figure", "footnote", "other"}
)
LOCATOR_TYPES = frozenset({"page", "chapter", "slide", "section", "sheet"})


@dataclass(frozen=True)
class BBox:
    """Page-local box in Mill origin (`BBOX_ORIGIN`)."""

    x: float
    y: float
    w: float
    h: float
    page_w: float | None = None
    page_h: float | None = None


@dataclass(frozen=True)
class MillItem:
    """One ordered structural unit. ``headings`` is the breadcrumb at this item."""

    kind: str
    text: str
    headings: tuple[str, ...] = ()
    locator: int = 1
    locator_type: str = "page"
    bbox: BBox | None = None
    prov: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.kind not in ITEM_KINDS:
            raise ValueError(f"unknown MillItem.kind {self.kind!r}")
        if self.locator_type not in LOCATOR_TYPES:
            raise ValueError(f"unknown locator_type {self.locator_type!r}")


@dataclass(frozen=True)
class MillDocument:
    """Reader output. Digester / compare consume this; vendor types stay in the adapter."""

    source: str
    reader_id: str
    locator_type: str
    items: tuple[MillItem, ...] = ()
    fallback_from: str = ""
    readers_ran: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.locator_type not in LOCATOR_TYPES:
            raise ValueError(f"unknown locator_type {self.locator_type!r}")


@runtime_checkable
class DocumentReader(Protocol):
    """Digester-facing reader. No vendor SDK types on this surface."""

    id: str
    extensions: frozenset[str]

    def available(self) -> bool:
        """False when an optional dep or model is missing."""

    def read(self, path: Path) -> MillDocument:
        """Parse ``path`` into Mill structure only."""


def pages_to_document(
    path: Path | str,
    pages: Sequence[dict[str, Any]],
    *,
    reader_id: str,
    locator_type: str = "page",
) -> MillDocument:
    """Wrap today's flat `{path, page_number, content}` pages as thin Mill items.

    One paragraph item per page. Headings stay empty; bbox stays null.
    """
    source = normalize_source(path)
    items: list[MillItem] = []
    for page in pages:
        text = str(page.get("content") or "")
        if not text.strip():
            continue
        locator = int(page.get("page_number") or 1)
        items.append(
            MillItem(
                kind="paragraph",
                text=text,
                headings=(),
                locator=locator,
                locator_type=locator_type,
                bbox=None,
                prov=None,
            )
        )
    return MillDocument(
        source=source,
        reader_id=reader_id,
        locator_type=locator_type,
        items=tuple(items),
    )


def mill_document_to_pages(doc: MillDocument) -> list[dict[str, Any]]:
    """Flatten Mill items back to the page dicts today's chunker expects.

    Items that share a locator join with a blank line, in item order.
    """
    by_locator: dict[int, list[str]] = {}
    order: list[int] = []
    for item in doc.items:
        text = item.text
        if not str(text).strip():
            continue
        loc = int(item.locator)
        if loc not in by_locator:
            by_locator[loc] = []
            order.append(loc)
        by_locator[loc].append(text)
    pages: list[dict[str, Any]] = []
    for loc in order:
        content = "\n\n".join(by_locator[loc])
        if not content.strip():
            continue
        pages.append(
            {
                "path": doc.source,
                "page_number": loc,
                "content": content,
            }
        )
    return pages


@dataclass
class FunctionReader:
    """Adapter: existing ``path -> pages`` extractor behind DocumentReader."""

    id: str
    extensions: frozenset[str]
    locator_type: str
    extract: Any
    _available: Any = field(default=None)

    def available(self) -> bool:
        if self._available is None:
            return True
        return bool(self._available())

    def read(self, path: Path) -> MillDocument:
        pages = self.extract(path)
        return pages_to_document(
            path,
            pages,
            reader_id=self.id,
            locator_type=self.locator_type,
        )
