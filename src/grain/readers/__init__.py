"""Document reader registry — one module per reader, digester sees DocumentReader."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from dataclasses import replace

from grain.readers.base import (
    BBOX_ORIGIN,
    BBOX_UNITS,
    BBox,
    DocumentReader,
    FunctionReader,
    MillDocument,
    MillItem,
    mill_document_to_pages,
    pages_to_document,
)
from grain.readers.builtin import (
    CSV_EXTENSIONS,
    HTML_EXTENSIONS,
    IMAGE_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    TEXT_EXTENSIONS,
    page_needs_ocr as _page_needs_ocr,
    read_csv,
    read_docx,
    read_epub,
    read_html,
    read_image,
    read_pdf,
    read_pptx,
    read_text,
)
from grain.readers.builtin.ocr import (
    ocr_pdf_page as _ocr_page,
    tesseract_available as _tesseract_available,
    tesseract_file as _tesseract_file,
)
from grain.readers.builtin.pypdf import page_image_count as _page_image_count
from grain.readers.optional import OPTIONAL_PDF_READERS
from mill.config import parse_pdf_reader_fallback, parse_reader_ids

PDF_READER_PREFERENCE = (
    "docling",
    "marker",
    "mineru",
    "unstructured",
    "pymupdf4llm",
    "pypdf",
)

_READERS: dict[str, DocumentReader] = {}


def register_reader(reader: DocumentReader) -> DocumentReader:
    """Register a reader. Id must be unique."""
    reader_id = str(reader.id).strip().lower()
    if not reader_id:
        raise ValueError("reader id must be non-empty")
    _READERS[reader_id] = reader
    return reader


def unregister_reader(reader_id: str) -> None:
    """Drop a reader from the registry. Used by tests; production keeps modules installed."""
    _READERS.pop(str(reader_id).strip().lower(), None)


def get_reader(reader_id: str) -> DocumentReader:
    key = str(reader_id).strip().lower()
    reader = _READERS.get(key)
    if reader is None:
        known = ", ".join(sorted(_READERS)) or "(none)"
        raise KeyError(f"Unknown reader {reader_id!r}; known: {known}")
    return reader


def list_readers(*, available_only: bool = False) -> tuple[DocumentReader, ...]:
    readers = tuple(_READERS[k] for k in sorted(_READERS))
    if available_only:
        return tuple(r for r in readers if r.available())
    return readers


def _allow_is_pdf_only(allow: set[str] | None) -> bool:
    """True when an allow-list only names PDF readers (`READERS=.pdf:…` after parse)."""
    if not allow:
        return False
    known_pdf = 0
    for reader_id in allow:
        reader = _READERS.get(reader_id)
        if reader is None:
            continue
        if reader.extensions != frozenset({".pdf"}):
            return False
        known_pdf += 1
    return known_pdf > 0


def allow_for_reader(reader: DocumentReader, allow: set[str] | None) -> set[str] | None:
    """PDF-only allow-lists leave builtin non-PDF readers unconstrained."""
    if allow is None:
        return None
    if _allow_is_pdf_only(allow) and reader.extensions != frozenset({".pdf"}):
        return None
    return allow


def reader_state(reader: DocumentReader, *, disabled: set[str], allow: set[str] | None) -> str:
    if not reader.available():
        return "unavailable"
    if reader.id in disabled:
        return "disabled"
    scoped = allow_for_reader(reader, allow)
    if scoped is not None and reader.id not in scoped:
        return "disabled"
    return "active"


def configured_allow_disable(
    readers_raw: str | None = None,
    disable_raw: str | None = None,
) -> tuple[tuple[str, ...] | None, frozenset[str]]:
    allow_ids = parse_reader_ids(
        readers_raw if readers_raw is not None else os.getenv("READERS", "")
    )
    disable_ids = frozenset(
        parse_reader_ids(
            disable_raw if disable_raw is not None else os.getenv("READERS_DISABLE", "")
        )
    )
    allow = allow_ids or None
    return allow, disable_ids


def enabled_readers_for_path(
    path: Path | str,
    *,
    readers_raw: str | None = None,
    disable_raw: str | None = None,
) -> tuple[DocumentReader, ...]:
    ext = Path(path).suffix.lower()
    allow, disabled = configured_allow_disable(readers_raw, disable_raw)
    allow_set = set(allow) if allow is not None else None
    matched: list[DocumentReader] = []
    for reader in list_readers():
        if ext not in reader.extensions:
            continue
        state = reader_state(reader, disabled=set(disabled), allow=allow_set)
        if state != "active":
            continue
        matched.append(reader)
    if ext == ".pdf":
        order = {name: i for i, name in enumerate(PDF_READER_PREFERENCE)}
        matched.sort(key=lambda r: order.get(r.id, 100))
    return tuple(matched)


def reader_for_path(path: Path | str) -> DocumentReader:
    """Preferred enabled reader for this path (does not run peers)."""
    enabled = enabled_readers_for_path(path)
    if not enabled:
        ext = Path(path).suffix.lower()
        raise ValueError(f"No enabled reader for {ext or path}")
    return enabled[0]


def _preferred_reader_id(
    path: Path,
    enabled: list[DocumentReader],
    *,
    readers_raw: str | None,
    disable_raw: str | None,
    fallback_id: str,
) -> str:
    if enabled:
        return enabled[0].id
    allow, _disabled = configured_allow_disable(readers_raw, disable_raw)
    if allow:
        ext = path.suffix.lower()
        for reader_id in allow:
            reader = _READERS.get(reader_id)
            if reader is not None and ext in reader.extensions:
                return reader_id
        return allow[0]
    return fallback_id


def read_mill_document(
    path: Path | str,
    *,
    readers_raw: str | None = None,
    disable_raw: str | None = None,
    fallback: str | None = None,
    on_reader: Callable[[str], None] | None = None,
) -> MillDocument:
    """Read through DocumentReader modules.

    PDFs: run every enabled available module sequentially, then pick the
    preferred success. ``fallback`` runs once only if the enabled set yields
    nothing, and never if that reader is disabled.
    Empty output from a completed reader is success (0 items), not a crash.
    """
    path = Path(path)
    enabled = list(
        enabled_readers_for_path(path, readers_raw=readers_raw, disable_raw=disable_raw)
    )
    _allow, disabled = configured_allow_disable(readers_raw, disable_raw)
    if fallback is None:
        fallback_id = parse_pdf_reader_fallback(os.getenv("PDF_READER_FALLBACK"))
    else:
        fallback_id = parse_pdf_reader_fallback(fallback)

    can_fallback = (
        path.suffix.lower() == ".pdf"
        and bool(fallback_id)
        and fallback_id not in disabled
        and fallback_id not in {r.id for r in enabled}
    )
    if not enabled and not can_fallback:
        raise RuntimeError(f"no available reader for {path}")

    errors: list[str] = []
    successes: list[MillDocument] = []
    empties: list[MillDocument] = []
    preferred = _preferred_reader_id(
        path,
        enabled,
        readers_raw=readers_raw,
        disable_raw=disable_raw,
        fallback_id=fallback_id,
    )

    def _run(reader: DocumentReader) -> None:
        if on_reader is not None:
            on_reader(reader.id)
        try:
            doc = reader.read(path)
        except Exception as exc:
            errors.append(f"{reader.id}: {exc}")
            print(f"reader {reader.id} failed {path.name}: {exc}")
            return
        if not doc.items:
            empties.append(doc)
            return
        successes.append(doc)

    for reader in enabled:
        _run(reader)

    if not successes and can_fallback:
        try:
            fb = get_reader(fallback_id)
        except KeyError:
            fb = None
        if fb is not None and fb.available():
            _run(fb)

    pool = successes or empties
    if not pool:
        detail = "; ".join(errors) or "no reader produced items"
        raise RuntimeError(f"all readers failed for {path}: {detail}")

    winner = pool[0]
    for doc in pool:
        if doc.reader_id == preferred:
            winner = doc
            break
    ran = tuple(d.reader_id for d in (*successes, *empties))
    fallback_from = preferred if winner.reader_id != preferred else ""
    return replace(
        winner,
        fallback_from=fallback_from,
        readers_ran=ran,
    )


def read_document(path: Path) -> list[dict]:
    """Dispatch via the reader registry; return page dicts for the chunker."""
    return mill_document_to_pages(read_mill_document(path))


def _register_builtins() -> None:
    specs: list[tuple[str, frozenset[str], str, object]] = [
        ("pypdf", frozenset({".pdf"}), "page", read_pdf),
        ("epub", frozenset({".epub"}), "chapter", read_epub),
        ("text", TEXT_EXTENSIONS, "page", read_text),
        ("html", HTML_EXTENSIONS, "page", read_html),
        ("docx", frozenset({".docx"}), "page", read_docx),
        ("pptx", frozenset({".pptx"}), "slide", read_pptx),
        ("csv", CSV_EXTENSIONS, "sheet", read_csv),
        ("image", IMAGE_EXTENSIONS, "page", read_image),
    ]
    for reader_id, extensions, locator_type, extract in specs:
        register_reader(
            FunctionReader(
                id=reader_id,
                extensions=extensions,
                locator_type=locator_type,
                extract=extract,
            )
        )
    for reader in OPTIONAL_PDF_READERS:
        register_reader(reader)


_register_builtins()

__all__ = [
    "BBOX_ORIGIN",
    "BBOX_UNITS",
    "BBox",
    "CSV_EXTENSIONS",
    "DocumentReader",
    "FunctionReader",
    "HTML_EXTENSIONS",
    "IMAGE_EXTENSIONS",
    "MillDocument",
    "MillItem",
    "PDF_READER_PREFERENCE",
    "SUPPORTED_EXTENSIONS",
    "TEXT_EXTENSIONS",
    "allow_for_reader",
    "configured_allow_disable",
    "enabled_readers_for_path",
    "get_reader",
    "list_readers",
    "mill_document_to_pages",
    "pages_to_document",
    "parse_reader_ids",
    "read_csv",
    "read_document",
    "read_docx",
    "read_epub",
    "read_html",
    "read_image",
    "read_mill_document",
    "read_pdf",
    "read_pptx",
    "read_text",
    "reader_for_path",
    "reader_state",
    "register_reader",
    "unregister_reader",
    "_ocr_page",
    "_page_image_count",
    "_page_needs_ocr",
    "_tesseract_available",
    "_tesseract_file",
]
