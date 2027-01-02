"""Document reader registry — one module per reader, digester sees DocumentReader."""

from __future__ import annotations

from collections.abc import Callable, Iterable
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
from grain.readers.optional import OPTIONAL_PDF_READERS, OptionalPdfReader, offline, release_memory
from mill.config import (
    env_value,
    parse_pdf_reader_fallback,
    parse_pdf_reader_preference,
    parse_reader_ids,
)
from mill.models import ModelError

PDF_READER_PREFERENCE = (
    "docling",
    "marker",
    "mineru",
    "pymupdf4llm",
    "pypdf",
    "unstructured",
)


def current_pdf_reader_preference() -> tuple[str, ...]:
    """Configured PDF reader rank. Unstructured stays last unless overridden."""
    from grain.readers.optional import bound_reader_settings

    bound = bound_reader_settings()
    if bound is not None:
        pref = getattr(bound, "pdf_reader_preference", ()) or ()
        if pref:
            return parse_pdf_reader_preference(",".join(pref))
    return parse_pdf_reader_preference(env_value("PDF_READER_PREFERENCE"))

_READERS: dict[str, DocumentReader] = {}
_LOADED_READER_ID: str | None = None


def _unload_reader(reader: DocumentReader) -> None:
    global _LOADED_READER_ID
    unload = getattr(reader, "unload", None)
    if callable(unload):
        try:
            unload()
        except Exception:
            pass
        release_memory()
    if _LOADED_READER_ID == reader.id:
        _LOADED_READER_ID = None


def unload_readers() -> None:
    """Release cached models from any reader kept loaded across batch reads."""
    global _LOADED_READER_ID
    loaded_id = _LOADED_READER_ID
    _LOADED_READER_ID = None
    if loaded_id is not None:
        reader = _READERS.get(loaded_id)
        if reader is not None:
            _unload_reader(reader)
            return
    for reader in _READERS.values():
        unload = getattr(reader, "unload", None)
        if callable(unload):
            try:
                unload()
            except Exception:
                pass
    release_memory()


def register_reader(reader: DocumentReader) -> DocumentReader:
    """Register a reader. Id must be unique."""
    reader_id = str(reader.id).strip().lower()
    if not reader_id:
        raise ValueError("reader id must be non-empty")
    _READERS[reader_id] = reader
    return reader


def unregister_reader(reader_id: str) -> None:
    """Drop a reader from the registry. Used by tests; production keeps modules installed."""
    global _LOADED_READER_ID
    key = str(reader_id).strip().lower()
    if _LOADED_READER_ID == key:
        _LOADED_READER_ID = None
    _READERS.pop(key, None)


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


def _blocked_offline(reader: DocumentReader, allow_external_calls: bool | None) -> bool:
    return bool(getattr(reader, "unpinned_downloads", False)) and (
        offline() if allow_external_calls is None else not allow_external_calls
    )


def reader_state(
    reader: DocumentReader,
    *,
    disabled: set[str],
    allow: set[str] | None,
    allow_external_calls: bool | None = None,
) -> str:
    if not reader.available():
        return "unavailable"
    if reader.id in disabled:
        return "disabled"
    scoped = allow_for_reader(reader, allow)
    if scoped is not None and reader.id not in scoped:
        return "disabled"
    if _blocked_offline(reader, allow_external_calls):
        return "unavailable_offline"
    return "active"


def configured_allow_disable(
    readers_raw: str | None = None,
    disable_raw: str | None = None,
) -> tuple[tuple[str, ...] | None, frozenset[str]]:
    allow_ids = parse_reader_ids(
        readers_raw if readers_raw is not None else env_value("READERS") or ""
    )
    disable_ids = frozenset(
        parse_reader_ids(
            disable_raw if disable_raw is not None else env_value("READERS_DISABLE") or ""
        )
    )
    allow = allow_ids or None
    return allow, disable_ids


def enabled_readers_for_path(
    path: Path | str,
    *,
    readers_raw: str | None = None,
    disable_raw: str | None = None,
    allow_external_calls: bool | None = None,
) -> tuple[DocumentReader, ...]:
    ext = Path(path).suffix.lower()
    allow, disabled = configured_allow_disable(readers_raw, disable_raw)
    allow_set = set(allow) if allow is not None else None
    matched: list[DocumentReader] = []
    for reader in list_readers():
        if ext not in reader.extensions:
            continue
        state = reader_state(
            reader, disabled=set(disabled), allow=allow_set, allow_external_calls=allow_external_calls
        )
        if state != "active":
            continue
        matched.append(reader)
    if ext == ".pdf":
        order = {name: i for i, name in enumerate(current_pdf_reader_preference())}
        matched.sort(key=lambda r: order.get(r.id, 100))
    return tuple(matched)


def _check_requested_readers(
    allow: tuple[str, ...] | None,
    disabled: frozenset[str],
    overrides: set[str],
    allow_external_calls: bool | None,
    *,
    has_active: bool,
) -> None:
    """Don't silently replace an explicitly requested reader with the fallback."""
    for reader_id in sorted((set(allow or ()) - disabled) | overrides):
        reader = _READERS.get(reader_id)
        if not isinstance(reader, OptionalPdfReader):
            continue
        if _blocked_offline(reader, allow_external_calls):
            if reader_id in overrides or not has_active:
                raise ModelError(f"{reader_id} is unavailable with ALLOW_EXTERNAL_CALLS=false")
            continue
        if not reader.library_installed():
            raise ModelError(
                f"{reader_id} was explicitly selected but its Python package is missing. "
                f"Install the '{reader_id}' extra or remove the selection."
            )
        if reader.component and not reader.available():
            reader.models_path()


def require_reader_models(
    readers_raw: str,
    disable_raw: str,
    *,
    named: Iterable[str] = (),
    allow_external_calls: bool | None = None,
) -> None:
    """Verify active PDF models and any additional fallback or review dependencies."""
    allow, disabled = configured_allow_disable(readers_raw, disable_raw)
    enabled = enabled_readers_for_path(
        "any.pdf", readers_raw=readers_raw, disable_raw=disable_raw,
        allow_external_calls=allow_external_calls,
    )
    overrides = {name.strip().lower() for name in named if name}
    _check_requested_readers(
        allow, disabled, overrides, allow_external_calls, has_active=bool(enabled)
    )
    for reader_id in sorted({reader.id for reader in enabled} | overrides):
        reader = _READERS.get(reader_id)
        if isinstance(reader, OptionalPdfReader) and reader.component:
            reader.models_path()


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
    prefer: str | None = None,
    page_prefers: dict[int, str] | None = None,
    on_reader: Callable[[str], None] | None = None,
    keep_loaded: bool = False,
    timeout_s: float = 0,
    allow_external_calls: bool | None = None,
) -> MillDocument:
    """Read through DocumentReader modules.

    `allow_external_calls` is the caller's `ALLOW_EXTERNAL_CALLS` setting; None uses
    the shell and `.env` value. When off, every reader runs with Hugging Face offline.

    PDFs: run enabled modules in preference order and stop at the first
    non-empty success. When a human `prefer` override is supplied, run it first
    and use it directly on success (falling back to the enabled set on error).
    Optional `page_prefers` (`{page: reader_id}`) splices preferred page items
    into the winning document. When `keep_loaded` is False (default), each
    reader is unloaded after it runs; when True, the active reader stays loaded
    across calls and is unloaded automatically before switching readers or via
    `unload_readers()`.
    ``fallback`` runs once only if the enabled set yields nothing, and never if
    that reader is disabled.
    Empty output from a completed reader is success (0 items), not a crash.
    """
    path = Path(path)
    enabled = list(
        enabled_readers_for_path(
            path, readers_raw=readers_raw, disable_raw=disable_raw,
            allow_external_calls=allow_external_calls,
        )
    )
    allow, disabled = configured_allow_disable(readers_raw, disable_raw)
    if fallback is None:
        fallback_id = parse_pdf_reader_fallback(env_value("PDF_READER_FALLBACK"))
    else:
        fallback_id = parse_pdf_reader_fallback(fallback)

    prefer_id = (prefer or "").strip().lower()
    prefer_reader: DocumentReader | None = None
    if prefer_id and prefer_id not in disabled:
        candidate = _READERS.get(prefer_id)
        if candidate is not None and candidate.available():
            prefer_reader = candidate
    elif prefer_id in disabled:
        prefer_id = ""

    page_pref_map = {
        int(p): str(rid).strip().lower()
        for p, rid in (page_prefers or {}).items()
        if str(rid or "").strip() and str(rid).strip().lower() not in disabled
    }

    can_fallback = (
        path.suffix.lower() == ".pdf"
        and bool(fallback_id)
        and fallback_id not in disabled
        and fallback_id not in {r.id for r in enabled}
    )
    if path.suffix.lower() == ".pdf":
        overrides = {prefer_id, *page_pref_map.values()}
        if can_fallback:
            overrides.add(fallback_id)
        _check_requested_readers(
            allow, disabled, overrides, allow_external_calls, has_active=bool(enabled)
        )
    if not enabled and prefer_reader is None and not can_fallback:
        raise RuntimeError(f"no available reader for {path}")

    errors: list[str] = []
    successes: list[MillDocument] = []
    empties: list[MillDocument] = []
    preferred = prefer_reader.id if prefer_reader is not None else _preferred_reader_id(
        path,
        enabled,
        readers_raw=readers_raw,
        disable_raw=disable_raw,
        fallback_id=fallback_id,
    )

    docs_by_reader: dict[str, MillDocument] = {}

    def _run(reader: DocumentReader) -> MillDocument | None:
        global _LOADED_READER_ID
        if reader.id in docs_by_reader:
            return docs_by_reader[reader.id]
        if _LOADED_READER_ID is not None and _LOADED_READER_ID != reader.id:
            prev = _READERS.get(_LOADED_READER_ID)
            if prev is not None:
                _unload_reader(prev)
            else:
                _LOADED_READER_ID = None
        if on_reader is not None:
            on_reader(reader.id)
        from grain.readers.timed import read_with_timeout, runs_in_worker

        try:
            doc = read_with_timeout(
                reader, path, timeout_s, allow_external_calls=allow_external_calls
            )
        except Exception as exc:
            errors.append(f"{reader.id}: {exc}")
            print(f"reader {reader.id} failed {path.name}: {exc}")
            _unload_reader(reader)
            return None
        docs_by_reader[reader.id] = doc
        if keep_loaded and not runs_in_worker(reader, timeout_s):
            _LOADED_READER_ID = reader.id
        else:
            _unload_reader(reader)
        if not doc.items:
            empties.append(doc)
            return doc
        successes.append(doc)
        return doc

    if prefer_reader is not None:
        pref_doc = _run(prefer_reader)
        if pref_doc is None or not pref_doc.items:
            for reader in enabled:
                if reader.id != prefer_reader.id:
                    got = _run(reader)
                    if got is not None and got.items:
                        break
    else:
        for reader in enabled:
            got = _run(reader)
            if got is not None and got.items:
                break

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

    # Apply per-page human reader overrides when present.
    if page_pref_map:
        for target_rid in sorted(set(page_pref_map.values())):
            if target_rid in docs_by_reader:
                continue
            cand = _READERS.get(target_rid)
            if cand is not None and cand.available():
                _run(cand)
        merged_items = list(winner.items)
        for page_num, target_rid in sorted(page_pref_map.items()):
            alt_doc = docs_by_reader.get(target_rid)
            if alt_doc is None:
                continue
            alt_page_items = [it for it in alt_doc.items if it.locator == page_num]
            if not alt_page_items:
                continue
            before = [it for it in merged_items if it.locator < page_num]
            after = [it for it in merged_items if it.locator > page_num]
            merged_items = before + alt_page_items + after
        winner = replace(winner, items=tuple(merged_items))

    ran = tuple(docs_by_reader.keys())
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
_BUILTIN_READERS = dict(_READERS)


def builtin_reader_id(reader: DocumentReader) -> str | None:
    """Identify registry readers that a fresh Python process can recreate by ID."""
    return reader.id if _BUILTIN_READERS.get(reader.id) is reader else None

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
    "current_pdf_reader_preference",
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
    "require_reader_models",
    "unload_readers",
    "unregister_reader",
    "_ocr_page",
    "_page_image_count",
    "_page_needs_ocr",
    "_tesseract_available",
    "_tesseract_file",
]
