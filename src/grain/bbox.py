"""On-demand page-local boxes for `resolve()`.

Geometry lives on the active structure sidecar, not on SpanRef or the vector
row. Missing boxes stay null. Word-level OCR boxes wait for Step 5.
"""

from __future__ import annotations

from collections import OrderedDict
import json
from typing import Any

from grain.hygiene import normalize_text
from grain.readers.base import MillItem
from grain.readers.codec import bbox_from_dict, bbox_to_dict
from grain.structure import active_sidecar_path
from mill.config import Settings

_MIN_SUBSTR_LEN = 12
_CACHE_MAX = 16

# Bounded LRU cache: (sidecar_path, mtime_ns, size) -> {page: [(norm_text, bbox_dict), ...]}
_PAGE_BOX_CACHE: OrderedDict[
    tuple[str, int, int],
    dict[int, list[tuple[str, dict[str, Any]]]],
] = OrderedDict()


def clear_bbox_cache() -> None:
    """Drop cached sidecar page-box indexes (tests / cleanup)."""
    _PAGE_BOX_CACHE.clear()


def _page_of(hit: dict[str, Any]) -> int:
    meta = hit.get("metadata") or {}
    page = meta.get("page")
    if page is None:
        page = hit.get("page")
    if page is None:
        return 1
    try:
        return int(page)
    except (TypeError, ValueError):
        return 1


def _source_of(hit: dict[str, Any]) -> str:
    meta = hit.get("metadata") or {}
    return str(meta.get("source") or hit.get("source") or "")


def _prepare_chunk(chunk: str) -> tuple[str, set[str], list[str]]:
    haystack = normalize_text(chunk).strip()
    if not haystack:
        return "", set(), []
    lines = [ln.strip() for ln in haystack.splitlines() if ln.strip()]
    return haystack, set(lines), [ln for ln in lines if len(ln) >= _MIN_SUBSTR_LEN]


def _overlaps_prepared(
    haystack: str,
    hay_lines: set[str],
    long_hay_lines: list[str],
    body: str,
) -> bool:
    if not haystack or not body:
        return False
    if body == haystack or body in hay_lines:
        return True
    if len(body) >= _MIN_SUBSTR_LEN and body in haystack:
        return True
    if len(haystack) >= _MIN_SUBSTR_LEN and haystack in body:
        return True
    for line in body.splitlines():
        stripped = line.strip()
        if len(stripped) >= _MIN_SUBSTR_LEN and stripped in haystack:
            return True
    for line in long_hay_lines:
        if line in body:
            return True
    return False


def _match_entries(
    chunk: str,
    entries: list[tuple[str, dict[str, Any]]],
) -> list[dict[str, Any]] | None:
    haystack, hay_lines, long_hay_lines = _prepare_chunk(chunk)
    if not haystack or not entries:
        return None
    boxes: list[dict[str, Any]] = []
    seen: set[tuple[float, float, float, float]] = set()
    for body, payload in entries:
        if not _overlaps_prepared(haystack, hay_lines, long_hay_lines, body):
            continue
        key = (payload["x"], payload["y"], payload["w"], payload["h"])
        if key in seen:
            continue
        seen.add(key)
        boxes.append(dict(payload))
    return boxes or None


def boxes_for_chunk(
    chunk: str,
    items: tuple[MillItem, ...] | list[MillItem],
    page: int,
) -> list[dict[str, Any]] | None:
    """Item boxes on `page` whose text overlaps `chunk`. None if none exist."""
    entries: list[tuple[str, dict[str, Any]]] = []
    target = int(page)
    for item in items:
        if int(item.locator) != target or item.bbox is None:
            continue
        body = normalize_text(str(item.text or "")).strip()
        if not body:
            continue
        payload = bbox_to_dict(item.bbox)
        if payload is not None:
            entries.append((body, payload))
    return _match_entries(chunk, entries)


def _load_page_boxes(
    settings: Settings,
    source: str,
) -> dict[int, list[tuple[str, dict[str, Any]]]] | None:
    if not source:
        return None
    path = active_sidecar_path(settings, source)
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _PAGE_BOX_CACHE.get(key)
    if cached is not None:
        _PAGE_BOX_CACHE.move_to_end(key)
        return cached
    try:
        from grain.structure import ParseCacheError, load_cache_payload

        raw = load_cache_payload(path)
    except (OSError, json.JSONDecodeError, ParseCacheError):
        return None
    if not isinstance(raw, dict):
        return None
    by_page: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    for row in raw.get("items") or ():
        if not isinstance(row, dict):
            continue
        raw_box = row.get("bbox")
        if not raw_box:
            continue
        try:
            box = bbox_from_dict(raw_box)
            page = int(row.get("locator") or 1)
        except (TypeError, ValueError, KeyError):
            continue
        payload = bbox_to_dict(box)
        if payload is None:
            continue
        body = normalize_text(str(row.get("text") or "")).strip()
        if not body:
            continue
        by_page.setdefault(page, []).append((body, payload))
    _PAGE_BOX_CACHE[key] = by_page
    while len(_PAGE_BOX_CACHE) > _CACHE_MAX:
        _PAGE_BOX_CACHE.popitem(last=False)
    return by_page


def attach_bboxes(
    hits: list[dict[str, Any]],
    settings: Settings,
) -> list[dict[str, Any]]:
    """Attach sidecar boxes to resolve hits. Missing geometry is explicit null."""
    local_cache: dict[str, dict[int, list[tuple[str, dict[str, Any]]]] | None] = {}
    out: list[dict[str, Any]] = []
    for hit in hits:
        row = dict(hit)
        source = _source_of(hit)
        if source not in local_cache:
            local_cache[source] = _load_page_boxes(settings, source)
        by_page = local_cache[source]
        if not by_page:
            row["bbox"] = None
        else:
            entries = by_page.get(_page_of(hit))
            row["bbox"] = (
                _match_entries(str(hit.get("text") or ""), entries)
                if entries
                else None
            )
        out.append(row)
    return out
