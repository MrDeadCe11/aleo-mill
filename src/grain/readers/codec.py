"""MillDocument JSON codec. Sidecars store Mill structure only."""

from __future__ import annotations

from typing import Any

from grain.readers.base import BBox, MillDocument, MillItem


def bbox_to_dict(box: BBox | None) -> dict[str, Any] | None:
    if box is None:
        return None
    return {
        "x": box.x,
        "y": box.y,
        "w": box.w,
        "h": box.h,
        "page_w": box.page_w,
        "page_h": box.page_h,
    }


def bbox_from_dict(raw: dict[str, Any] | None) -> BBox | None:
    if not raw:
        return None
    return BBox(
        x=float(raw["x"]),
        y=float(raw["y"]),
        w=float(raw["w"]),
        h=float(raw["h"]),
        page_w=None if raw.get("page_w") is None else float(raw["page_w"]),
        page_h=None if raw.get("page_h") is None else float(raw["page_h"]),
    )


def item_to_dict(item: MillItem) -> dict[str, Any]:
    out: dict[str, Any] = {
        "kind": item.kind,
        "text": item.text,
        "locator": item.locator,
    }
    if item.headings:
        out["headings"] = list(item.headings)
    if item.locator_type != "page":
        out["locator_type"] = item.locator_type
    box = bbox_to_dict(item.bbox)
    if box is not None:
        out["bbox"] = box
    if item.prov is not None:
        out["prov"] = item.prov
    return out


def item_from_dict(raw: dict[str, Any]) -> MillItem:
    headings = raw.get("headings") or ()
    return MillItem(
        kind=str(raw.get("kind") or "paragraph"),
        text=str(raw.get("text") or ""),
        headings=tuple(str(h) for h in headings),
        locator=int(raw.get("locator") or 1),
        locator_type=str(raw.get("locator_type") or "page"),
        bbox=bbox_from_dict(raw.get("bbox")),
        prov=raw.get("prov"),
    )


def document_to_dict(doc: MillDocument) -> dict[str, Any]:
    return {
        "source": doc.source,
        "reader_id": doc.reader_id,
        "locator_type": doc.locator_type,
        "items": [item_to_dict(item) for item in doc.items],
        "fallback_from": doc.fallback_from,
        "readers_ran": list(doc.readers_ran),
    }


def document_from_dict(raw: dict[str, Any]) -> MillDocument:
    items = tuple(item_from_dict(row) for row in (raw.get("items") or []))
    ran = raw.get("readers_ran") or ()
    return MillDocument(
        source=str(raw.get("source") or ""),
        reader_id=str(raw.get("reader_id") or ""),
        locator_type=str(raw.get("locator_type") or "page"),
        items=items,
        fallback_from=str(raw.get("fallback_from") or ""),
        readers_ran=tuple(str(x) for x in ran),
    )
