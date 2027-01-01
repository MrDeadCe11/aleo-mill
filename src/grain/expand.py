"""Section-bounded context expansion for `resolve(..., expand=True)`.

Query-time only: neighbors are stored spans under the same heading path.
Empty headings are a no-op. Default resolve does not call this.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, Protocol

_JOIN = "\n\n"
_JOIN_LEN = len(_JOIN)
_FIRST_BATCH = 4
_MAX_BATCH = 64


class SpanWindowReader(Protocol):
    """Same-source span lookup used by heading-window expansion."""

    def spans_for_source(self, source: str) -> Sequence[dict[str, Any]]: ...


class SpanNeighborReader(Protocol):
    """Bounded lookup. `span_neighbors` returns the nearest spans first."""

    def span_at(self, source: str, span_id: str) -> dict[str, Any] | None: ...

    def span_neighbors(
        self,
        source: str,
        locus: tuple[int, int, str],
        *,
        before: bool,
        limit: int,
    ) -> Sequence[dict[str, Any]]: ...


# Derived default when EXPAND_MAX_CHARS is 0.
EXPAND_BUDGET_MULTIPLIER = 4
EXPAND_BUDGET_FLOOR = 2400


def expand_budget(chunk_size: int, max_chars: int = 0) -> int:
    """Char budget for expanded text. `max_chars > 0` overrides the derived default."""
    override = int(max_chars)
    if override > 0:
        return override
    return max(int(chunk_size) * EXPAND_BUDGET_MULTIPLIER, EXPAND_BUDGET_FLOOR)


def heading_key(hit: dict[str, Any]) -> tuple[str, ...]:
    raw = hit.get("headings")
    if raw is None:
        raw = (hit.get("metadata") or {}).get("headings") or []
    if isinstance(raw, str):
        text = raw.strip()
        return (text,) if text else ()
    try:
        items = list(raw)
    except TypeError:
        return ()
    out: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if text:
            out.append(text)
    return tuple(out)


def _locus(row: dict[str, Any]) -> tuple[int, int, str]:
    meta = row.get("metadata") or {}
    page = meta.get("page", row.get("page", 0))
    ordinal = meta.get("ordinal", row.get("ordinal", 0))
    return (int(page or 0), int(ordinal or 0), str(row.get("id") or ""))


def _source_of(hit: dict[str, Any]) -> str:
    meta = hit.get("metadata") or {}
    return str(meta.get("source") or hit.get("source") or "")


def _text_of(row: dict[str, Any]) -> str:
    return str(row.get("text") or "")


def _noop(hit: dict[str, Any]) -> dict[str, Any]:
    out = dict(hit)
    cid = str(hit.get("id") or "")
    out["expanded_text"] = _text_of(hit)
    out["expanded_ids"] = [cid] if cid else []
    return out


def expand_hit(
    hit: dict[str, Any],
    neighbors: list[dict[str, Any]],
    *,
    budget: int,
    _ordered: bool = False,
) -> dict[str, Any]:
    """Attach enclosing-section text. Prefer previous neighbors, then following."""
    headings = heading_key(hit)
    if not headings:
        return _noop(hit)

    hit_id = str(hit.get("id") or "")
    ordered = neighbors if _ordered else sorted(neighbors, key=_locus)
    index = next(
        (i for i, row in enumerate(ordered) if str(row.get("id") or "") == hit_id),
        -1,
    )
    if index < 0:
        return _noop(hit)

    return _grow(
        hit,
        ordered[index],
        headings,
        reversed(ordered[:index]),
        iter(ordered[index + 1 :]),
        budget,
    )


def _grow(
    hit: dict[str, Any],
    center: dict[str, Any],
    headings: tuple[str, ...],
    previous: Iterable[dict[str, Any]],
    following: Iterable[dict[str, Any]],
    budget: int,
) -> dict[str, Any]:
    """Take neighbors, nearest first, until the section or budget ends."""
    window: deque[dict[str, Any]] = deque([center])
    total_len = len(_text_of(center))
    cap = max(int(budget), 0)

    for side, push in ((previous, window.appendleft), (following, window.append)):
        for row in side:
            if heading_key(row) != headings:
                break
            added = _JOIN_LEN + len(_text_of(row))
            if total_len + added > cap:
                break
            push(row)
            total_len += added

    out = dict(hit)
    out["expanded_text"] = _JOIN.join(_text_of(row) for row in window)
    out["expanded_ids"] = [str(row.get("id") or "") for row in window]
    return out


def _walk(
    store: SpanNeighborReader, source: str, center: dict[str, Any], *, before: bool
) -> Iterator[dict[str, Any]]:
    """Read neighbors outward in growing batches, only as they are consumed."""
    locus = _locus(center)
    limit = _FIRST_BATCH
    while True:
        rows = store.span_neighbors(source, locus, before=before, limit=limit)
        yield from rows
        if len(rows) < limit:
            return
        locus = _locus(rows[-1])
        limit = min(limit * 2, _MAX_BATCH)


def _expand_bounded(
    hit: dict[str, Any], store: SpanNeighborReader, source: str, budget: int
) -> dict[str, Any]:
    center = store.span_at(source, str(hit.get("id") or ""))
    if center is None:
        return _noop(hit)
    # Each neighbor costs at least the separator, so a spent budget reads nothing.
    if len(_text_of(center)) + _JOIN_LEN > max(int(budget), 0):
        return _grow(hit, center, heading_key(hit), (), (), budget)
    return _grow(
        hit,
        center,
        heading_key(hit),
        _walk(store, source, center, before=True),
        _walk(store, source, center, before=False),
        budget,
    )


def expand_hits(
    hits: list[dict[str, Any]],
    store: SpanWindowReader | SpanNeighborReader,
    *,
    budget: int,
) -> list[dict[str, Any]]:
    """Expand each hit against same-source spans.

    Stores with bounded neighbor lookup read only the window around each hit.
    """
    bounded = all(
        callable(getattr(type(store), name, None)) for name in ("span_at", "span_neighbors")
    )
    cache: dict[str, list[dict[str, Any]]] = {}
    done: dict[tuple[str, str, tuple[str, ...]], dict[str, Any]] = {}
    out: list[dict[str, Any]] = []
    for hit in hits:
        if not heading_key(hit):
            out.append(_noop(hit))
            continue
        source = _source_of(hit)
        if not source:
            out.append(_noop(hit))
            continue
        if bounded:
            key = (source, str(hit.get("id") or ""), heading_key(hit))
            if key not in done:
                done[key] = _expand_bounded(hit, store, source, budget)  # type: ignore[arg-type]
                out.append(done[key])
                continue
            again = dict(hit)
            again["expanded_text"] = done[key]["expanded_text"]
            again["expanded_ids"] = list(done[key]["expanded_ids"])
            out.append(again)
            continue
        if source not in cache:
            cache[source] = sorted(
                list(store.spans_for_source(source) or []), key=_locus
            )
        out.append(expand_hit(hit, cache[source], budget=budget, _ordered=True))
    return out
