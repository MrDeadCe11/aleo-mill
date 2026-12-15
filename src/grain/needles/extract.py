"""Layer-1 identifier extraction + pluggable extractors."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from grain.needles.model import Needle, normalize_needle

_CAS = re.compile(r"\b\d{2,7}-\d{2}-\d\b")
_DECIMAL_CODE = re.compile(r"\b\d{3,4}\.\d{1,4}\b")
_TAG = re.compile(r"\b[A-Za-z0-9]+(?:[-./_][A-Za-z0-9]+)+\b")
_ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")

_ACRONYM_STOP = frozenset(
    {
        "THE", "AND", "FOR", "ARE", "BUT", "NOT", "YOU", "ALL", "CAN", "HAD",
        "HER", "WAS", "ONE", "OUR", "OUT", "HAS", "HIS", "HOW", "ITS", "MAY",
        "NEW", "NOW", "OLD", "SEE", "WAY", "WHO", "BOY", "DID", "GET", "LET",
        "PUT", "SAY", "SHE", "TOO", "USE", "PDF", "DOC", "URL", "HTTP", "HTTPS",
        "WWW", "COM", "ORG", "INC", "LLC", "USA", "UTC", "EST", "PST", "AM",
        "PM", "NOTE", "PAGE", "ITEM", "STEP", "DATE", "NAME", "TYPE", "FROM",
        "WITH", "THIS", "THAT", "WHEN", "WHAT", "WHERE", "WHICH", "WILL", "ALSO",
        "THAN", "THEN", "INTO", "OVER", "SUCH", "ONLY", "OTHER", "AFTER", "BEFORE",
    }
)

Extractor = Callable[[str], list[tuple[str, str, str]]]  # (raw, kind, key)
_EXTRACTORS: list[Extractor] = []


def register_extractor(fn: Extractor) -> Extractor:
    """Register a domain extractor: `text -> [(raw, kind, key), ...]`."""
    if fn not in _EXTRACTORS:
        _EXTRACTORS.append(fn)
    return fn


def _structural_extract(text: str) -> list[tuple[str, str, str]]:
    found: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    def add(raw: str, kind: str) -> None:
        key = normalize_needle(raw)
        if not key or key in seen:
            return
        seen.add(key)
        found.append((raw, kind, key))

    for match in _CAS.finditer(text):
        add(match.group(0), "entity_num")
    for match in _DECIMAL_CODE.finditer(text):
        add(match.group(0), "code")
    for match in _TAG.finditer(text):
        raw = match.group(0)
        if not re.search(r"[A-Za-z]", raw) or not re.search(r"\d", raw):
            continue
        add(raw, "code")
    for match in _ACRONYM.finditer(text):
        raw = match.group(0)
        if raw in _ACRONYM_STOP:
            continue
        add(raw, "acronym")
    return found


register_extractor(_structural_extract)


def extract_needles(
    text: str,
    *,
    span_id: str = "",
    source: str = "",
    is_alt: bool = False,
    confidence: float = 1.0,
) -> list[Needle]:
    """Run all Layer-1 extractors on `text` and attach span locus."""
    out: list[Needle] = []
    seen: set[str] = set()
    for extractor in _EXTRACTORS:
        for raw, kind, key in extractor(text or ""):
            needle = Needle(
                key=key,
                raw=raw,
                kind=kind,
                span_id=span_id,
                source=source,
                is_alt=is_alt,
                confidence=confidence,
            )
            rid = needle.row_id() if span_id else f"{key}|{kind}|{raw}"
            if rid in seen:
                continue
            seen.add(rid)
            out.append(needle)
    return out


def keys_from_query(query: str) -> list[str]:
    """Layer-1 keys present in a query (order preserved, deduped)."""
    keys: list[str] = []
    seen: set[str] = set()
    for needle in extract_needles(query or ""):
        if needle.key in seen:
            continue
        seen.add(needle.key)
        keys.append(needle.key)
    return keys


def needles_for_chunks(
    chunks: Sequence[dict],
    *,
    is_alt: bool = False,
    confidence: float = 1.0,
) -> list[Needle]:
    """Extract Layer-1 needles for a batch of ingest chunk dicts."""
    out: list[Needle] = []
    for chunk in chunks:
        out.extend(
            extract_needles(
                str(chunk.get("chunk") or ""),
                span_id=str(chunk.get("id") or ""),
                source=str(chunk.get("path") or ""),
                is_alt=is_alt,
                confidence=confidence,
            )
        )
    return out
