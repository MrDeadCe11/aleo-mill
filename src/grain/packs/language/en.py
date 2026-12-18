"""Built-in English language pack (linguistic only — no domain cues)."""

from __future__ import annotations

import re

from grain.packs.base import LanguagePack
from grain.packs.language.iso import acronym_stops_from_words, iso_stopwords

_STOP = iso_stopwords("en")

_QUERY_STOP = frozenset({"should", "write", "about"})

# Doc/web chrome not always in stopwords-iso; unioned with short ISO stops.
_ACRONYM_EXTRA = frozenset(
    {
        "PDF", "DOC", "URL", "HTTP", "HTTPS", "WWW", "COM", "ORG", "INC", "LLC",
        "USA", "UTC", "EST", "PST", "NOTE", "PAGE", "ITEM", "STEP", "DATE",
        "NAME", "TYPE",
    }
)
_ACRONYM_STOP = acronym_stops_from_words(_STOP, extra=_ACRONYM_EXTRA)

_TOC_HINT = re.compile(
    r"\b(table of contents|contents|list of (figures|tables))\b",
    re.IGNORECASE,
)
_INDEX_HINT = re.compile(r"(?im)(?:^|\n)\s*(?:subject |author )?index\s*$")
_COVER_HINT = re.compile(
    r"\b(confidential|proprietary|all rights reserved|copyright\s+©|\u00a9)\b",
    re.IGNORECASE,
)
# Generic Title Case phrases (domain site labels live in context packs).
_PROPER_PHRASE = re.compile(
    r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z0-9]+){1,3}\b"
)


def _infer_role(text: str) -> str | None:
    sample = (text or "").strip()
    if not sample:
        return None
    low = sample.casefold()
    lines = [ln.strip() for ln in sample.splitlines() if ln.strip()]
    if _TOC_HINT.search(sample) and len(lines) <= 80:
        dotted = sum(1 for ln in lines if re.search(r"\.{3,}\s*\d+\s*$", ln))
        if dotted >= max(3, len(lines) // 4) or len(lines) < 12:
            return "toc"
    if _INDEX_HINT.search(sample[:200]) and len(lines) > 8:
        page_refs = sum(1 for ln in lines if re.search(r"\d+\s*$", ln) and len(ln) < 80)
        short = sum(1 for ln in lines if len(ln) < 60)
        if page_refs >= max(4, len(lines) // 3) or short >= max(6, (len(lines) * 2) // 3):
            return "index"
    if (
        len(sample) < 400
        and len(lines) <= 8
        and _COVER_HINT.search(sample)
        and not any(c.isdigit() for c in sample[:80])
    ):
        return "cover"
    if len(lines) <= 6 and len(sample) < 240 and not any(c.isdigit() for c in sample[:40]):
        if any(w in low for w in ("manual", "handbook", "procedure", "guide", "policy")):
            return "cover"
    return None


def _layer2_extract(text: str) -> list[tuple[str, str, str]]:
    from grain.needles.model import normalize_needle

    found: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    def add(raw: str, kind: str) -> None:
        key = normalize_needle(raw)
        if not key or key in seen:
            return
        seen.add(key)
        found.append((raw.strip(), kind, key))

    for match in _PROPER_PHRASE.finditer(text or ""):
        add(match.group(0), "custom")
    return found


EN = LanguagePack(
    id="en",
    stopwords=_STOP,
    query_stopwords=_QUERY_STOP,
    acronym_stop=_ACRONYM_STOP,
    infer_role=_infer_role,
    layer2_extract=_layer2_extract,
)
