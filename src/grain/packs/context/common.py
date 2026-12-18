"""Base context pack — document chrome useful in every corpus."""

from __future__ import annotations

import re

from grain.packs.base import ContextPack

_QUERY_STOP = frozenset({"filename", "document"})

# Doc-structure chrome (not entities). Keep out of Layer-1 acronym needles.
_ACRONYM_STOP = frozenset(
    {
        "REV", "VER", "FIG", "EQ", "REF", "SEC",
        "TBL", "TAB", "CH", "CHAP", "APP", "ANNEX",
        "VOL", "PG", "PP", "PGS", "ED", "EDN",
        "NO", "NOS", "EX", "SCH",
    }
)

_HEADER_VAL = re.compile(
    r"(?i)\b("
    r"Document\s*#|Doc(?:ument)?\s*(?:No\.?|Number|ID)|"
    r"Rev(?:ision)?|Version|Filename|File\s*name|"
    r"Reference|Ref(?:\.?\s*No\.?)?"
    r")\s*:\s*([^\n,;]{2,60})"
)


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

    for match in _HEADER_VAL.finditer(text or ""):
        add(match.group(2).strip(), "header_val")
    return found


BASE = ContextPack(
    id="base",
    query_stopwords=_QUERY_STOP,
    acronym_stop=_ACRONYM_STOP,
    layer2_extract=_layer2_extract,
)
