"""Industrial / ops context pack — plant docs, SOPs, equipment tags."""

from __future__ import annotations

import re

from grain.packs.base import ContextPack

_QUERY_STOP = frozenset({"jsa", "jha"})

_SITE_LABEL = re.compile(
    r"\b(?:Bay|Module|Unit|Area|Line|Zone|Building|Room|Tank|Pump|Valve|Project)\s+"
    r"[A-Z0-9][-A-Z0-9]*\b"
)
_HEADER_VAL = re.compile(
    r"(?i)\b("
    r"Equipment\s+ID|Model(?:\s+Number)?|"
    r"Part\s*#|Serial(?:\s*Number)?|Asset\s*ID|Tag(?:\s*Number)?"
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

    for match in _SITE_LABEL.finditer(text or ""):
        add(match.group(0), "custom")
    for match in _HEADER_VAL.finditer(text or ""):
        add(match.group(2).strip(), "header_val")
    return found


INDUSTRIAL = ContextPack(
    id="industrial",
    query_stopwords=_QUERY_STOP,
    layer2_extract=_layer2_extract,
)
