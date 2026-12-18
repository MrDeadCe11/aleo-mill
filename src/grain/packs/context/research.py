"""Research / academic context pack — papers, abstracts, citation headers."""

from __future__ import annotations

import re

from grain.packs.base import ContextPack

_QUERY_STOP = frozenset({"abstract", "doi", "arxiv", "et"})

_HEADER_VAL = re.compile(
    r"(?i)\b("
    r"DOI|arXiv|PMID|ISBN|ISSN|Vol(?:ume)?|Journal|Author(?:s)?|"
    r"Corresponding\s+Author|ORCID"
    r")\s*:\s*([^\n,;]{2,80})"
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


RESEARCH = ContextPack(
    id="research",
    query_stopwords=_QUERY_STOP,
    layer2_extract=_layer2_extract,
)
