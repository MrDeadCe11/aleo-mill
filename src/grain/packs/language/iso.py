"""Load vendored stopwords-iso lists for language packs.

Data: ``language/data/stopwords-iso.json`` from
https://github.com/stopwords-iso/stopwords-iso (no runtime dependency).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_DATA = Path(__file__).resolve().parent / "data" / "stopwords-iso.json"


@lru_cache(maxsize=1)
def _all_lists() -> dict[str, list[str]]:
    return json.loads(_DATA.read_text(encoding="utf-8"))


@lru_cache(maxsize=32)
def iso_stopwords(lang: str) -> frozenset[str]:
    """Casefolded stopwords for an ISO 639-1 code. Empty if unknown.

    Drops pure-digit entries (``10``, ``39``, …) so numeric tokens stay
    available for codes. Keeps letter-bearing tokens only.
    """
    key = str(lang).strip().lower()
    raw_list = _all_lists().get(key) or []
    out: set[str] = set()
    for raw in raw_list:
        if not raw or not any(c.isalpha() for c in raw):
            continue
        out.add(str(raw).casefold())
    return frozenset(out)


def acronym_stops_from_words(
    words: frozenset[str], *, extra: frozenset[str] = frozenset()
) -> frozenset[str]:
    """ALLCAPS acronym noise from short alphabetic stopwords + extras."""
    derived = {w.upper() for w in words if w.isalpha() and 2 <= len(w) <= 6}
    return frozenset(derived | {e.upper() for e in extra})
