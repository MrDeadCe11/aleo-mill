"""Needle row model + normalize / phrase match."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Needle:
    """One indexed identifier occurrence tied to a span (optional until persist)."""

    key: str
    raw: str
    kind: str
    span_id: str = ""
    source: str = ""
    is_alt: bool = False
    confidence: float = 1.0

    def row_id(self) -> str:
        alt = "1" if self.is_alt else "0"
        return f"{self.span_id}|{self.key}|{alt}"

    def to_row(self) -> dict:
        data = asdict(self)
        data["id"] = self.row_id()
        return data

    @classmethod
    def from_row(cls, row: dict) -> Needle:
        return cls(
            key=str(row.get("key") or ""),
            raw=str(row.get("raw") or ""),
            kind=str(row.get("kind") or "custom"),
            span_id=str(row.get("span_id") or ""),
            source=str(row.get("source") or ""),
            is_alt=bool(row.get("is_alt", False)),
            confidence=float(row.get("confidence") or 1.0),
        )


def normalize_needle(raw: str) -> str:
    """Shared lookup key: casefold, strip, collapse internal whitespace."""
    return " ".join(str(raw or "").casefold().split())


def canonical_needle_key(
    raw: str,
    *,
    exclude: set[str] | None = None,
    aliases: dict[str, str] | None = None,
) -> str | None:
    """Normalize, drop excluded surfaces, alias, then drop excluded canonicals."""
    key = normalize_needle(raw)
    if not key:
        return None
    excluded = exclude or set()
    if key in excluded:
        return None
    canonical = normalize_needle((aliases or {}).get(key, key))
    if not canonical or canonical in excluded:
        return None
    return canonical


@lru_cache(maxsize=4096)
def _phrase_pattern(needle: str) -> re.Pattern[str]:
    parts = [re.escape(part) for part in needle.split() if part]
    if not parts:
        return re.compile(r"(?!)")
    return re.compile(r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)")


def phrase_in_text(phrase: str, text: str) -> bool:
    """True when `phrase` appears in `text` as a whole-token sequence."""
    needle = normalize_needle(phrase)
    hay = normalize_needle(text)
    if not needle or not hay:
        return False
    if needle == hay:
        return True
    return _phrase_pattern(needle).search(hay) is not None
