"""Shared pack shape for language and context hygiene packs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

# text -> role name, or None if this pack makes no claim
RoleFn = Callable[[str], str | None]
# text -> [(raw, kind, key), ...]
Layer2Fn = Callable[[str], list[tuple[str, str, str]]]


@dataclass(frozen=True)
class Pack:
    """One language or context pack. Multiple packs merge at activate time."""

    id: str
    stopwords: frozenset[str] = field(default_factory=frozenset)
    query_stopwords: frozenset[str] = field(default_factory=frozenset)
    acronym_stop: frozenset[str] = field(default_factory=frozenset)
    infer_role: RoleFn | None = None
    layer2_extract: Layer2Fn | None = None


# Aliases — same shape; registries keep the dimensions apart.
LanguagePack = Pack
ContextPack = Pack
