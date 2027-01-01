"""Language + context hygiene packs: register, activate, merge.

`LANGUAGE_PACKS` and `CONTEXT_PACKS` are independent lists. Stops/acronyms are
unions across both. Role cues and Layer-2 extractors run language packs first,
then context packs (first role claim wins; Layer-2 concatenates + dedupes).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from grain.packs.base import ContextPack, LanguagePack, Pack
from grain.packs.context import BASE, INDUSTRIAL, RESEARCH
from grain.packs.language import EN

_LANGUAGE: dict[str, Pack] = {}
_CONTEXT: dict[str, Pack] = {}
_DEFAULT_HYGIENE: ActiveHygiene | None = None

DEFAULT_LANGUAGE_PACKS: tuple[str, ...] = ("en",)
DEFAULT_CONTEXT_PACKS: tuple[str, ...] = ("base",)


def register_language(pack: Pack) -> Pack:
    """Register a language pack. Id must be unique within languages."""
    _LANGUAGE[pack.id] = pack
    return pack


def register_context(pack: Pack) -> Pack:
    """Register a context/domain pack. Id must be unique within contexts."""
    _CONTEXT[pack.id] = pack
    return pack


register_language(EN)
register_context(BASE)
register_context(INDUSTRIAL)
register_context(RESEARCH)


@dataclass(frozen=True)
class ActiveHygiene:
    """Merged view of active language + context packs."""

    language_ids: tuple[str, ...]
    context_ids: tuple[str, ...]
    stopwords: frozenset[str]
    query_stopwords: frozenset[str]
    acronym_stop: frozenset[str]
    packs: tuple[Pack, ...]  # languages then contexts

    @property
    def ids(self) -> tuple[str, ...]:
        """All active pack ids (languages then contexts)."""
        return self.language_ids + self.context_ids

    def infer_role(self, text: str) -> str | None:
        for pack in self.packs:
            if pack.infer_role is None:
                continue
            role = pack.infer_role(text)
            if role:
                return role
        return None

    def layer2_candidates(self, text: str) -> list[tuple[str, str, str]]:
        out: list[tuple[str, str, str]] = []
        seen: set[str] = set()
        for pack in self.packs:
            if pack.layer2_extract is None:
                continue
            for raw, kind, key in pack.layer2_extract(text):
                if key in seen:
                    continue
                seen.add(key)
                out.append((raw, kind, key))
        return out


def available_languages() -> tuple[str, ...]:
    return tuple(sorted(_LANGUAGE))


def available_contexts() -> tuple[str, ...]:
    return tuple(sorted(_CONTEXT))


def _resolve(
    registry: dict[str, Pack],
    ids: Sequence[str],
    *,
    kind: str,
    default: Sequence[Pack] | None = None,
) -> list[Pack]:
    packs: list[Pack] = []
    for pack_id in ids:
        key = str(pack_id).strip().lower()
        if not key:
            continue
        pack = registry.get(key)
        if pack is None:
            known = ", ".join(sorted(registry)) or "(none)"
            raise ValueError(f"Unknown {kind} pack {pack_id!r}; known: {known}")
        if pack not in packs:
            packs.append(pack)
    if not packs and default is not None:
        return list(default)
    return packs


def activate(
    language_ids: Sequence[str] | None = None,
    context_ids: Sequence[str] | None = None,
) -> ActiveHygiene:
    """Build a merged hygiene view. Defaults: `en` + `base`."""
    if language_ids is None:
        lang_ids, lang_default = DEFAULT_LANGUAGE_PACKS, [EN]
    else:
        lang_ids, lang_default = tuple(language_ids), None
    langs = _resolve(_LANGUAGE, lang_ids, kind="language", default=lang_default)
    if not langs:
        langs = [EN]

    # None → default `base`; explicit () → no context packs.
    if context_ids is None:
        ctx_ids, ctx_default = DEFAULT_CONTEXT_PACKS, [BASE]
    else:
        ctx_ids, ctx_default = tuple(context_ids), None
    ctxs = _resolve(_CONTEXT, ctx_ids, kind="context", default=ctx_default)
    packs = langs + ctxs
    stop: set[str] = set()
    query_stop: set[str] = set()
    acronym: set[str] = set()
    for pack in packs:
        stop |= set(pack.stopwords)
        query_stop |= set(pack.query_stopwords)
        acronym |= set(pack.acronym_stop)
    return ActiveHygiene(
        language_ids=tuple(p.id for p in langs),
        context_ids=tuple(p.id for p in ctxs),
        stopwords=frozenset(stop),
        query_stopwords=frozenset(query_stop),
        acronym_stop=frozenset(acronym),
        packs=tuple(packs),
    )


def default_hygiene() -> ActiveHygiene:
    """Immutable default packs (`en` + `base`) for callers that omit hygiene."""
    global _DEFAULT_HYGIENE
    if _DEFAULT_HYGIENE is None:
        _DEFAULT_HYGIENE = activate(DEFAULT_LANGUAGE_PACKS, DEFAULT_CONTEXT_PACKS)
    return _DEFAULT_HYGIENE


def hygiene_from_settings(settings) -> ActiveHygiene:
    """Build hygiene from settings pack ids. Does not store process state."""
    return activate(
        getattr(settings, "language_packs", DEFAULT_LANGUAGE_PACKS),
        getattr(settings, "context_packs", DEFAULT_CONTEXT_PACKS),
    )


def resolve_hygiene(hygiene: ActiveHygiene | None) -> ActiveHygiene:
    return default_hygiene() if hygiene is None else hygiene


def parse_pack_ids(
    raw: str | None,
    *,
    default: tuple[str, ...] = (),
    allow_off: bool = True,
) -> tuple[str, ...]:
    """Parse comma-separated pack ids.

    Blank → `default`. With `allow_off`, `none`/`off`/`false` → ().
    """
    if not raw or not str(raw).strip():
        return default
    cleaned = str(raw).strip().lower()
    if allow_off and cleaned in {"none", "off", "false"}:
        return ()
    out: list[str] = []
    for part in cleaned.split(","):
        pack_id = part.strip()
        if pack_id and pack_id not in out:
            out.append(pack_id)
    return tuple(out) if out else default


def parse_language_packs(raw: str | None) -> tuple[str, ...]:
    """Parse `LANGUAGE_PACKS=en` or `en,el` (default `en`)."""
    return parse_pack_ids(raw, default=DEFAULT_LANGUAGE_PACKS, allow_off=False)


def parse_context_packs(raw: str | None) -> tuple[str, ...]:
    """Parse `CONTEXT_PACKS=base` or `base,industrial` (default `base`)."""
    return parse_pack_ids(raw, default=DEFAULT_CONTEXT_PACKS, allow_off=True)
