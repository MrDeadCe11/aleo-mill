"""Needles HITL: Layer-2 discovery, overrides, policy, apply, query match.

Prefer imports from `grain.needles`. This module holds discover/apply/override
logic; Layer-1 extractors live in `grain.needles.extract`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from grain.needles.extract import extract_needles
from grain.needles.model import (
    Needle,
    canonical_needle_key,
    normalize_needle,
    phrase_in_text,
)
from grain.packs import ActiveHygiene, hygiene_from_settings, resolve_hygiene
from grain.store.corpus import (
    CorpusError,
    CorpusNotInitialized,
    bound_corpus_id,
    open_corpus_state,
    state_db_path,
)
from mill.config import Settings

if TYPE_CHECKING:
    from grain.store import SpanStore

# Script-agnostic mixed alnum tokens; language proper-phrases live in packs.
_ODD_TOKEN = re.compile(r"\b(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9][A-Za-z0-9._/-]{2,24}\b")

_SKIP_ROLES = frozenset({"toc", "index", "cover", "boilerplate"})
_DISCOVERED_BATCH = 500


@dataclass
class NeedleOverrides:
    """Human-curated include/exclude/aliases; never overwritten by discover."""

    include: list[dict[str, Any]] = field(default_factory=list)
    exclude: set[str] = field(default_factory=set)
    # surface form (normalized) -> canonical key
    aliases: dict[str, str] = field(default_factory=dict)

    def is_excluded(self, key_or_raw: str) -> bool:
        return normalize_needle(key_or_raw) in self.exclude


@dataclass(frozen=True)
class DiscoveredCandidate:
    key: str
    kind: str
    df: int
    count: int
    samples: tuple[str, ...]
    layer: int  # 1 or 2


def _corpus_state_path(settings: Settings) -> Path:
    corpus_id = bound_corpus_id(settings)
    if corpus_id is None:
        raise CorpusNotInitialized("corpus is not initialized")
    return state_db_path(Path(settings.lance_dir), corpus_id)


def discovered_path(settings: Settings) -> Path:
    return _corpus_state_path(settings)


def overrides_path(settings: Settings | None = None) -> Path:
    """Corpus `state.db` that holds needle overrides. Sibling-root YAML is not used."""
    if settings is None:
        raise CorpusError("needle overrides require settings")
    return _corpus_state_path(settings)


def phrases_path(settings: Settings) -> Path:
    """Corpus `state.db` that holds applied Layer-2 / include phrases."""
    return _corpus_state_path(settings)


def _overrides_from_yaml(target: Path) -> NeedleOverrides:
    if not target.is_file():
        return NeedleOverrides()
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    exclude: set[str] = set()
    for item in data.get("exclude") or []:
        if isinstance(item, str):
            exclude.add(normalize_needle(item))
        elif isinstance(item, dict) and (item.get("key") or item.get("raw")):
            exclude.add(normalize_needle(str(item.get("key") or item.get("raw"))))

    include: list[dict[str, Any]] = []
    aliases: dict[str, str] = {}
    for item in data.get("include") or []:
        if isinstance(item, str):
            raw = item
            key = normalize_needle(raw)
            include.append({"raw": raw, "key": key, "kind": "custom", "aliases": []})
            continue
        if not isinstance(item, dict):
            continue
        raw = str(item.get("raw") or item.get("key") or "").strip()
        if not raw:
            continue
        key = normalize_needle(str(item.get("key") or raw))
        kind = str(item.get("kind") or "custom")
        alias_list = item.get("aliases") or []
        if not isinstance(alias_list, list):
            alias_list = []
        include.append(
            {
                "raw": raw,
                "key": key,
                "kind": kind,
                "aliases": [str(a) for a in alias_list],
            }
        )
        for alias in alias_list:
            aliases[normalize_needle(str(alias))] = key
        aliases[normalize_needle(raw)] = key

    # Top-level aliases map (optional)
    for alias, canonical in (data.get("aliases") or {}).items():
        aliases[normalize_needle(str(alias))] = normalize_needle(str(canonical))

    return NeedleOverrides(include=include, exclude=exclude, aliases=aliases)


def load_overrides_state(settings: Settings) -> NeedleOverrides:
    if bound_corpus_id(settings) is None:
        return NeedleOverrides()
    include: list[dict[str, Any]] = []
    exclude: set[str] = set()
    aliases: dict[str, str] = {}
    with open_corpus_state(settings) as con:
        rows = con.execute(
            "SELECT kind, key, raw, alias_of FROM needle_overrides ORDER BY kind, key, raw"
        ).fetchall()
    include_aliases: dict[str, list[str]] = {}
    include_raw: dict[str, str] = {}
    alias_rows: list[tuple[str, str, str]] = []
    for kind, key, raw, alias_of in rows:
        kind_s = str(kind)
        key_s = normalize_needle(str(key))
        raw_s = str(raw or "")
        alias_s = normalize_needle(str(alias_of or ""))
        if kind_s == "exclude":
            exclude.add(key_s)
        elif kind_s == "include":
            include_raw[key_s] = raw_s or key_s
            include_aliases.setdefault(key_s, [])
            aliases[key_s] = key_s
        elif kind_s == "alias" and alias_s:
            alias_rows.append((key_s, raw_s or key_s, alias_s))
    for key_s, raw_s, alias_s in alias_rows:
        aliases[key_s] = alias_s
        if alias_s in include_aliases and key_s != alias_s:
            if raw_s not in include_aliases[alias_s]:
                include_aliases[alias_s].append(raw_s)
    for key_s, raw_s in include_raw.items():
        include.append(
            {
                "raw": raw_s,
                "key": key_s,
                "kind": "custom",
                "aliases": include_aliases.get(key_s, []),
            }
        )
    return NeedleOverrides(include=include, exclude=exclude, aliases=aliases)


def load_overrides(path: Path | Settings | None = None) -> NeedleOverrides:
    """Load overrides from `state.db` (Settings) or an explicit YAML file (Path)."""
    if isinstance(path, Settings):
        return load_overrides_state(path)
    if path is None:
        return NeedleOverrides()
    return _overrides_from_yaml(Path(path))


def write_overrides_rows(con, overrides: NeedleOverrides) -> None:
    """Replace `needle_overrides` on an open connection. Caller owns the transaction."""
    con.execute("DELETE FROM needle_overrides")
    alias_rows: dict[str, tuple[str, str]] = {}
    for item in overrides.include:
        raw = str(item.get("raw") or item.get("key") or "").strip()
        key = normalize_needle(str(item.get("key") or raw))
        if not key:
            continue
        con.execute(
            "INSERT OR REPLACE INTO needle_overrides (kind, key, raw, alias_of) "
            "VALUES ('include', ?, ?, '')",
            (key, raw or key),
        )
        for alias in item.get("aliases") or []:
            alias_key = normalize_needle(str(alias))
            if alias_key:
                alias_rows[alias_key] = (str(alias), key)
    for key in sorted(overrides.exclude):
        norm = normalize_needle(key)
        if norm:
            con.execute(
                "INSERT OR REPLACE INTO needle_overrides (kind, key, raw, alias_of) "
                "VALUES ('exclude', ?, ?, '')",
                (norm, key),
            )
    for alias, canonical in overrides.aliases.items():
        alias_key = normalize_needle(alias)
        canon = normalize_needle(canonical)
        if alias_key and canon:
            alias_rows[alias_key] = (alias, canon)
    for alias_key, (raw, canon) in alias_rows.items():
        con.execute(
            "INSERT OR REPLACE INTO needle_overrides (kind, key, raw, alias_of) "
            "VALUES ('alias', ?, ?, ?)",
            (alias_key, raw, canon),
        )


def save_overrides_state(settings: Settings, overrides: NeedleOverrides) -> Path:
    with open_corpus_state(settings, write=True) as con:
        con.execute("BEGIN IMMEDIATE")
        try:
            write_overrides_rows(con, overrides)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
    return overrides_path(settings)


def save_overrides_yaml(overrides: NeedleOverrides, path: Path) -> Path:
    payload = {
        "include": list(overrides.include),
        "exclude": sorted(overrides.exclude),
        "aliases": dict(sorted(overrides.aliases.items())),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def load_applied_phrases(settings: Settings) -> list[str]:
    if bound_corpus_id(settings) is None:
        return []
    with open_corpus_state(settings) as con:
        rows = con.execute("SELECT key FROM needle_phrases ORDER BY key").fetchall()
    return [str(row[0]) for row in rows if str(row[0]).strip()]


def save_applied_phrases(settings: Settings, phrases: Sequence[str]) -> Path:
    cleaned = sorted({normalize_needle(p) for p in phrases if normalize_needle(p)})
    with open_corpus_state(settings, write=True) as con:
        con.execute("BEGIN IMMEDIATE")
        try:
            con.execute("DELETE FROM needle_phrases")
            for key in cleaned:
                con.execute("INSERT INTO needle_phrases (key) VALUES (?)", (key,))
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
    return phrases_path(settings)


def _layer2_candidates(
    text: str, hygiene: ActiveHygiene | None = None
) -> list[tuple[str, str, str]]:
    """Layer-2 shapes: language packs + structural odd tokens."""
    hyg = resolve_hygiene(hygiene)
    found: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    def add(raw: str, kind: str) -> None:
        key = normalize_needle(raw)
        if not key or key in seen:
            return
        seen.add(key)
        found.append((raw.strip(), kind, key))

    for raw, kind, key in hyg.layer2_candidates(text or ""):
        if key in seen:
            continue
        seen.add(key)
        found.append((raw, kind, key))

    for match in _ODD_TOKEN.finditer(text or ""):
        raw = match.group(0)
        if extract_needles(raw, hygiene=hyg):
            continue
        add(raw, "custom")
    return found


class _Tally:
    """Running counts for one candidate.

    `docs` is a single document number until a second document appears, so
    one-document candidates cost no set.
    """

    __slots__ = ("df", "count", "docs", "samples")

    def __init__(self) -> None:
        self.df = 0
        self.count = 0
        self.docs: int | set[int] = -1
        self.samples: list[str] = []

    def add(self, raw: str, doc: int) -> None:
        self.count += 1
        if doc >= 0:
            docs = self.docs
            if self.df == 0:
                self.docs = doc
                self.df = 1
            elif isinstance(docs, int):
                if docs != doc:
                    self.docs = {docs, doc}
                    self.df = 2
            elif doc not in docs:
                docs.add(doc)
                self.df += 1
        if raw and len(self.samples) < 5 and raw not in self.samples:
            self.samples.append(raw)


def discover_needles(
    store: SpanStore,
    *,
    min_df: int = 2,
    max_df_fraction: float = 0.2,
    on_status=None,
    on_progress=None,
    hygiene: ActiveHygiene | None = None,
) -> list[DiscoveredCandidate]:
    """Scan spans; return Layer-1 corpus stats + Layer-2 candidates in the df band."""
    from mill.progress import notify

    if hygiene is None:
        store_settings = getattr(store, "settings", None)
        if store_settings is not None:
            hygiene = hygiene_from_settings(store_settings)

    doc_numbers: dict[str, int] = {}
    stats: dict[tuple[str, str, int], _Tally] = {}

    def bump(key: str, kind: str, layer: int, raw: str, doc: int) -> None:
        slot = stats.get((key, kind, layer))
        if slot is None:
            slot = stats[(key, kind, layer)] = _Tally()
        slot.add(raw, doc)

    expected = int(store.count()) if on_status is not None or on_progress is not None else 0
    seen = 0
    reported = 0

    def report(current: int, total: int) -> None:
        notify(
            on_status,
            on_progress,
            current=current,
            total=max(total, 1),
            message=f"Scanning spans {current} of {total}",
            stage="Needles discover",
        )

    for index, row in enumerate(store.iter_spans(), 1):
        seen = index
        if index == 1 or index == expected or index % 50 == 0:
            report(index, max(expected, index))
            reported = index
        source = str(row.get("source") or "")
        doc = doc_numbers.setdefault(source, len(doc_numbers)) if source else -1
        role = str(row.get("role") or "body")
        if role in _SKIP_ROLES:
            continue
        text = str(row.get("text") or "")
        if not text.strip():
            continue
        for needle in extract_needles(text, hygiene=hygiene):
            bump(needle.key, needle.kind, 1, needle.raw, doc)
        for raw, kind, key in _layer2_candidates(text, hygiene):
            bump(key, kind, 2, raw, doc)
    if seen > reported:
        report(seen, seen)

    max_df = max(min_df, int(max(1, len(doc_numbers)) * max_df_fraction))
    out: list[DiscoveredCandidate] = []
    while stats:
        (key, kind, layer), slot = stats.popitem()
        if layer == 2 and (slot.df < min_df or slot.df > max_df):
            continue
        out.append(
            DiscoveredCandidate(
                key=key,
                kind=kind,
                df=slot.df,
                count=slot.count,
                samples=tuple(slot.samples),
                layer=layer,
            )
        )
    # Ties keep first-seen order.
    out.reverse()
    out.sort(key=lambda c: (-c.layer, -c.df, -c.count, c.key))
    return out


def write_discovered(
    settings: Settings,
    candidates: Iterable[DiscoveredCandidate],
) -> Path:
    """Replace discovered candidates in bounded batches within one transaction."""
    import json

    rows = (
        (
            candidate.key,
            candidate.kind,
            int(candidate.layer),
            int(candidate.df),
            int(candidate.count),
            json.dumps(list(candidate.samples), ensure_ascii=False),
        )
        for candidate in candidates
    )
    with open_corpus_state(settings, write=True) as con:
        con.execute("BEGIN IMMEDIATE")
        try:
            con.execute("DELETE FROM needle_discovered")
            while batch := list(islice(rows, _DISCOVERED_BATCH)):
                con.executemany(
                    "INSERT INTO needle_discovered (key, kind, layer, df, count, samples) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    batch,
                )
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
    return discovered_path(settings)


def load_discovered(settings: Settings) -> list[DiscoveredCandidate]:
    if bound_corpus_id(settings) is None:
        return []
    import json

    out: list[DiscoveredCandidate] = []
    with open_corpus_state(settings) as con:
        rows = con.execute(
            "SELECT key, kind, layer, df, count, samples FROM needle_discovered"
        ).fetchall()
    for key, kind, layer, df, count, samples in rows:
        norm = normalize_needle(str(key or ""))
        if not norm:
            continue
        try:
            parsed = json.loads(str(samples or "[]"))
        except json.JSONDecodeError:
            parsed = []
        if not isinstance(parsed, list):
            parsed = []
        out.append(
            DiscoveredCandidate(
                key=norm,
                kind=str(kind or "custom"),
                df=int(df or 0),
                count=int(count or 0),
                samples=tuple(str(s) for s in parsed),
                layer=int(layer or 2),
            )
        )
    return out


def _accepted_layer2_keys(
    discovered: Sequence[DiscoveredCandidate],
    overrides: NeedleOverrides,
) -> dict[str, str]:
    """key -> kind for Layer-2 candidates not excluded."""
    accepted: dict[str, str] = {}
    for cand in discovered:
        if cand.layer != 2:
            continue
        if _canonical_from_overrides(cand.key, overrides) is None:
            continue
        if any(
            normalize_needle(s) and _canonical_from_overrides(s, overrides) is None
            for s in cand.samples
        ):
            continue
        accepted[cand.key] = cand.kind
    return accepted


@dataclass(frozen=True)
class NeedlePolicy:
    """Shared Layer-1/2 + override rules for ingest refresh and apply."""

    overrides: NeedleOverrides
    layer2: dict[str, str]  # key -> kind
    include_keys: dict[str, dict[str, Any]]

    @property
    def phrase_keys(self) -> set[str]:
        keys: set[str] = set()

        def keep(surface: str) -> None:
            if (
                canonical_needle_key(
                    surface,
                    exclude=self.overrides.exclude,
                    aliases=self.overrides.aliases,
                )
                is None
            ):
                return
            norm = normalize_needle(surface)
            if norm:
                keys.add(norm)

        for key in self.layer2:
            keep(key)
        for key in self.include_keys:
            keep(key)
        for alias, canonical in self.overrides.aliases.items():
            keep(alias)
            keep(canonical)
        return keys


def load_needle_policy(
    settings: Settings,
    *,
    overrides: NeedleOverrides | None = None,
    discovered: Sequence[DiscoveredCandidate] | None = None,
) -> NeedlePolicy:
    """Resolve overrides + accepted Layer-2 keys (same rules for apply and ingest)."""
    ov = overrides if overrides is not None else load_overrides(settings)
    found = list(discovered) if discovered is not None else load_discovered(settings)
    layer2 = _accepted_layer2_keys(found, ov)
    include_keys: dict[str, dict[str, Any]] = {}
    for item in ov.include:
        key = normalize_needle(str(item.get("key") or ""))
        if not key or _canonical_from_overrides(key, ov) is None:
            continue
        include_keys[key] = item
    return NeedlePolicy(overrides=ov, layer2=layer2, include_keys=include_keys)


def _canonical_from_overrides(raw: str, overrides: NeedleOverrides) -> str | None:
    return canonical_needle_key(
        raw, exclude=overrides.exclude, aliases=overrides.aliases
    )


def _canonical_include_surface(
    surface: str, key: str, overrides: NeedleOverrides
) -> str | None:
    """Map an include surface to its canonical key unless the surface is excluded."""
    if not surface or overrides.is_excluded(surface):
        return None
    mapped = overrides.aliases.get(normalize_needle(surface), key)
    return _canonical_from_overrides(mapped, overrides)


def needles_for_span(
    text: str,
    *,
    span_id: str,
    source: str,
    policy: NeedlePolicy,
    hygiene: ActiveHygiene | None = None,
) -> list[Needle]:
    """Build Layer-1 + Layer-2 + include needles for one span (shared by apply/ingest)."""
    if not (text or "").strip() or not span_id:
        return []
    overrides = policy.overrides
    out: list[Needle] = []
    seen: set[str] = set()

    def add(needle: Needle) -> None:
        rid = needle.row_id()
        if rid in seen:
            return
        seen.add(rid)
        out.append(needle)

    def add_canonical(raw_key: str, raw: str, kind: str) -> None:
        canonical = _canonical_from_overrides(raw_key, overrides)
        if canonical is None:
            return
        add(
            Needle(
                key=canonical,
                raw=raw,
                kind=kind,
                span_id=span_id,
                source=source,
            )
        )

    for needle in extract_needles(
        text, span_id=span_id, source=source, hygiene=hygiene
    ):
        if needle.raw and _canonical_from_overrides(needle.raw, overrides) is None:
            continue
        add_canonical(needle.key, needle.raw, needle.kind)

    # Intersect Layer-2 extractors on this span with accepted keys (avoid full key scan).
    if policy.layer2:
        for raw, kind, key in _layer2_candidates(text, hygiene):
            accepted_kind = policy.layer2.get(key)
            if not accepted_kind:
                continue
            add_canonical(key, raw, accepted_kind or kind)

    for key, item in policy.include_keys.items():
        raw = str(item.get("raw") or key)
        kind = str(item.get("kind") or "custom")
        surfaces = [raw, key, *(item.get("aliases") or [])]
        for surface in surfaces:
            if surface and phrase_in_text(str(surface), text):
                canonical = _canonical_include_surface(str(surface), key, overrides)
                if canonical is None:
                    continue
                add(
                    Needle(
                        key=canonical,
                        raw=raw,
                        kind=kind,
                        span_id=span_id,
                        source=source,
                    )
                )
    return out


def needles_for_chunk_dicts(
    chunks: Sequence[dict[str, Any]],
    policy: NeedlePolicy,
    hygiene: ActiveHygiene | None = None,
) -> list[Needle]:
    """Build needles for ingest chunk dicts using the shared policy."""
    out: list[Needle] = []
    for chunk in chunks:
        role = str(chunk.get("role") or "body")
        if role in _SKIP_ROLES:
            continue
        out.extend(
            needles_for_span(
                str(chunk.get("chunk") or ""),
                span_id=str(chunk.get("id") or ""),
                source=str(chunk.get("path") or ""),
                policy=policy,
                hygiene=hygiene,
            )
        )
    return out


def apply_needles(
    store: SpanStore,
    settings: Settings,
    *,
    overrides: NeedleOverrides | None = None,
    discovered: Sequence[DiscoveredCandidate] | None = None,
    on_status=None,
    on_progress=None,
    hygiene: ActiveHygiene | None = None,
) -> dict[str, int]:
    """Rebuild needles table from spans + Layer-2/overrides. No re-embed."""
    if hygiene is None:
        hygiene = hygiene_from_settings(settings)

    def collect(active_policy) -> tuple[list[Needle], int]:
        collected: list[Needle] = []
        span_count = 0
        total_spans = max(store.count(), 1)
        from mill.progress import notify

        for row in store.iter_spans():
            span_count += 1
            if span_count == 1 or span_count == total_spans or span_count % 50 == 0:
                notify(
                    on_status,
                    on_progress,
                    current=span_count,
                    total=total_spans,
                    message=f"Applying needles {span_count} of {total_spans}",
                    stage="Needles apply",
                )
            role = str(row.get("role") or "body")
            if role in _SKIP_ROLES:
                continue
            text = str(row.get("text") or "")
            if not text.strip():
                continue
            collected.extend(
                needles_for_span(
                    text,
                    span_id=str(row.get("id") or ""),
                    source=str(row.get("source") or ""),
                    policy=active_policy,
                    hygiene=hygiene,
                )
            )
        return collected, span_count

    hold = getattr(type(store), "hold_writer_lock", None)
    replace = getattr(type(store), "replace_needles", None)
    if callable(hold) and callable(replace):
        with store.hold_writer_lock():
            policy = load_needle_policy(
                settings, overrides=overrides, discovered=discovered
            )
            collected, span_count = collect(policy)
            written = int(
                store.replace_needles(
                    collected,
                    sorted(policy.phrase_keys),
                    overrides=overrides,
                )
                or 0
            )
    else:
        policy = load_needle_policy(
            settings, overrides=overrides, discovered=discovered
        )
        if overrides is not None:
            save_overrides_state(settings, overrides)
        collected, span_count = collect(policy)
        store.clear_needles()
        written = store.upsert_needles(collected) if collected else 0
        store.commit_needles()
        save_applied_phrases(settings, sorted(policy.phrase_keys))
    return {
        "spans": span_count,
        "needles_written": written,
        "layer2_keys": len(policy.layer2),
        "include_keys": len(policy.include_keys),
    }


def keys_from_query_with_overrides(
    query: str,
    *,
    phrases: Sequence[str] | None = None,
    overrides: NeedleOverrides | None = None,
    hygiene: ActiveHygiene | None = None,
) -> list[str]:
    """Layer-1 keys + phrase/alias hits from applied overrides."""
    from grain.needles.extract import keys_from_query

    overrides = overrides or NeedleOverrides()
    keys: list[str] = []
    seen: set[str] = set()

    def add(surface: str) -> None:
        key = _canonical_from_overrides(surface, overrides)
        if not key or key in seen:
            return
        seen.add(key)
        keys.append(key)

    for key in keys_from_query(query, hygiene=hygiene):
        add(key)

    for phrase in phrases or []:
        p = normalize_needle(phrase)
        if p and phrase_in_text(p, query):
            add(p)

    for alias, canonical in overrides.aliases.items():
        if alias and phrase_in_text(alias, query):
            add(alias)
        if canonical and phrase_in_text(canonical, query):
            add(canonical)

    for item in overrides.include:
        raw = normalize_needle(str(item.get("raw") or ""))
        key = normalize_needle(str(item.get("key") or raw))
        surfaces = [raw, key, *(item.get("aliases") or [])]
        for surface in surfaces:
            text = normalize_needle(str(surface))
            if not text or not phrase_in_text(text, query):
                continue
            canonical = _canonical_include_surface(text, key, overrides)
            if canonical and canonical not in seen:
                seen.add(canonical)
                keys.append(canonical)

    return keys
