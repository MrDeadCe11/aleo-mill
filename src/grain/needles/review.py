"""Needles HITL: Layer-2 discovery, overrides, policy, apply, query match.

Prefer imports from `grain.needles`. This module holds discover/apply/override
logic; Layer-1 extractors live in `grain.needles.extract`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from grain.needles.extract import extract_needles
from grain.needles.model import Needle, normalize_needle, phrase_in_text
from mill.config import ROOT, Settings

if TYPE_CHECKING:
    from grain.store import SpanStore

# Script-agnostic mixed alnum tokens; language proper-phrases live in packs.
_ODD_TOKEN = re.compile(r"\b(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9][A-Za-z0-9._/-]{2,24}\b")

_SKIP_ROLES = frozenset({"toc", "index", "cover", "boilerplate"})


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


def discovered_path(settings: Settings) -> Path:
    return settings.store_dir / "needles.discovered.yaml"


def overrides_path(settings: Settings | None = None) -> Path:
    """Active overrides file. Prefer `<raw_docs_dir>/../needles.yaml` when present."""
    if settings is not None:
        corpus_local = settings.raw_docs_dir.resolve().parent / "needles.yaml"
        if corpus_local.is_file():
            return corpus_local
    return ROOT / "config" / "needles.yaml"


def phrases_path(settings: Settings) -> Path:
    """Applied Layer-2 / include phrases used at query time."""
    return settings.store_dir / "needles.phrases.yaml"


def load_overrides(path: Path | None = None) -> NeedleOverrides:
    target = path or overrides_path()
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


def load_applied_phrases(settings: Settings) -> list[str]:
    path = phrases_path(settings)
    if not path.is_file():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    phrases = data.get("phrases") or []
    return [str(p) for p in phrases if str(p).strip()]


def save_applied_phrases(settings: Settings, phrases: Sequence[str]) -> Path:
    path = phrases_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "phrases": sorted({normalize_needle(p) for p in phrases if normalize_needle(p)})
    }
    path.write_text(
        yaml.safe_dump(payload, sort_keys=True, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _layer2_candidates(text: str) -> list[tuple[str, str, str]]:
    """Layer-2 shapes: active language packs + structural odd tokens."""
    from grain.packs import active as active_language

    found: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    def add(raw: str, kind: str) -> None:
        key = normalize_needle(raw)
        if not key or key in seen:
            return
        seen.add(key)
        found.append((raw.strip(), kind, key))

    for raw, kind, key in active_language().layer2_candidates(text or ""):
        if key in seen:
            continue
        seen.add(key)
        found.append((raw, kind, key))

    for match in _ODD_TOKEN.finditer(text or ""):
        raw = match.group(0)
        if extract_needles(raw):
            continue
        add(raw, "custom")
    return found


def discover_needles(
    store: SpanStore,
    *,
    min_df: int = 2,
    max_df_fraction: float = 0.2,
    on_status=None,
    on_progress=None,
) -> list[DiscoveredCandidate]:
    """Scan spans; return Layer-1 corpus stats + Layer-2 candidates in the df band."""
    spans = list(store.iter_spans())
    sources = {str(row.get("source") or "") for row in spans if row.get("source")}
    n_docs = max(1, len(sources))
    max_df = max(min_df, int(n_docs * max_df_fraction))

    # key -> stats
    stats: dict[tuple[str, str, int], dict[str, Any]] = {}

    def bump(key: str, kind: str, layer: int, raw: str, source: str) -> None:
        slot = stats.setdefault(
            (key, kind, layer),
            {"sources": set(), "count": 0, "samples": []},
        )
        slot["count"] += 1
        if source:
            slot["sources"].add(source)
        samples: list[str] = slot["samples"]
        if raw and raw not in samples and len(samples) < 5:
            samples.append(raw)

    total_spans = max(len(spans), 1)
    from mill.progress import notify

    for index, row in enumerate(spans, 1):
        if index == 1 or index == total_spans or index % 50 == 0:
            notify(
                on_status,
                on_progress,
                current=index,
                total=total_spans,
                message=f"Scanning spans {index} of {len(spans)}",
                stage="Needles discover",
            )
        role = str(row.get("role") or "body")
        if role in _SKIP_ROLES:
            continue
        text = str(row.get("text") or "")
        source = str(row.get("source") or "")
        if not text.strip():
            continue
        for needle in extract_needles(text):
            bump(needle.key, needle.kind, 1, needle.raw, source)
        for raw, kind, key in _layer2_candidates(text):
            bump(key, kind, 2, raw, source)

    out: list[DiscoveredCandidate] = []
    for (key, kind, layer), slot in stats.items():
        df = len(slot["sources"])
        if layer == 2 and (df < min_df or df > max_df):
            continue
        out.append(
            DiscoveredCandidate(
                key=key,
                kind=kind,
                df=df,
                count=int(slot["count"]),
                samples=tuple(slot["samples"]),
                layer=layer,
            )
        )
    out.sort(key=lambda c: (-c.layer, -c.df, -c.count, c.key))
    return out


def write_discovered(
    settings: Settings,
    candidates: Sequence[DiscoveredCandidate],
) -> Path:
    path = discovered_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "candidates": [
            {
                "key": c.key,
                "kind": c.kind,
                "layer": c.layer,
                "df": c.df,
                "count": c.count,
                "samples": list(c.samples),
            }
            for c in candidates
        ]
    }
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def load_discovered(settings: Settings) -> list[DiscoveredCandidate]:
    path = discovered_path(settings)
    if not path.is_file():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: list[DiscoveredCandidate] = []
    for item in data.get("candidates") or []:
        if not isinstance(item, dict):
            continue
        key = normalize_needle(str(item.get("key") or ""))
        if not key:
            continue
        samples = item.get("samples") or []
        out.append(
            DiscoveredCandidate(
                key=key,
                kind=str(item.get("kind") or "custom"),
                df=int(item.get("df") or 0),
                count=int(item.get("count") or 0),
                samples=tuple(str(s) for s in samples),
                layer=int(item.get("layer") or 2),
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
        if overrides.is_excluded(cand.key):
            continue
        if any(overrides.is_excluded(s) for s in cand.samples):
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
        keys: set[str] = set(self.layer2)
        keys.update(self.include_keys)
        keys.update(self.overrides.aliases.keys())
        keys.update(self.overrides.aliases.values())
        return keys


def load_needle_policy(
    settings: Settings,
    *,
    overrides: NeedleOverrides | None = None,
    discovered: Sequence[DiscoveredCandidate] | None = None,
) -> NeedlePolicy:
    """Resolve overrides + accepted Layer-2 keys (same rules for apply and ingest)."""
    ov = overrides if overrides is not None else load_overrides(overrides_path(settings))
    found = list(discovered) if discovered is not None else load_discovered(settings)
    layer2 = _accepted_layer2_keys(found, ov)
    include_keys: dict[str, dict[str, Any]] = {}
    for item in ov.include:
        key = normalize_needle(str(item.get("key") or ""))
        if not key or ov.is_excluded(key):
            continue
        include_keys[key] = item
    return NeedlePolicy(overrides=ov, layer2=layer2, include_keys=include_keys)


def needles_for_span(
    text: str,
    *,
    span_id: str,
    source: str,
    policy: NeedlePolicy,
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

    for needle in extract_needles(text, span_id=span_id, source=source):
        if overrides.is_excluded(needle.key) or overrides.is_excluded(needle.raw):
            continue
        canonical = overrides.aliases.get(needle.key, needle.key)
        if canonical != needle.key:
            add(
                Needle(
                    key=canonical,
                    raw=needle.raw,
                    kind=needle.kind,
                    span_id=span_id,
                    source=source,
                )
            )
        else:
            add(needle)

    # Intersect Layer-2 extractors on this span with accepted keys (avoid full key scan).
    if policy.layer2:
        for raw, kind, key in _layer2_candidates(text):
            accepted_kind = policy.layer2.get(key)
            if not accepted_kind:
                continue
            add(
                Needle(
                    key=key,
                    raw=raw,
                    kind=accepted_kind or kind,
                    span_id=span_id,
                    source=source,
                )
            )

    for key, item in policy.include_keys.items():
        surfaces = [str(item.get("raw") or key), key, *(item.get("aliases") or [])]
        if any(phrase_in_text(s, text) for s in surfaces if s):
            add(
                Needle(
                    key=key,
                    raw=str(item.get("raw") or key),
                    kind=str(item.get("kind") or "custom"),
                    span_id=span_id,
                    source=source,
                )
            )
    return out


def needles_for_chunk_dicts(
    chunks: Sequence[dict[str, Any]],
    policy: NeedlePolicy,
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
) -> dict[str, int]:
    """Rebuild needles table from spans + Layer-2/overrides. No re-embed."""
    from grain.packs import activate

    activate(
        getattr(settings, "language_packs", ("en",)),
        getattr(settings, "context_packs", ("base",)),
    )
    policy = load_needle_policy(
        settings, overrides=overrides, discovered=discovered
    )

    store.clear_needles()

    batch: list[Needle] = []
    written = 0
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
        batch.extend(
            needles_for_span(
                text,
                span_id=str(row.get("id") or ""),
                source=str(row.get("source") or ""),
                policy=policy,
            )
        )
        if len(batch) >= 500:
            written += store.upsert_needles(batch)
            batch = []

    if batch:
        written += store.upsert_needles(batch)

    indexer = getattr(store, "index_needles_key", None)
    if callable(indexer):
        indexer()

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
) -> list[str]:
    """Layer-1 keys + phrase/alias hits from applied overrides."""
    from grain.needles.extract import keys_from_query

    keys = keys_from_query(query)
    seen = set(keys)
    overrides = overrides or NeedleOverrides()

    def add(key: str) -> None:
        key = normalize_needle(key)
        if not key or key in seen or overrides.is_excluded(key):
            return
        # Fold aliases to canonical
        key = overrides.aliases.get(key, key)
        if key in seen:
            return
        seen.add(key)
        keys.append(key)

    for phrase in phrases or []:
        p = normalize_needle(phrase)
        if p and phrase_in_text(p, query):
            add(overrides.aliases.get(p, p))

    for alias, canonical in overrides.aliases.items():
        if alias and phrase_in_text(alias, query):
            add(canonical)

    for item in overrides.include:
        raw = normalize_needle(str(item.get("raw") or ""))
        key = normalize_needle(str(item.get("key") or raw))
        if raw and phrase_in_text(raw, query):
            add(key)
        for alias in item.get("aliases") or []:
            a = normalize_needle(str(alias))
            if a and phrase_in_text(a, query):
                add(key)

    return keys
