"""Text hygiene: normalize, tokenize, role tags, header/footer strip, diversity.

Core stays script-agnostic Unicode. Stopwords and language role cues come from
active `grain.packs` (default `en`; multiple packs merge).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from grain.packs import ActiveHygiene, resolve_hygiene

# Soft hyphen + common Latin ligatures → expanded forms.
_LIGATURES = str.maketrans(
    {
        "\xad": "",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬀ": "ff",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ﬅ": "ft",
        "ﬆ": "st",
    }
)

# Soft wrap: letter–letter drops the hyphen; other \w-\n\w keeps it (SOP-\n412).
_DEHYPHEN_DROP = re.compile(r"([^\W\d_])-\n([^\W\d_])", re.UNICODE)
_DEHYPHEN_KEEP = re.compile(r"(\w)-\n(\w)", re.UNICODE)

# Unicode letters/numbers; keeps digits in codes like 1910.147 when split on punctuation.
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)

CHUNK_ROLES = frozenset(
    {"body", "toc", "cover", "index", "table", "footnote", "boilerplate"}
)

# Filter-score multipliers. Query-time knobs; mill.config Settings defaults match these.
DEFAULT_ROLE_PENALTY_TABLE = 0.55
DEFAULT_ROLE_PENALTY_NOISE = 0.25
DEFAULT_ROLE_PENALTY_OTHER = 0.5

# Layout-ish cues (not English word lists) — safe in core.
_FOOTNOTE_HINT = re.compile(r"^\s*(\[\d+\]|\d+\.|†|‡|\*)\s+\S+", re.MULTILINE)
_TABLE_HINT = re.compile(r"(\s\|\s.+\s\|\s)|(\t.+\t)")


def normalize_text(text: str) -> str:
    """NFKC, ligature expand, strip soft hyphens, join wrap hyphens."""
    if not text:
        return ""
    out = unicodedata.normalize("NFKC", text)
    out = out.translate(_LIGATURES)
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    out = _DEHYPHEN_DROP.sub(r"\1\2", out)
    out = _DEHYPHEN_KEEP.sub(r"\1-\2", out)
    return out


def tokenize(text: str, hygiene: ActiveHygiene | None = None) -> list[str]:
    """Unicode word tokens (letters/digits), casefolded; stopwords from packs."""
    stops = resolve_hygiene(hygiene).stopwords
    return [
        tok
        for tok in _TOKEN.findall(text.casefold())
        if len(tok) >= 2 and tok not in stops
    ]


def infer_role(text: str, hygiene: ActiveHygiene | None = None) -> str:
    """Chunk role: layout cues in core, language cues from packs."""
    sample = (text or "").strip()
    if not sample:
        return "body"
    lines = [ln.strip() for ln in sample.splitlines() if ln.strip()]
    if _TABLE_HINT.search(sample) and sample.count("|") >= 4:
        return "table"
    if len(sample) < 600 and len(_FOOTNOTE_HINT.findall(sample)) >= 2:
        return "footnote"
    if (
        len(lines) >= 4
        and len(set(lines)) <= max(2, len(lines) // 5)
        and len(sample) < 800
    ):
        return "boilerplate"
    pack_role = resolve_hygiene(hygiene).infer_role(sample)
    if pack_role:
        return pack_role
    return "body"


def role_penalty(
    role: str,
    *,
    table_penalty: float = DEFAULT_ROLE_PENALTY_TABLE,
    noise_penalty: float = DEFAULT_ROLE_PENALTY_NOISE,
) -> float:
    """Multiplier applied to filter scores for non-body roles."""
    if role == "body" or role not in CHUNK_ROLES:
        return 1.0
    if role in {"table", "footnote"}:
        return float(table_penalty)
    if role in {"toc", "index", "cover", "boilerplate"}:
        return float(noise_penalty)
    return DEFAULT_ROLE_PENALTY_OTHER


def _margin_line_indices(raw_lines: Sequence[str], *, margin: int) -> set[int]:
    """Indices of the first/last `margin` nonempty lines (running header/footer band).

    When the page is too short for a distinct body band, only the extreme first
    and last nonempty lines count as margins so mid-page warnings are kept.
    """
    nonempty = [i for i, ln in enumerate(raw_lines) if ln.strip()]
    if not nonempty or margin <= 0:
        return set()
    if len(nonempty) <= 2 or margin * 2 >= len(nonempty):
        return {nonempty[0], nonempty[-1]}
    return set(nonempty[:margin]) | set(nonempty[-margin:])


def _margin_candidates(content: str, *, margin: int) -> set[str]:
    """Short nonempty lines that sit in the page margin band."""
    raw_lines = str(content or "").splitlines()
    margin_idx = _margin_line_indices(raw_lines, margin=margin)
    out: set[str] = set()
    for i in margin_idx:
        text = raw_lines[i].strip()
        if text and len(text) <= 120:
            out.add(text)
    return out


def strip_running_headers_footers(
    pages: Sequence[dict[str, Any]],
    *,
    min_pages: int = 3,
    min_fraction: float = 0.5,
    margin_lines: int = 2,
) -> list[dict[str, Any]]:
    """Drop short lines that repeat in page margins (first/last lines) on most pages.

    Body lines are left alone even when the same text appears mid-page. Removed
    margin lines are recorded on each page as `stripped_running`.
    """
    if len(pages) < min_pages:
        return [dict(page) for page in pages]

    line_pages: Counter[str] = Counter()
    for page in pages:
        line_pages.update(
            _margin_candidates(str(page.get("content") or ""), margin=margin_lines)
        )

    threshold = max(2, int(len(pages) * min_fraction + 0.999))
    noise = {line for line, count in line_pages.items() if count >= threshold}
    if not noise:
        return [dict(page) for page in pages]

    cleaned: list[dict[str, Any]] = []
    for page in pages:
        raw_lines = str(page.get("content") or "").splitlines()
        margin_idx = _margin_line_indices(raw_lines, margin=margin_lines)
        kept: list[str] = []
        stripped: list[str] = []
        for i, ln in enumerate(raw_lines):
            text = ln.strip()
            if i in margin_idx and text in noise:
                stripped.append(text)
                continue
            kept.append(ln)
        new_page = dict(page)
        new_page["content"] = "\n".join(kept).strip()
        if stripped:
            # De-dupe while preserving order for status/debug.
            seen: set[str] = set()
            ordered: list[str] = []
            for item in stripped:
                if item not in seen:
                    seen.add(item)
                    ordered.append(item)
            new_page["stripped_running"] = ordered
        cleaned.append(new_page)
    return cleaned


def diversify_by_source(
    hits: Sequence[dict[str, Any]],
    *,
    max_per_source: int,
) -> list[dict[str, Any]]:
    """Keep order but cap how many items share one source path.

    Used after filter (not raw retrieve) so exact needle hits are scored first.
    """
    if max_per_source <= 0:
        return list(hits)
    counts: dict[str, int] = {}
    out: list[dict[str, Any]] = []
    for hit in hits:
        meta = hit.get("metadata") or {}
        source = str(meta.get("source") or hit.get("source") or "")
        key = source or str(hit.get("id") or id(hit))
        used = counts.get(key, 0)
        if used >= max_per_source:
            continue
        counts[key] = used + 1
        out.append(hit)
    return out


def diversify_ids_by_source(
    ids: Sequence[str],
    source_for_id: Callable[[str], str],
    *,
    max_per_source: int,
) -> list[str]:
    """Cap ordered ids by source path (same policy as `diversify_by_source`)."""
    if max_per_source <= 0:
        return list(ids)
    counts: dict[str, int] = {}
    out: list[str] = []
    for sid in ids:
        source = str(source_for_id(sid) or "")
        key = source or sid
        used = counts.get(key, 0)
        if used >= max_per_source:
            continue
        counts[key] = used + 1
        out.append(sid)
    return out


def is_hidden_or_lockfile(path: Path, *, root: Path | None = None) -> bool:
    """True for dotfiles/dirs under the corpus, macOS junk, or Office lockfiles (~$*).

    When `root` is set, only path parts *beneath* that root are checked, so a
    corpus living under `.worktrees/...` is not treated as entirely hidden.
    """
    name = path.name
    if name.startswith("~$"):
        return True
    if name in {".DS_Store", "Thumbs.db", "desktop.ini"}:
        return True
    try:
        parts = path.resolve().parts
        if root is not None:
            root_parts = root.resolve().parts
            if parts[: len(root_parts)] == root_parts:
                parts = parts[len(root_parts) :]
            else:
                # Not under root — check the unresolved relative name only.
                parts = path.parts
    except OSError:
        parts = path.parts
    return any(part.startswith(".") for part in parts)


def resolve_under_root(path: Path, root: Path) -> Path | None:
    """Resolve path; return None if it escapes `root` (symlink / .. tricks)."""
    try:
        resolved = path.resolve()
        root_resolved = root.resolve()
        resolved.relative_to(root_resolved)
        return resolved
    except (OSError, ValueError):
        return None
