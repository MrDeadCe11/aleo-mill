"""Text hygiene: normalize, tokenize, role tags, header/footer strip, diversity.

Language-specific script normalizers (e.g. polytonic Greek) plug in later;
this module stays script-agnostic Unicode.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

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

_STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "by",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "what",
        "which",
        "who",
        "when",
        "where",
        "why",
        "how",
        "can",
        "could",
        "should",
        "would",
        "will",
        "may",
        "might",
        "must",
        "this",
        "that",
        "these",
        "those",
        "my",
        "our",
        "your",
        "we",
        "you",
        "they",
        "it",
        "its",
        "about",
        "into",
        "not",
        "no",
    }
)

CHUNK_ROLES = frozenset(
    {"body", "toc", "cover", "index", "table", "footnote", "boilerplate"}
)

_TOC_HINT = re.compile(
    r"\b(table of contents|contents|list of (figures|tables))\b",
    re.IGNORECASE,
)
_INDEX_HINT = re.compile(
    r"(?im)(?:^|\n)\s*(?:subject |author )?index\s*$"
)
_COVER_HINT = re.compile(
    r"\b(confidential|proprietary|all rights reserved|copyright\s+©|\u00a9)\b",
    re.IGNORECASE,
)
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


def tokenize(text: str) -> list[str]:
    """Unicode word tokens (letters/digits), casefolded, stopwords dropped."""
    return [
        tok
        for tok in _TOKEN.findall(text.casefold())
        if len(tok) >= 2 and tok not in _STOP
    ]


def infer_role(text: str) -> str:
    """Cheap heuristic role for a chunk. Defaults to body."""
    sample = (text or "").strip()
    if not sample:
        return "body"
    low = sample.casefold()
    lines = [ln.strip() for ln in sample.splitlines() if ln.strip()]
    if _TOC_HINT.search(sample) and len(lines) <= 80:
        dotted = sum(1 for ln in lines if re.search(r"\.{3,}\s*\d+\s*$", ln))
        if dotted >= max(3, len(lines) // 4) or len(lines) < 12:
            return "toc"
    if _INDEX_HINT.search(sample[:200]) and len(lines) > 8:
        # Require index-like layout (page refs / short lines), not "index finger".
        page_refs = sum(1 for ln in lines if re.search(r"\d+\s*$", ln) and len(ln) < 80)
        short = sum(1 for ln in lines if len(ln) < 60)
        if page_refs >= max(4, len(lines) // 3) or short >= max(6, (len(lines) * 2) // 3):
            return "index"
    if (
        len(sample) < 400
        and len(lines) <= 8
        and _COVER_HINT.search(sample)
        and not any(c.isdigit() for c in sample[:80])
    ):
        return "cover"
    if _TABLE_HINT.search(sample) and sample.count("|") >= 4:
        return "table"
    if len(sample) < 600 and len(_FOOTNOTE_HINT.findall(sample)) >= 2:
        return "footnote"
    # Repeated short lines / form-feed noise (need several lines, low unique ratio).
    if (
        len(lines) >= 4
        and len(set(lines)) <= max(2, len(lines) // 5)
        and len(sample) < 800
    ):
        return "boilerplate"
    # Very short cover-like title pages.
    if len(lines) <= 6 and len(sample) < 240 and not any(c.isdigit() for c in sample[:40]):
        if any(w in low for w in ("manual", "handbook", "procedure", "guide", "policy")):
            return "cover"
    return "body"


def role_penalty(role: str) -> float:
    """Multiplier applied to filter scores for non-body roles."""
    if role == "body" or role not in CHUNK_ROLES:
        return 1.0
    if role in {"table", "footnote"}:
        return 0.55
    if role in {"toc", "index", "cover", "boilerplate"}:
        return 0.25
    return 0.5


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
