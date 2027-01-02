"""Human verification + tagging for PDF reader bakeoff (Step 4, Phase 4).

Curated overrides live in corpus `state.db`. Explicit CLI YAML import/export
is the only file interchange. Re-running `compare-readers` never overwrites
human review. Phase 3 LLM suggestions also live in `state.db`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from grain.compare import sidecar_path
from grain.readers.base import MillDocument, MillItem
from grain.readers.codec import document_from_dict
from grain.spans import normalize_source
from grain.store.corpus import (
    CorpusError,
    CorpusNotInitialized,
    bound_corpus_id,
    open_corpus_state,
    review_source_key,
    source_key_review_label,
    state_db_path,
)
from grain.structure import atomic_write_text, drop_stale_write_temps
from mill.config import Settings

KNOWN_REVIEW_TAGS: tuple[str, ...] = (
    "ok",
    "bad_ocr",
    "needs_rescan",
    "layout_fail",
    "skip_index",
    "needs_review",
)
PENDING_REVIEW_TAG = "needs_review"

_HEADER_COMMENT = (
    "# Human-curated reader review overrides (never overwritten by compare-readers).\n"
    "# Edit via `aleo-mill gui` (Compare tab), `aleo-mill review set`, or by hand.\n"
)


def normalize_tags(tags: Iterable[str] | None) -> tuple[str, ...]:
    seen: list[str] = []
    for raw in tags or ():
        tag = str(raw or "").strip().lower().replace(" ", "_")
        if tag and tag not in seen:
            seen.append(tag)
    return tuple(seen)


@dataclass(frozen=True)
class ReviewDecision:
    """Human decision for one file or one page."""

    prefer: str = ""
    tags: tuple[str, ...] = ()
    notes: str = ""

    @property
    def is_set(self) -> bool:
        decided = tuple(tag for tag in self.tags if tag != PENDING_REVIEW_TAG)
        return bool(self.prefer or decided or self.notes.strip())

    @property
    def is_recorded(self) -> bool:
        return self.is_set or PENDING_REVIEW_TAG in self.tags

    @property
    def skip_index(self) -> bool:
        return "skip_index" in self.tags

    def summary(self) -> str:
        parts: list[str] = []
        if self.prefer:
            parts.append(f"prefer:{self.prefer}")
        parts.extend(self.tags)
        if not parts and self.notes.strip():
            parts.append("noted")
        return ", ".join(parts) if parts else "pending"


@dataclass
class FileReview:
    """File-level override plus optional per-page overrides."""

    prefer: str = ""
    tags: tuple[str, ...] = ()
    notes: str = ""
    pages: dict[int, ReviewDecision] = field(default_factory=dict)

    @property
    def file_decision(self) -> ReviewDecision:
        return ReviewDecision(prefer=self.prefer, tags=self.tags, notes=self.notes)

    @property
    def skip_index(self) -> bool:
        return "skip_index" in self.tags

    @property
    def is_empty(self) -> bool:
        return not self.file_decision.is_recorded and not any(
            d.is_recorded for d in self.pages.values()
        )


def merge_renamed_review(moved: FileReview, current: FileReview | None) -> FileReview:
    """Combine a renamed file's review with one already at its new path.

    Each decision already at the new path wins, except that a moved
    `skip_index` is never dropped, so a conflict cannot expose a hidden file.
    """
    if current is None:
        return moved
    keep_current = current.file_decision.is_set and (
        current.skip_index or not moved.skip_index
    )
    base = current if keep_current else moved
    return FileReview(
        prefer=base.prefer,
        tags=base.tags,
        notes=base.notes,
        pages={**moved.pages, **current.pages},
    )


def with_skip_index(entry: FileReview | None) -> FileReview:
    """Return `entry` with `skip_index` added and every other field kept."""
    entry = entry or FileReview()
    tags = entry.tags if entry.skip_index else tuple(sorted((*entry.tags, "skip_index")))
    return FileReview(
        prefer=entry.prefer, tags=tags, notes=entry.notes, pages=dict(entry.pages)
    )


@dataclass
class ReaderReview:
    """All curated human reader overrides keyed by portable source key."""

    files: dict[str, FileReview] = field(default_factory=dict)


@dataclass(frozen=True)
class ReaderSuggestion:
    """Phase 3 LLM shortlist suggestion (advisory only; never mutates live index)."""

    reader_id: str = ""
    confidence: float | None = None
    reason_codes: tuple[str, ...] = ()
    notes: str = ""
    state: str = "pending_llm"

    def label(self) -> str:
        if self.reader_id:
            if self.confidence is not None:
                return f"{self.reader_id} ({self.confidence:.2f})"
            return self.reader_id
        return self.state or "—"


@dataclass(frozen=True)
class ReviewQueueStats:
    total_flagged: int
    reviewed: int
    pending: int
    pending_files: int
    pending_pages: int
    preferred_files: int
    skipped_files: int


@dataclass(frozen=True)
class SidecarView:
    """Full Mill sidecar view for one reader on a document/page."""

    reader_id: str
    exists: bool
    page: int | None
    text: str
    item_count: int
    chars: int
    headings: int
    tables: int
    figures: int
    page_count: int
    error: str = ""


def review_path(settings: Settings | None = None) -> Path:
    """Corpus `state.db` that holds human review. Sibling-root YAML is not used."""
    if settings is None:
        raise CorpusError("review state requires settings")
    corpus_id = bound_corpus_id(settings)
    if corpus_id is None:
        raise CorpusNotInitialized("corpus is not initialized")
    return state_db_path(Path(settings.lance_dir), corpus_id)


def suggested_path(settings: Settings) -> Path:
    """Corpus `state.db` that holds generated Phase 3 suggestions."""
    return review_path(settings)


def review_key(
    source: str | Path,
    raw_docs_dir: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> str:
    """Stable portable key for a source file (relative posix under `raw_docs_dir` when possible)."""
    text = str(source)
    if ":" in text and not Path(text).is_absolute():
        try:
            from grain.store.corpus import parse_source_key, source_key_review_label

            parse_source_key(text)
            return source_key_review_label(text)
        except Exception:
            pass
    if roots:
        try:
            from grain.store.corpus import path_to_source_key, source_key_review_label

            candidate = Path(source)
            if not candidate.is_absolute() and raw_docs_dir is not None:
                candidate = Path(raw_docs_dir) / candidate
            return source_key_review_label(path_to_source_key(candidate, roots))
        except Exception:
            pass
    if raw_docs_dir is not None:
        root = Path(raw_docs_dir)
        candidate = Path(source)
        if not candidate.is_absolute():
            candidate = root / candidate
        try:
            rel = candidate.resolve().relative_to(root.resolve())
            return rel.as_posix()
        except (OSError, ValueError):
            pass
    return normalize_source(source)


def _relative_review_key(source: str | Path) -> str:
    """Return a stored portable key when `source` is already a relative posix label."""
    text = str(source).replace("\\", "/").strip()
    if not text:
        return ""
    path = Path(text)
    if path.is_absolute() or ".." in path.parts:
        return ""
    return path.as_posix()


def _candidate_keys(
    source: str | Path,
    raw_docs_dir: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> list[str]:
    raw = str(source)
    norm = normalize_source(source)
    candidates: list[str] = []
    portable = review_key(source, raw_docs_dir=raw_docs_dir, roots=roots)
    for item in (portable, _relative_review_key(raw), raw, norm):
        if item and item not in candidates:
            candidates.append(item)
    return candidates


def resolve_review_key(
    review: ReaderReview,
    source: str | Path,
    *,
    raw_docs_dir: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> str | None:
    """Find the existing key in `review.files` matching `source`, if any."""
    for key in _candidate_keys(source, raw_docs_dir=raw_docs_dir, roots=roots):
        if key in review.files:
            return key
    return None


def file_review_for(
    review: ReaderReview,
    source: str | Path,
    *,
    raw_docs_dir: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> FileReview | None:
    key = resolve_review_key(
        review, source, raw_docs_dir=raw_docs_dir, roots=roots
    )
    return review.files.get(key) if key is not None else None


def decision_for_row(
    review: ReaderReview,
    row: dict[str, Any],
    *,
    raw_docs_dir: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> ReviewDecision:
    """Direct decision recorded for a `file_flag` or `page_flag` row."""
    source = str(row.get("source") or "")
    entry = file_review_for(
        review, source, raw_docs_dir=raw_docs_dir, roots=roots
    )
    if entry is None:
        return ReviewDecision()
    if row.get("kind") == "page_flag" and row.get("page") is not None:
        return entry.pages.get(int(row["page"]), ReviewDecision())
    return entry.file_decision


def effective_status_for_row(
    review: ReaderReview,
    row: dict[str, Any],
    *,
    raw_docs_dir: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> tuple[bool, str]:
    """Return `(is_reviewed, display_label)` for queue rendering.

    A `page_flag` counts as reviewed if it has its own page decision OR its parent
    file already has a file-level decision (`skip_index`, `prefer:...`, or tag).
    """
    direct = decision_for_row(
        review, row, raw_docs_dir=raw_docs_dir, roots=roots
    )
    if direct.is_set:
        return True, direct.summary()
    if row.get("kind") == "page_flag":
        entry = file_review_for(
            review,
            str(row.get("source") or ""),
            raw_docs_dir=raw_docs_dir,
            roots=roots,
        )
        if entry is not None and entry.file_decision.is_set:
            return True, f"file:{entry.file_decision.summary()}"
    return False, "pending"


def _parse_decision(raw: Any) -> ReviewDecision:
    if not isinstance(raw, dict):
        return ReviewDecision()
    prefer = str(raw.get("prefer") or "").strip().lower()
    raw_tags = raw.get("tags")
    if isinstance(raw_tags, str):
        tags = normalize_tags(raw_tags.split(","))
    elif isinstance(raw_tags, list):
        tags = normalize_tags(str(t) for t in raw_tags)
    else:
        tags = ()
    notes = str(raw.get("notes") or "").strip()
    return ReviewDecision(prefer=prefer, tags=tags, notes=notes)


def _review_from_yaml(target: Path) -> ReaderReview:
    if not target.is_file():
        return ReaderReview()
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        return ReaderReview()
    raw_files = data.get("files") if isinstance(data.get("files"), dict) else {}
    files: dict[str, FileReview] = {}
    for key, raw_entry in raw_files.items():
        if not isinstance(raw_entry, dict):
            continue
        base = _parse_decision(raw_entry)
        pages: dict[int, ReviewDecision] = {}
        raw_pages = raw_entry.get("pages")
        if isinstance(raw_pages, dict):
            for p_key, p_val in raw_pages.items():
                try:
                    page_num = int(p_key)
                except (TypeError, ValueError):
                    continue
                dec = _parse_decision(p_val)
                if dec.is_recorded:
                    pages[page_num] = dec
        entry = FileReview(
            prefer=base.prefer,
            tags=base.tags,
            notes=base.notes,
            pages=pages,
        )
        if not entry.is_empty:
            files[str(key)] = entry
    return ReaderReview(files=files)


def _tags_for(con, source_key: str, page: int) -> tuple[str, ...]:
    rows = con.execute(
        "SELECT tag FROM reader_review_tags WHERE source_key = ? AND page = ? ORDER BY tag",
        (source_key, page),
    ).fetchall()
    return tuple(str(row[0]) for row in rows)


def _group_review_rows(con, rows) -> dict[str, FileReview]:
    grouped: dict[str, FileReview] = {}
    for source_key, page, prefer, notes in rows:
        label = source_key_review_label(str(source_key))
        entry = grouped.setdefault(label, FileReview())
        tags = _tags_for(con, str(source_key), int(page))
        decision = ReviewDecision(
            prefer=str(prefer or "").strip().lower(),
            tags=tags,
            notes=str(notes or "").strip(),
        )
        if int(page) == 0:
            grouped[label] = FileReview(
                prefer=decision.prefer,
                tags=decision.tags,
                notes=decision.notes,
                pages=dict(entry.pages),
            )
        elif decision.is_recorded:
            pages = dict(entry.pages)
            pages[int(page)] = decision
            grouped[label] = FileReview(
                prefer=entry.prefer,
                tags=entry.tags,
                notes=entry.notes,
                pages=pages,
            )
    return {key: entry for key, entry in grouped.items() if not entry.is_empty}


def load_file_review_rows(con, source_key: str) -> FileReview | None:
    """Read one source's review on a caller-owned connection."""
    rows = con.execute(
        "SELECT source_key, page, prefer, notes FROM reader_reviews "
        "WHERE source_key = ? ORDER BY page",
        (source_key,),
    ).fetchall()
    return next(iter(_group_review_rows(con, rows).values()), None)


def load_review_state(settings: Settings) -> ReaderReview:
    if bound_corpus_id(settings) is None:
        return ReaderReview()
    with open_corpus_state(settings) as con:
        rows = con.execute(
            "SELECT source_key, page, prefer, notes FROM reader_reviews ORDER BY source_key, page"
        ).fetchall()
        files = _group_review_rows(con, rows)
    return ReaderReview(files=files)


def load_review(path: Path | Settings | None = None) -> ReaderReview:
    """Load review from `state.db` (Settings) or an explicit YAML export (Path)."""
    if isinstance(path, Settings):
        return load_review_state(path)
    if path is None:
        return ReaderReview()
    return _review_from_yaml(Path(path))


def _decision_to_dict(dec: ReviewDecision) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if dec.prefer:
        out["prefer"] = dec.prefer
    if dec.tags:
        out["tags"] = list(dec.tags)
    if dec.notes.strip():
        out["notes"] = dec.notes.strip()
    return out


def _write_review_row(con, source_key: str, page: int, decision: ReviewDecision) -> None:
    con.execute(
        "INSERT INTO reader_reviews (source_key, page, prefer, notes) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(source_key, page) DO UPDATE SET prefer=excluded.prefer, notes=excluded.notes",
        (source_key, int(page), decision.prefer, decision.notes.strip()),
    )
    con.execute(
        "DELETE FROM reader_review_tags WHERE source_key = ? AND page = ?",
        (source_key, int(page)),
    )
    for tag in decision.tags:
        con.execute(
            "INSERT INTO reader_review_tags (source_key, page, tag) VALUES (?, ?, ?)",
            (source_key, int(page), tag),
        )


def write_file_review_rows(con, source_key: str, entry: FileReview) -> None:
    """Write one source's review on a caller-owned connection."""
    if entry.file_decision.is_recorded:
        _write_review_row(con, source_key, 0, entry.file_decision)
    elif entry.pages:
        _write_review_row(con, source_key, 0, ReviewDecision())
    for page, decision in entry.pages.items():
        if decision.is_recorded:
            if not entry.file_decision.is_recorded:
                _write_review_row(con, source_key, 0, ReviewDecision())
            _write_review_row(con, source_key, int(page), decision)


def save_review_state(settings: Settings, review: ReaderReview) -> Path:
    """Replace corpus review rows from `ReaderReview`."""
    with open_corpus_state(settings, write=True) as con:
        con.execute("BEGIN IMMEDIATE")
        try:
            con.execute("DELETE FROM reader_review_tags")
            con.execute("DELETE FROM reader_reviews")
            from grain.store.corpus import configured_roots, parse_source_key

            roots = configured_roots(settings)
            for key, entry in review.files.items():
                source_key = review_source_key(key, settings)
                root_id, _rel = parse_source_key(source_key)
                if root_id not in roots:
                    raise CorpusError("corpus root is not bound")
                write_file_review_rows(con, source_key, entry)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
    return review_path(settings)


def save_review(review: ReaderReview, path: Path | Settings) -> Path:
    """Save review to `state.db` (Settings) or an explicit YAML export (Path)."""
    if isinstance(path, Settings):
        return save_review_state(path, review)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized: dict[str, Any] = {}
    for key in sorted(review.files):
        entry = review.files[key]
        if entry.is_empty:
            continue
        block = _decision_to_dict(entry.file_decision)
        if entry.pages:
            page_blocks: dict[int, dict[str, Any]] = {}
            for page_num in sorted(entry.pages):
                p_dict = _decision_to_dict(entry.pages[page_num])
                if p_dict:
                    page_blocks[int(page_num)] = p_dict
            if page_blocks:
                block["pages"] = page_blocks
        if block:
            serialized[key] = block

    payload = {"files": serialized}
    body = _HEADER_COMMENT + yaml.safe_dump(
        payload,
        sort_keys=False,
        allow_unicode=True,
    )
    atomic_write_text(path, body)
    drop_stale_write_temps(path.parent)
    return path


def set_file_review(
    review: ReaderReview,
    source: str | Path,
    *,
    prefer: str = "",
    tags: Iterable[str] = (),
    notes: str = "",
    raw_docs_dir: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> str:
    """Set or update the file-level review for `source`; returns the stored key."""
    existing_key = resolve_review_key(
        review, source, raw_docs_dir=raw_docs_dir, roots=roots
    )
    key = existing_key or review_key(
        source, raw_docs_dir=raw_docs_dir, roots=roots
    )
    prev = review.files.get(key)
    entry = FileReview(
        prefer=prefer.strip().lower(),
        tags=normalize_tags(tags),
        notes=notes.strip(),
        pages=dict(prev.pages) if prev is not None else {},
    )
    if entry.is_empty:
        review.files.pop(key, None)
    else:
        review.files[key] = entry
    return key


def set_page_review(
    review: ReaderReview,
    source: str | Path,
    page: int,
    *,
    prefer: str = "",
    tags: Iterable[str] = (),
    notes: str = "",
    raw_docs_dir: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> str:
    """Set or update a page-level review for `(source, page)`; returns the stored key."""
    existing_key = resolve_review_key(
        review, source, raw_docs_dir=raw_docs_dir, roots=roots
    )
    key = existing_key or review_key(
        source, raw_docs_dir=raw_docs_dir, roots=roots
    )
    prev = review.files.get(key) or FileReview()
    pages = dict(prev.pages)
    dec = ReviewDecision(
        prefer=prefer.strip().lower(),
        tags=normalize_tags(tags),
        notes=notes.strip(),
    )
    if dec.is_recorded:
        pages[int(page)] = dec
    else:
        pages.pop(int(page), None)
    entry = FileReview(
        prefer=prev.prefer,
        tags=prev.tags,
        notes=prev.notes,
        pages=pages,
    )
    if entry.is_empty:
        review.files.pop(key, None)
    else:
        review.files[key] = entry
    return key


def clear_review(
    review: ReaderReview,
    source: str | Path,
    *,
    page: int | None = None,
    raw_docs_dir: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> bool:
    """Remove a file-level or page-level override. Returns True if anything changed."""
    key = resolve_review_key(
        review, source, raw_docs_dir=raw_docs_dir, roots=roots
    )
    if key is None or key not in review.files:
        return False
    entry = review.files[key]
    if page is None:
        if not entry.file_decision.is_recorded and not entry.pages:
            return False
        if entry.pages:
            review.files[key] = FileReview(pages=dict(entry.pages))
        else:
            review.files.pop(key, None)
        return True
    if int(page) not in entry.pages:
        return False
    pages = dict(entry.pages)
    pages.pop(int(page), None)
    updated = FileReview(
        prefer=entry.prefer,
        tags=entry.tags,
        notes=entry.notes,
        pages=pages,
    )
    if updated.is_empty:
        review.files.pop(key, None)
    else:
        review.files[key] = updated
    return True


def save_suggestions(
    settings: Settings,
    suggestions: Sequence[dict[str, Any]],
    *,
    llm_model: str = "",
    report_path: Path | None = None,
    error: str = "",
) -> Path:
    """Replace generated Phase 3 suggestions in `state.db`. Does not touch human review."""
    with open_corpus_state(settings, write=True) as con:
        con.execute("BEGIN IMMEDIATE")
        try:
            con.execute("DELETE FROM reader_suggestions")
            con.execute(
                "INSERT INTO reader_suggestion_meta (one, llm_model, report, error) "
                "VALUES (1, ?, ?, ?) "
                "ON CONFLICT(one) DO UPDATE SET llm_model=excluded.llm_model, "
                "report=excluded.report, error=excluded.error",
                (
                    llm_model,
                    str(report_path) if report_path is not None else "",
                    error,
                ),
            )
            for raw in suggestions:
                if not isinstance(raw, dict):
                    continue
                src = str(raw.get("source") or "").strip()
                if not src:
                    continue
                page = 0 if raw.get("page") is None else int(raw["page"])
                source_key = review_source_key(src, settings)
                conf_raw = raw.get("confidence")
                codes = raw.get("reason_codes") or []
                if not isinstance(codes, list):
                    codes = []
                con.execute(
                    "INSERT INTO reader_suggestions ("
                    "source_key, page, prefer, notes, confidence, reason_codes, state"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        source_key,
                        page,
                        str(raw.get("reader_id") or "").strip().lower(),
                        str(raw.get("notes") or "").strip(),
                        None if conf_raw is None else float(conf_raw),
                        json.dumps([str(c) for c in codes], ensure_ascii=False),
                        str(
                            raw.get("state")
                            or ("suggested" if raw.get("reader_id") else "pending_llm")
                        ),
                    ),
                )
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
    return suggested_path(settings)


def load_suggestions(settings: Settings) -> dict[tuple[str, int | None], ReaderSuggestion]:
    """Load optional Phase 3 LLM shortlist suggestions keyed by `(source_key, page)`."""
    if bound_corpus_id(settings) is None:
        return {}
    out: dict[tuple[str, int | None], ReaderSuggestion] = {}
    with open_corpus_state(settings) as con:
        rows = con.execute(
            "SELECT source_key, page, prefer, notes, confidence, reason_codes, state "
            "FROM reader_suggestions"
        ).fetchall()
        for source_key, page, prefer, notes, confidence, reason_codes, state in rows:
            try:
                codes = json.loads(str(reason_codes or "[]"))
            except json.JSONDecodeError:
                codes = []
            if not isinstance(codes, list):
                codes = []
            page_i = None if int(page) == 0 else int(page)
            label = source_key_review_label(str(source_key))
            sug = ReaderSuggestion(
                reader_id=str(prefer or "").strip().lower(),
                confidence=None if confidence is None else float(confidence),
                reason_codes=tuple(str(c) for c in codes),
                notes=str(notes or "").strip(),
                state=str(state or ("suggested" if prefer else "pending_llm")),
            )
            out[(label, page_i)] = sug
            try:
                host = str(
                    Path(settings.raw_docs_dir).joinpath(*label.split("/")).resolve()
                )
                out[(host, page_i)] = sug
            except Exception:
                pass
    return out


def suggestion_for_row(
    suggestions: dict[tuple[str, int | None], ReaderSuggestion],
    row: dict[str, Any],
    *,
    raw_docs_dir: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> ReaderSuggestion | None:
    if not suggestions:
        return None
    source = str(row.get("source") or "")
    page = None if row.get("page") is None else int(row["page"])
    for key in _candidate_keys(source, raw_docs_dir=raw_docs_dir, roots=roots):
        found = suggestions.get((key, page))
        if found is not None:
            return found
    return None


def queue_stats(
    rows: Sequence[dict[str, Any]],
    review: ReaderReview,
    *,
    raw_docs_dir: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> ReviewQueueStats:
    flagged = [r for r in rows if r.get("kind") in {"file_flag", "page_flag"}]
    reviewed = 0
    pending_files = 0
    pending_pages = 0
    for row in flagged:
        is_rev, _ = effective_status_for_row(
            review, row, raw_docs_dir=raw_docs_dir, roots=roots
        )
        if is_rev:
            reviewed += 1
        elif row.get("kind") == "file_flag":
            pending_files += 1
        else:
            pending_pages += 1
    preferred_files = sum(1 for entry in review.files.values() if entry.prefer)
    skipped_files = sum(1 for entry in review.files.values() if entry.skip_index)
    return ReviewQueueStats(
        total_flagged=len(flagged),
        reviewed=reviewed,
        pending=len(flagged) - reviewed,
        pending_files=pending_files,
        pending_pages=pending_pages,
        preferred_files=preferred_files,
        skipped_files=skipped_files,
    )


def _format_mill_items(items: Sequence[MillItem]) -> str:
    if not items:
        return "(empty)"
    blocks: list[str] = []
    last_headings: tuple[str, ...] = ()
    for item in items:
        text = item.text.strip()
        if item.headings and item.headings != last_headings and item.kind != "heading":
            blocks.append(f"» {' > '.join(item.headings)}")
            last_headings = item.headings
        if item.kind == "heading":
            last_headings = item.headings or (text,)
            blocks.append(f"[HEADING] {text}")
        elif item.kind == "table":
            blocks.append(f"[TABLE]\n{text}")
        elif item.kind == "figure":
            blocks.append(f"[FIGURE] {text}" if text else "[FIGURE]")
        elif item.kind == "list":
            blocks.append(f"[LIST] {text}")
        elif item.kind == "footnote":
            blocks.append(f"[FOOTNOTE] {text}")
        else:
            blocks.append(text)
    return "\n\n".join(b for b in blocks if b)


def load_sidecar_document(
    settings: Settings,
    reader_id: str,
    source: str,
) -> MillDocument | None:
    from grain.structure import ParseCacheError, load_cache_payload

    path = sidecar_path(settings, reader_id, normalize_source(source))
    if not path.is_file():
        return None
    raw = load_cache_payload(path, kind="compare cache")
    doc = document_from_dict(raw)
    current = normalize_source(source)
    if doc.source != current:
        from dataclasses import replace

        return replace(doc, source=current)
    return doc


def load_sidecar_view(
    settings: Settings,
    reader_id: str,
    source: str,
    *,
    page: int | None = None,
    fallback_sample: str = "",
    error: str = "",
    document: MillDocument | None | object = ...,
) -> SidecarView:
    """Load full sidecar output for one reader on a page (or whole doc summary)."""
    doc = (
        load_sidecar_document(settings, reader_id, source)
        if document is ...
        else document
    )
    if doc is None:
        text = f"ERROR: {error}" if error else (fallback_sample or "(no sidecar on disk)")
        return SidecarView(
            reader_id=reader_id,
            exists=False,
            page=page,
            text=text,
            item_count=0,
            chars=len(fallback_sample),
            headings=0,
            tables=0,
            figures=0,
            page_count=0,
            error=error,
        )

    all_pages = sorted({item.locator for item in doc.items if item.locator > 0})
    if page is not None:
        items = [item for item in doc.items if item.locator == int(page)]
    else:
        items = list(doc.items)

    chars = sum(len(item.text) for item in items)
    headings = sum(1 for item in items if item.kind == "heading")
    tables = sum(1 for item in items if item.kind == "table")
    figures = sum(1 for item in items if item.kind == "figure")
    text = _format_mill_items(items)
    if error:
        text = f"ERROR: {error}\n\n{text}"
    return SidecarView(
        reader_id=reader_id,
        exists=True,
        page=page,
        text=text,
        item_count=len(items),
        chars=chars,
        headings=headings,
        tables=tables,
        figures=figures,
        page_count=len(all_pages),
        error=error,
    )


def pdf_page_count(source: str | Path) -> int:
    path = Path(source)
    if not path.is_file() or path.suffix.lower() != ".pdf":
        return 0
    try:
        import pymupdf  # type: ignore
    except ImportError:
        return 0
    with pymupdf.open(str(path)) as doc:
        return len(doc)


def render_pdf_page_png(
    source: str | Path,
    page: int,
    *,
    dpi: int = 130,
) -> tuple[bytes, int, int]:
    """Render 1-based PDF `page` to PNG bytes, returning `(png_bytes, width, height)`."""
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    import pymupdf  # type: ignore

    with pymupdf.open(str(path)) as doc:
        if len(doc) == 0:
            raise ValueError("PDF has 0 pages")
        idx = max(0, min(len(doc) - 1, int(page) - 1))
        pix = doc[idx].get_pixmap(dpi=dpi, alpha=False)
        return pix.tobytes("png"), int(pix.width), int(pix.height)


AMBIGUOUS_REVIEW_REASONS = frozenset(
    {
        "numeric_drop",
        "table_missing",
        "table_shape",
        "table_shift",
        "table_empty_cells",
        "table_dup_cells",
        "garbled",
        "repeated_cells",
    }
)


def route_compare_flags_to_review(
    settings: Settings,
    rows: Iterable[dict[str, Any]],
) -> None:
    """Record pending review for ambiguous compare flags. Human decisions stay."""
    review = load_review(settings)
    changed = False
    raw_docs_dir = settings.raw_docs_dir
    for row in rows:
        if row.get("kind") not in {"file_flag", "page_flag"}:
            continue
        reasons = {str(item) for item in (row.get("reasons") or [])}
        if not reasons.intersection(AMBIGUOUS_REVIEW_REASONS):
            continue
        source = str(row.get("source") or "")
        if not source:
            continue
        key = resolve_review_key(review, source, raw_docs_dir=raw_docs_dir) or review_key(
            source, raw_docs_dir=raw_docs_dir
        )
        entry = review.files.get(key) or FileReview()
        if row.get("kind") == "page_flag" and row.get("page") is not None:
            if entry.file_decision.is_set:
                continue
            page = int(row["page"])
            current = entry.pages.get(page, ReviewDecision())
            if current.is_set or PENDING_REVIEW_TAG in current.tags:
                continue
            pages = dict(entry.pages)
            pages[page] = ReviewDecision(
                prefer=current.prefer,
                tags=normalize_tags((*current.tags, PENDING_REVIEW_TAG)),
                notes=current.notes,
            )
            review.files[key] = FileReview(
                prefer=entry.prefer,
                tags=entry.tags,
                notes=entry.notes,
                pages=pages,
            )
            changed = True
            continue
        if entry.file_decision.is_set or PENDING_REVIEW_TAG in entry.tags:
            continue
        review.files[key] = FileReview(
            prefer=entry.prefer,
            tags=normalize_tags((*entry.tags, PENDING_REVIEW_TAG)),
            notes=entry.notes,
            pages=dict(entry.pages),
        )
        changed = True
    if changed:
        save_review(review, settings)
