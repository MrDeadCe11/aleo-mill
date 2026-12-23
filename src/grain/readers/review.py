"""Human verification + tagging for PDF reader bakeoff (Step 4, Phase 4).

Curated overrides live in `config/readers.review.yaml` (or `<raw_docs_dir>/../readers.review.yaml`
when present). Re-running `compare-readers` never overwrites this file.
Phase 3 LLM suggestions (when present) live separately in `readers.suggested.yaml`.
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
from grain.structure import atomic_write_text, drop_stale_write_temps
from mill.config import ROOT, Settings

KNOWN_REVIEW_TAGS: tuple[str, ...] = (
    "ok",
    "bad_ocr",
    "needs_rescan",
    "layout_fail",
    "skip_index",
)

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
        return bool(self.prefer or self.tags or self.notes.strip())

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
        return not self.file_decision.is_set and not any(
            d.is_set for d in self.pages.values()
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
    """Active human review file. Prefer `<raw_docs_dir>/../readers.review.yaml` when present."""
    if settings is not None:
        corpus_local = settings.raw_docs_dir.resolve().parent / "readers.review.yaml"
        if corpus_local.is_file():
            return corpus_local
    return ROOT / "config" / "readers.review.yaml"


def suggested_path(settings: Settings) -> Path:
    """Generated Phase 3 LLM suggestion file (safe to regenerate on compare)."""
    return Path(settings.store_dir) / "readers.suggested.yaml"


def review_key(source: str | Path, raw_docs_dir: Path | None = None) -> str:
    """Stable portable key for a source file (relative posix under `raw_docs_dir` when possible)."""
    norm = normalize_source(source)
    if raw_docs_dir is not None:
        try:
            rel = Path(norm).resolve().relative_to(raw_docs_dir.resolve())
            return rel.as_posix()
        except ValueError:
            pass
    return norm


def _candidate_keys(source: str | Path, raw_docs_dir: Path | None = None) -> list[str]:
    norm = normalize_source(source)
    candidates: list[str] = []
    portable = review_key(norm, raw_docs_dir=raw_docs_dir)
    for item in (portable, norm):
        if item and item not in candidates:
            candidates.append(item)
    return candidates


def _unique_basename_key(keys: Sequence[str] | dict[str, Any], source: str | Path) -> str | None:
    """Return a basename review key only when exactly one stored key shares it."""
    base = Path(normalize_source(source)).name
    matches = [
        key
        for key in keys
        if Path(str(key).replace("\\", "/")).name == base
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def resolve_review_key(
    review: ReaderReview,
    source: str | Path,
    *,
    raw_docs_dir: Path | None = None,
) -> str | None:
    """Find the existing key in `review.files` matching `source`, if any."""
    candidates = _candidate_keys(source, raw_docs_dir=raw_docs_dir)
    for key in candidates:
        if key in review.files:
            return key
    norm_posix = Path(normalize_source(source)).as_posix()
    suffix_matches: list[str] = []
    for existing_key in review.files:
        ex_posix = existing_key.replace("\\", "/")
        if norm_posix == ex_posix or norm_posix.endswith("/" + ex_posix):
            suffix_matches.append(existing_key)
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if len(suffix_matches) > 1:
        return None
    return _unique_basename_key(review.files, source)


def file_review_for(
    review: ReaderReview,
    source: str | Path,
    *,
    raw_docs_dir: Path | None = None,
) -> FileReview | None:
    key = resolve_review_key(review, source, raw_docs_dir=raw_docs_dir)
    return review.files.get(key) if key is not None else None


def decision_for_row(
    review: ReaderReview,
    row: dict[str, Any],
    *,
    raw_docs_dir: Path | None = None,
) -> ReviewDecision:
    """Direct decision recorded for a `file_flag` or `page_flag` row."""
    source = str(row.get("source") or "")
    entry = file_review_for(review, source, raw_docs_dir=raw_docs_dir)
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
) -> tuple[bool, str]:
    """Return `(is_reviewed, display_label)` for queue rendering.

    A `page_flag` counts as reviewed if it has its own page decision OR its parent
    file already has a file-level decision (`skip_index`, `prefer:...`, or tag).
    """
    direct = decision_for_row(review, row, raw_docs_dir=raw_docs_dir)
    if direct.is_set:
        return True, direct.summary()
    if row.get("kind") == "page_flag":
        entry = file_review_for(review, str(row.get("source") or ""), raw_docs_dir=raw_docs_dir)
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


def load_review(path: Path | None = None) -> ReaderReview:
    target = path or review_path()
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
                if dec.is_set:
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


def _decision_to_dict(dec: ReviewDecision) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if dec.prefer:
        out["prefer"] = dec.prefer
    if dec.tags:
        out["tags"] = list(dec.tags)
    if dec.notes.strip():
        out["notes"] = dec.notes.strip()
    return out


def save_review(review: ReaderReview, path: Path) -> Path:
    """Atomically save `ReaderReview` to YAML."""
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
) -> str:
    """Set or update the file-level review for `source`; returns the stored key."""
    existing_key = resolve_review_key(review, source, raw_docs_dir=raw_docs_dir)
    key = existing_key or review_key(source, raw_docs_dir=raw_docs_dir)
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
) -> str:
    """Set or update a page-level review for `(source, page)`; returns the stored key."""
    existing_key = resolve_review_key(review, source, raw_docs_dir=raw_docs_dir)
    key = existing_key or review_key(source, raw_docs_dir=raw_docs_dir)
    prev = review.files.get(key) or FileReview()
    pages = dict(prev.pages)
    dec = ReviewDecision(
        prefer=prefer.strip().lower(),
        tags=normalize_tags(tags),
        notes=notes.strip(),
    )
    if dec.is_set:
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
) -> bool:
    """Remove a file-level or page-level override. Returns True if anything changed."""
    key = resolve_review_key(review, source, raw_docs_dir=raw_docs_dir)
    if key is None or key not in review.files:
        return False
    entry = review.files[key]
    if page is None:
        if not entry.file_decision.is_set and not entry.pages:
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


_SUGGESTED_HEADER = (
    "# Generated LLM reader shortlist (advisory only).\n"
    "# Re-running compare --llm may refresh this file.\n"
    "# Human overrides stay in readers.review.yaml and are never written here.\n"
)


def save_suggestions(
    settings: Settings,
    suggestions: Sequence[dict[str, Any]],
    *,
    llm_model: str = "",
    report_path: Path | None = None,
    error: str = "",
) -> Path:
    """Atomically write generated Phase 3 suggestions. Does not touch human review YAML."""
    path = suggested_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "llm_model": llm_model,
        "report": str(report_path) if report_path is not None else "",
        "error": error,
        "suggestions": list(suggestions),
    }
    body = _SUGGESTED_HEADER + yaml.safe_dump(
        payload,
        sort_keys=False,
        allow_unicode=True,
    )
    atomic_write_text(path, body)
    drop_stale_write_temps(path.parent)
    return path


def load_suggestions(settings: Settings) -> dict[tuple[str, int | None], ReaderSuggestion]:
    """Load optional Phase 3 LLM shortlist suggestions keyed by `(source_key, page)`."""
    path = suggested_path(settings)
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        return {}
    out: dict[tuple[str, int | None], ReaderSuggestion] = {}
    items = data.get("suggestions")
    if isinstance(items, list):
        for raw in items:
            if not isinstance(raw, dict):
                continue
            src = str(raw.get("source") or "").strip()
            if not src:
                continue
            page = None if raw.get("page") is None else int(raw["page"])
            conf_raw = raw.get("confidence")
            conf = None if conf_raw is None else float(conf_raw)
            codes = raw.get("reason_codes") or ()
            sug = ReaderSuggestion(
                reader_id=str(raw.get("reader_id") or "").strip().lower(),
                confidence=conf,
                reason_codes=tuple(str(c) for c in codes) if isinstance(codes, list) else (),
                notes=str(raw.get("notes") or "").strip(),
                state=str(raw.get("state") or ("suggested" if raw.get("reader_id") else "pending_llm")),
            )
            out[(review_key(src, raw_docs_dir=settings.raw_docs_dir), page)] = sug
            out[(normalize_source(src), page)] = sug
    return out


def suggestion_for_row(
    suggestions: dict[tuple[str, int | None], ReaderSuggestion],
    row: dict[str, Any],
    *,
    raw_docs_dir: Path | None = None,
) -> ReaderSuggestion | None:
    if not suggestions:
        return None
    source = str(row.get("source") or "")
    page = None if row.get("page") is None else int(row["page"])
    for key in _candidate_keys(source, raw_docs_dir=raw_docs_dir):
        found = suggestions.get((key, page))
        if found is not None:
            return found
    base = Path(normalize_source(source)).name
    matches = [
        sug
        for (key, sug_page), sug in suggestions.items()
        if sug_page == page and Path(str(key).replace("\\", "/")).name == base
    ]
    unique = {id(item): item for item in matches}
    if len(unique) == 1:
        return next(iter(unique.values()))
    return None


def queue_stats(
    rows: Sequence[dict[str, Any]],
    review: ReaderReview,
    *,
    raw_docs_dir: Path | None = None,
) -> ReviewQueueStats:
    flagged = [r for r in rows if r.get("kind") in {"file_flag", "page_flag"}]
    reviewed = 0
    pending_files = 0
    pending_pages = 0
    for row in flagged:
        is_rev, _ = effective_status_for_row(review, row, raw_docs_dir=raw_docs_dir)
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
    path = sidecar_path(settings, reader_id, normalize_source(source))
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return document_from_dict(raw)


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
