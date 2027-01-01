"""Sequential PDF reader compare: Mill sidecars + diff flags.

One file at a time. One reader fully done before the next starts.
Does not write the live index.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
from array import array
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from weakref import finalize

from grain.ingest import corpus_files, file_fingerprint
from grain.readers import (
    PDF_READER_PREFERENCE,
    MillDocument,
    configured_allow_disable,
    enabled_readers_for_path,
    list_readers,
    reader_state,
    require_reader_models,
)
from grain.readers.codec import document_from_dict
from grain.readers.timed import (
    ReaderTimeout,
    read_with_timeout,
    runs_in_worker,
    scratch_directory,
)
from grain.spans import normalize_source
from grain.store.corpus import (
    bound_corpus_id,
    compare_cache_dir,
    ensure_corpus_dir,
    chmod_owner_only,
    reports_dir,
    resolve_corpus_id,
)
from grain.structure import (
    ParseCacheError,
    compare_cache_path,
    load_cache_payload,
    reader_cfg_hash,
    structure_root as _structure_root,
    write_compare_shadow,
)
from mill.config import Settings
from mill.progress import ProgressFn, notify

REPORT_SCHEMA_VERSION = 1

_LOG = logging.getLogger(__name__)

# Kept for tests / callers that still import the old length thresholds.
PAGE_CHAR_DELTA_ABS = 80
PAGE_CHAR_DELTA_RATIO = 0.25
PAGE_EMPTY_MIN_CHARS = 20
FILE_CHAR_DELTA_ABS = 200
FILE_CHAR_DELTA_RATIO = 0.25
STRUCT_HEADING_DELTA_ABS = 10
STRUCT_HEADING_DELTA_RATIO = 0.50
STRUCT_TABLE_DELTA_ABS = 5
STRUCT_TABLE_DELTA_RATIO = 0.50
STRUCT_TABLE_MISSING_MIN = 3
SAMPLE_CHARS = 1200

# Word-level compare after stripping Markdown / table chrome.
WORD_JACCARD_MIN = 0.90
FILE_TOKEN_DELTA_ABS = 40
FILE_TOKEN_DELTA_RATIO = 0.35
PAGE_TOKEN_DELTA_ABS = 12
PAGE_TOKEN_DELTA_RATIO = 0.35
PAGE_EMPTY_MIN_WORDS = 4

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_MD_EMPHASIS_RE = re.compile(r"(\*\*|__|~~|`+)")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+", re.M)
_MD_CHROME_RE = re.compile(r"[|\-]+")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

HOT_PAGES: tuple[tuple[str, int], ...] = ()

READER_LICENSE_NOTES: dict[str, str] = {
    "docling": "MIT",
    "unstructured": "Apache-2.0",
    "marker": "code Apache-2.0; weights RAIL revenue threshold",
    "mineru": "Apache-2.0 plus conditions",
    "pymupdf4llm": "AGPL-3.0 or Artifex commercial",
    "pypdf": "BSD-style (pypdf)",
}


@dataclass
class ReaderRun:
    reader_id: str
    state: str
    doc: MillDocument | None = None
    error: str = ""
    wall_s: float = 0.0
    sidecar: str = ""


def _encode_row(row: dict[str, Any]) -> bytes:
    return (json.dumps(row, ensure_ascii=False, default=str) + "\n").encode("utf-8")


class ReportRows(Sequence[dict[str, Any]]):
    """Read-only report rows: a header in memory and the body on disk.

    The body lives in an unlinked scratch file owned by this object, so rows
    stay readable after the report itself is replaced or removed.
    """

    def __init__(self, header: dict[str, Any] | None = None) -> None:
        self.header = header
        self._offsets = array("Q", [0])
        with scratch_directory("mill-compare-") as work:
            self._body = tempfile.TemporaryFile(dir=work)
        finalize(self, self._body.close)

    def _append(self, row: dict[str, Any]) -> None:
        line = _encode_row(row)
        self._body.write(line)
        self._offsets.append(self._offsets[-1] + len(line))

    def _extend(self, rows: Iterable[dict[str, Any]]) -> None:
        for row in rows:
            self._append(row)

    def _seal(self) -> None:
        self._body.flush()

    def _copy_body(self, out) -> None:
        self._body.seek(0)
        shutil.copyfileobj(self._body, out)

    def _read(self, start: int, stop: int) -> bytes:
        fd = self._body.fileno()
        chunks = []
        while start < stop:
            piece = os.pread(fd, stop - start, start)
            if not piece:
                raise OSError("compare report body ended early")
            chunks.append(piece)
            start += len(piece)
        return b"".join(chunks)

    def close(self) -> None:
        self._body.close()

    def __len__(self) -> int:
        return len(self._offsets) - (0 if self.header is not None else 1)

    def __getitem__(self, index):
        size = len(self)
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(size))]
        if index < 0:
            index += size
        if not 0 <= index < size:
            raise IndexError("report row index out of range")
        if self.header is not None:
            if index == 0:
                return self.header
            index -= 1
        return json.loads(self._read(self._offsets[index], self._offsets[index + 1]))

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if self.header is not None:
            yield self.header
        count = len(self._offsets) - 1
        start = 0
        while start < count:
            stop = min(start + 64, count)
            chunk = self._read(self._offsets[start], self._offsets[stop])
            for line in chunk.split(b"\n")[:-1]:
                yield json.loads(line)
            start = stop


@dataclass
class CompareResult:
    report_path: Path
    structure_dir: Path
    files: int = 0
    flagged_files: int = 0
    flagged_pages: int = 0
    rows: Sequence[dict[str, Any]] = ()


def structure_root(settings: Settings) -> Path:
    return _structure_root(settings)


def sidecar_path(settings: Settings, reader_id: str, source: str) -> Path:
    path = Path(source)
    corpus_id = bound_corpus_id(settings)
    if path.is_file() and corpus_id is not None:
        sha256 = file_fingerprint(path)[0]
        return compare_cache_path(settings, sha256, reader_id, write=False)
    root = (
        compare_cache_dir(Path(settings.lance_dir), corpus_id)
        if corpus_id is not None
        else Path(settings.lance_dir) / "compare_cache"
    )
    wanted = normalize_source(source)
    if root.is_dir():
        for cache in sorted(root.glob(f"*-{reader_id}-*.json")):
            raw = load_cache_payload(cache, kind="compare cache")
            if normalize_source(str(raw.get("source") or "")) == wanted:
                return cache
    digest = file_fingerprint(path)[0] if path.is_file() else hashlib.sha256(
        wanted.encode("utf-8")
    ).hexdigest()
    cfg = reader_cfg_hash(settings, reader_id)
    return root / f"{digest}-{reader_id}-{cfg}.json"


def _load_shadow_document(settings: Settings, reader_id: str, source: str) -> MillDocument | None:
    path = sidecar_path(settings, reader_id, source)
    if not path.is_file():
        return None
    raw = load_cache_payload(path, kind="compare cache")
    doc = document_from_dict(raw)
    current = normalize_source(source)
    if doc.source != current:
        return replace(doc, source=current)
    return doc


def document_from_bakeoff_shadows(
    settings: Settings,
    source: str,
    *,
    readers_raw: str | None = None,
    disable_raw: str | None = None,
    prefer: str | None = None,
    page_prefers: dict[int, str] | None = None,
) -> MillDocument | None:
    """Pick indexed flour from bakeoff shadows. None means the caller should re-read."""
    source = normalize_source(source)
    path = Path(source)
    enabled = list(
        enabled_readers_for_path(
            path, readers_raw=readers_raw, disable_raw=disable_raw,
            allow_external_calls=settings.allow_external_calls,
        )
    )
    _allow, disabled = configured_allow_disable(readers_raw, disable_raw)
    prefer_id = (prefer or "").strip().lower()
    if prefer_id in disabled:
        prefer_id = ""
    page_pref_map = {
        int(page): str(rid).strip().lower()
        for page, rid in (page_prefers or {}).items()
        if str(rid or "").strip() and str(rid).strip().lower() not in disabled
    }
    wanted = [reader.id for reader in enabled]
    for rid in (prefer_id, *page_pref_map.values()):
        if rid and rid not in wanted:
            wanted.append(rid)

    docs_by_reader: dict[str, MillDocument] = {}
    for reader_id in wanted:
        if not sidecar_is_current(settings, reader_id, source, path):
            continue
        doc = _load_shadow_document(settings, reader_id, source)
        if doc is not None:
            docs_by_reader[reader_id] = doc

    if prefer_id and prefer_id not in docs_by_reader:
        return None
    if any(rid not in docs_by_reader for rid in page_pref_map.values()):
        return None
    if not docs_by_reader:
        return None

    ordered = [docs_by_reader[rid] for rid in wanted if rid in docs_by_reader]
    successes = [doc for doc in ordered if doc.items]
    if not successes:
        # Missing or empty shadows: live ingest can still try remaining readers / fallback.
        return None

    preferred = prefer_id or (enabled[0].id if enabled else successes[0].reader_id)
    pool = successes
    winner = pool[0]
    for doc in pool:
        if doc.reader_id == preferred:
            winner = doc
            break

    if page_pref_map:
        merged_items = list(winner.items)
        for page_num, target_rid in sorted(page_pref_map.items()):
            alt_doc = docs_by_reader.get(target_rid)
            if alt_doc is None:
                continue
            alt_page_items = [it for it in alt_doc.items if it.locator == page_num]
            if not alt_page_items:
                continue
            before = [it for it in merged_items if it.locator < page_num]
            after = [it for it in merged_items if it.locator > page_num]
            merged_items = before + alt_page_items + after
        winner = replace(winner, items=tuple(merged_items))

    fallback_from = preferred if winner.reader_id != preferred else ""
    return replace(
        winner,
        fallback_from=fallback_from,
        readers_ran=tuple(docs_by_reader),
    )


def latest_diff_report(
    directory: Path | None = None,
    settings: Settings | None = None,
) -> Path | None:
    if directory is not None:
        root = directory
    elif settings is not None:
        try:
            root = reports_dir(Path(settings.lance_dir), resolve_corpus_id(settings))
        except Exception:
            return None
    else:
        return None
    if not root.is_dir():
        return None
    found = list(root.glob("*-reader-diff.jsonl"))
    if not found:
        return None
    return max(found, key=lambda path: path.stat().st_mtime)


def prune_old_diff_reports(directory: Path, keep: Path) -> int:
    """Keep one compare report in `directory`. Return files removed."""
    if not directory.is_dir():
        return 0
    keep_resolved = keep.resolve()
    removed = 0
    for path in directory.glob("*-reader-diff.jsonl"):
        if not path.is_file() or path.resolve() == keep_resolved:
            continue
        path.unlink()
        removed += 1
    return removed


def _check_report_version(header: dict[str, Any] | None) -> None:
    if header is not None and header.get("kind") == "report":
        if header.get("schema_version") != REPORT_SCHEMA_VERSION:
            raise ParseCacheError("unsupported report schema version")


def _iter_diff_rows(path: Path) -> Iterator[dict[str, Any]]:
    # JSONL records end at \n. str.splitlines() also breaks on U+0085 NEL,
    # which PDF extracts can leave inside sample strings.
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def load_diff_rows(path: Path) -> list[dict[str, Any]]:
    rows = list(_iter_diff_rows(path))
    _check_report_version(rows[0] if rows else None)
    return rows


def flagged_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("kind") in {"file_flag", "page_flag"}]


def format_side_by_side(row: dict[str, Any]) -> str:
    samples = row.get("samples") or {}
    reasons = ", ".join(row.get("reasons") or []) or "(none)"
    lines = [
        f"{row.get('kind')}  {row.get('source')}"
        + (f"  page {row.get('page')}" if row.get("page") is not None else ""),
        f"reasons: {reasons}",
        "",
    ]
    if not samples:
        lines.append("(no Mill samples)")
        return "\n".join(lines)
    for reader_id, text in samples.items():
        lines.append(f"=== {reader_id} ===")
        lines.append(str(text or "").rstrip() or "(empty)")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _unload(reader) -> None:
    from grain.readers.optional import release_memory

    try:
        unload = getattr(reader, "unload", None)
        if callable(unload):
            unload()
    except Exception:
        _LOG.exception("Could not unload reader %s", reader.id)
    finally:
        try:
            release_memory()
        except Exception:
            _LOG.exception("Could not release reader memory")


def _page_map(doc: MillDocument) -> dict[int, list]:
    pages: dict[int, list] = {}
    for item in doc.items:
        pages.setdefault(int(item.locator), []).append(item)
    return pages


def _page_text(items: Sequence) -> str:
    return "\n\n".join(str(item.text) for item in items if str(item.text).strip())


def _clip(text: str) -> str:
    text = text.strip()
    if len(text) <= SAMPLE_CHARS:
        return text
    return text[: SAMPLE_CHARS - 1] + "…"


def _char_delta_flag(a: int, b: int, *, abs_min: int, ratio: float) -> bool:
    delta = abs(a - b)
    if delta < abs_min:
        return False
    scale = max(a, b, 1)
    return (delta / scale) >= ratio


def strip_formatting(text: str) -> str:
    """Drop Markdown / HTML / table chrome so compare sees words, not markup."""
    cleaned = _HTML_COMMENT_RE.sub(" ", text or "")
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _MD_EMPHASIS_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("*", " ").replace("_", " ")
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_CHROME_RE.sub(" ", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def compare_words(text: str) -> list[str]:
    """Casefolded Unicode word tokens after `strip_formatting`."""
    return _WORD_RE.findall(strip_formatting(text).casefold())


def word_jaccard(left: Sequence[str], right: Sequence[str]) -> float:
    a, b = set(left), set(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _normalized_len(text: str) -> int:
    """Measure stripped content length (legacy helper used by review diagnostics)."""
    return len(strip_formatting(text))


def _token_delta_flag(a: int, b: int, *, abs_min: int, ratio: float) -> bool:
    """True when one side dropped or inflated word tokens vs the other."""
    delta = abs(a - b)
    if delta < abs_min:
        return False
    lo, hi = min(a, b), max(a, b)
    if lo == 0:
        return hi >= abs_min
    return (hi / lo) >= (1.0 + ratio)


def _word_lists_disagree(
    left_words: Sequence[str],
    right_words: Sequence[str],
    *,
    abs_min: int,
    ratio: float,
) -> bool:
    if word_jaccard(left_words, right_words) < WORD_JACCARD_MIN:
        return True
    return _token_delta_flag(
        len(left_words), len(right_words), abs_min=abs_min, ratio=ratio
    )


def _words_disagree(
    left_text: str,
    right_text: str,
    *,
    abs_min: int,
    ratio: float,
) -> bool:
    return _word_lists_disagree(
        compare_words(left_text),
        compare_words(right_text),
        abs_min=abs_min,
        ratio=ratio,
    )


def _has_structure(doc: MillDocument) -> bool:
    """True when a reader emitted typed structure (not flat page paragraphs like pypdf)."""
    return any(item.kind != "paragraph" or bool(item.headings) for item in doc.items)


def _structure_counts(doc: MillDocument) -> dict[str, int]:
    counts = {"heading": 0, "table": 0, "figure": 0}
    for item in doc.items:
        if item.kind in counts:
            counts[item.kind] += 1
    return counts


def _structure_delta_flag(left: dict[str, int], right: dict[str, int]) -> bool:
    """Flag large heading/table count disagreements between two structured readers."""
    lh, rh = left["heading"], right["heading"]
    if _char_delta_flag(
        lh, rh, abs_min=STRUCT_HEADING_DELTA_ABS, ratio=STRUCT_HEADING_DELTA_RATIO
    ):
        return True
    lt, rt = left["table"], right["table"]
    if (lt == 0) != (rt == 0) and max(lt, rt) >= STRUCT_TABLE_MISSING_MIN:
        return True
    if _char_delta_flag(
        lt, rt, abs_min=STRUCT_TABLE_DELTA_ABS, ratio=STRUCT_TABLE_DELTA_RATIO
    ):
        return True
    return False


def _metrics_row(source: str, run: ReaderRun) -> dict[str, Any]:
    doc = run.doc
    pages = _page_map(doc) if doc is not None else {}
    chars = sum(len(_page_text(items)) for items in pages.values())
    counts = _structure_counts(doc) if doc is not None else {"heading": 0, "table": 0, "figure": 0}
    return {
        "kind": "metrics",
        "source": source,
        "reader_id": run.reader_id,
        "state": run.state,
        "pages_with_text": sum(1 for items in pages.values() if _page_text(items)),
        "chars": chars,
        "wall_s": round(run.wall_s, 3),
        "error": run.error,
        "headings": counts["heading"],
        "tables": counts["table"],
        "figures": counts["figure"],
        "sidecar": run.sidecar,
        "license": READER_LICENSE_NOTES.get(run.reader_id, ""),
    }


def _doc_text(doc: MillDocument) -> str:
    return " ".join(item.text for item in doc.items)


def _pair_file_reasons(left: ReaderRun, right: ReaderRun) -> list[str]:
    reasons: list[str] = []
    if bool(left.error) != bool(right.error):
        reasons.append("reader_error")
    left_empty = left.doc is None or not left.doc.items
    right_empty = right.doc is None or not right.doc.items
    if left_empty != right_empty:
        reasons.append("empty_doc")
    if left.doc is None or right.doc is None:
        return reasons
    if _word_lists_disagree(
        compare_words(_doc_text(left.doc)),
        compare_words(_doc_text(right.doc)),
        abs_min=FILE_TOKEN_DELTA_ABS,
        ratio=FILE_TOKEN_DELTA_RATIO,
    ):
        reasons.append("word_delta")
    return reasons


def _consensus_file_reasons(runs: Sequence[ReaderRun]) -> list[str]:
    """Flag when the default preferred reader disagrees with the majority, or token counts inflate."""
    successes = [run for run in runs if run.doc is not None]
    reasons: list[str] = []
    word_cache = {
        run.reader_id: compare_words(_doc_text(run.doc))
        for run in successes
        if run.doc is not None
    }
    for i, left in enumerate(successes):
        for right in successes[i + 1 :]:
            left_empty = left.doc is None or not left.doc.items
            right_empty = right.doc is None or not right.doc.items
            if left_empty != right_empty and "empty_doc" not in reasons:
                reasons.append("empty_doc")
            if left.doc is None or right.doc is None:
                continue
            if _word_lists_disagree(
                word_cache[left.reader_id],
                word_cache[right.reader_id],
                abs_min=FILE_TOKEN_DELTA_ABS,
                ratio=FILE_TOKEN_DELTA_RATIO,
            ) and "word_delta" not in reasons:
                reasons.append("word_delta")
    if len(successes) < 2:
        return reasons
    prefer_id = _agree_prefer_id(runs)
    prefer = next((run for run in successes if run.reader_id == prefer_id), successes[0])
    others = [run for run in successes if run.reader_id != prefer.reader_id]
    if not others or prefer.doc is None:
        return reasons
    prefer_words = word_cache.get(prefer.reader_id) or compare_words(_doc_text(prefer.doc))
    disagree = 0
    other_counts: list[int] = []
    for other in others:
        if other.doc is None:
            continue
        other_words = word_cache.get(other.reader_id) or compare_words(_doc_text(other.doc))
        other_counts.append(len(other_words))
        if word_jaccard(prefer_words, other_words) < WORD_JACCARD_MIN:
            disagree += 1
    if disagree > len(others) / 2 and "word_delta" not in reasons:
        reasons.append("word_delta")
    if other_counts:
        median = sorted(other_counts)[len(other_counts) // 2]
        if _token_delta_flag(
            len(prefer_words),
            median,
            abs_min=FILE_TOKEN_DELTA_ABS,
            ratio=FILE_TOKEN_DELTA_RATIO,
        ) and "word_delta" not in reasons:
            reasons.append("word_delta")
    return reasons


def _page_reasons(
    left_items: Sequence,
    right_items: Sequence,
    *,
    left_structured: bool = True,
    right_structured: bool = True,
    left_words: Sequence[str] | None = None,
    right_words: Sequence[str] | None = None,
) -> list[str]:
    reasons: list[str] = []
    if left_words is None:
        left_words = compare_words(_page_text(left_items))
    if right_words is None:
        right_words = compare_words(_page_text(right_items))
    left_n, right_n = len(left_words), len(right_words)
    if (left_n == 0) != (right_n == 0) and max(left_n, right_n) >= PAGE_EMPTY_MIN_WORDS:
        reasons.append("empty_page")
    elif _word_lists_disagree(
        left_words,
        right_words,
        abs_min=PAGE_TOKEN_DELTA_ABS,
        ratio=PAGE_TOKEN_DELTA_RATIO,
    ):
        reasons.append("word_delta")
    # Structure / heading role is display-only once words agree.
    _ = (left_structured, right_structured)
    return reasons


def _is_hot_page(
    source: str,
    page: int,
    hot_pages: tuple[tuple[str, int], ...] = HOT_PAGES,
) -> bool:
    name = Path(source).name
    return any(name == hot_name and page == hot_page for hot_name, hot_page in hot_pages)


def _samples_for_file(runs: Sequence[ReaderRun]) -> dict[str, str]:
    samples: dict[str, str] = {}
    for run in runs:
        if run.doc is None:
            samples[run.reader_id] = run.error or "(no output)"
            continue
        text = "\n\n".join(item.text for item in run.doc.items if item.text.strip())
        samples[run.reader_id] = _clip(text)
    return samples


def _samples_for_page(
    runs: Sequence[ReaderRun],
    page: int,
    *,
    page_maps: dict[str, dict[int, list]] | None = None,
) -> dict[str, str]:
    samples: dict[str, str] = {}
    for run in runs:
        if run.doc is None:
            samples[run.reader_id] = run.error or "(no output)"
            continue
        pages = (page_maps or {}).get(run.reader_id) or _page_map(run.doc)
        samples[run.reader_id] = _clip(_page_text(pages.get(page, [])))
    return samples


def _pdf_paths(settings: Settings, paths: Sequence[str | Path] | None) -> list[Path]:
    files = corpus_files(settings.raw_docs_dir, paths)
    return [path for path in files if path.suffix.lower() == ".pdf"]


def _agree_prefer_id(runs: Sequence[ReaderRun]) -> str:
    """Default reader when stripped words agree: first PDF_READER_PREFERENCE success."""
    ok_ids = [run.reader_id for run in runs if run.doc is not None and not run.error]
    ok = set(ok_ids)
    for reader_id in PDF_READER_PREFERENCE:
        if reader_id in ok:
            return reader_id
    return ok_ids[0] if ok_ids else ""


def sidecar_is_current(
    settings: Settings,
    reader_id: str,
    source: str,
    path: Path,
    *,
    sha256: str | None = None,
) -> bool:
    """True when the bakeoff shadow matches the PDF on disk."""
    dest = sidecar_path(settings, reader_id, source)
    if not dest.is_file():
        return False
    try:
        raw = load_cache_payload(dest, kind="compare cache")
        document_from_dict(raw)
    except ParseCacheError:
        raise
    except Exception:
        return False
    digest = sha256 if sha256 is not None else file_fingerprint(path)[0]
    stored = str(raw.get("sha256") or "")
    stored_cfg = str(raw.get("reader_cfg_hash") or "")
    if stored_cfg != reader_cfg_hash(settings, reader_id):
        return False
    if stored:
        return stored == digest
    try:
        return dest.stat().st_mtime + 1e-6 >= path.stat().st_mtime
    except OSError:
        return False


def _write_shadow_sidecar(
    dest: Path,
    doc: MillDocument,
    *,
    sha256: str,
    mtime: float,
    size: int,
    settings: Settings | None = None,
) -> None:
    if settings is None:
        raise ParseCacheError("compare cache requires settings")
    written = write_compare_shadow(
        settings, doc, sha256=sha256, mtime=mtime, size=size
    )
    if written != dest:
        dest.parent.mkdir(parents=True, exist_ok=True)


def _report_covers(
    header: dict[str, Any] | None,
    reported: set[str],
    pdfs: Sequence[Path],
    *,
    readers_raw: str,
    disable_raw: str,
) -> bool:
    if header is None or header.get("kind") != "report":
        return False
    if str(header.get("readers_raw") or "") != readers_raw:
        return False
    if str(header.get("readers_disable") or "") != disable_raw:
        return False
    if int(header.get("files") or 0) != len(pdfs):
        return False
    wanted = {normalize_source(path) for path in pdfs}
    return wanted == reported


def _header_hot_pages(header: dict[str, Any]) -> tuple[tuple[str, int], ...]:
    raw = header.get("hot_pages") or ()
    pages: list[tuple[str, int]] = []
    for item in raw:
        if isinstance(item, dict):
            pages.append((str(item.get("file") or ""), int(item.get("page") or 0)))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            pages.append((str(item[0]), int(item[1])))
    return tuple(pages)


def _serve_existing_report(
    *,
    pdfs: Sequence[Path],
    readers_raw: str,
    disable_raw: str,
    report_path: Path | None,
    llm: bool,
    allow_external_calls: bool,
    skipped: list[dict[str, str]],
    settings: Settings | None = None,
    hot_pages: tuple[tuple[str, int], ...] | None = None,
) -> CompareResult | None:
    candidate = (
        report_path
        if report_path is not None
        else latest_diff_report(settings=settings)
    )
    if candidate is None or not candidate.is_file():
        return None
    with candidate.open(encoding="utf-8") as fh:
        first = next((line for line in fh if line.strip()), "")
    if not first:
        return None
    header = json.loads(first)
    _check_report_version(header if isinstance(header, dict) else None)
    if not isinstance(header, dict) or header.get("kind") != "report":
        return None
    if (
        str(header.get("readers_raw") or "") != readers_raw
        or str(header.get("readers_disable") or "") != disable_raw
        or int(header.get("files") or 0) != len(pdfs)
        or header.get("allow_external_calls") != allow_external_calls
        or header.get("skipped_readers") != skipped
        or (llm and not header.get("llm_shortlist"))
        or _header_hot_pages(header)
        != (HOT_PAGES if hot_pages is None else tuple(hot_pages))
    ):
        return None
    rows = ReportRows(header)
    reported: set[str] = set()
    try:
        seen_header = False
        for row in _iter_diff_rows(candidate):
            if not seen_header:
                seen_header = True
                continue
            rows._append(row)
            if row.get("kind") == "metrics":
                reported.add(str(row.get("source") or ""))
        rows._seal()
        if {normalize_source(path) for path in pdfs} != reported:
            rows.close()
            return None
    except BaseException:
        rows.close()
        raise
    return CompareResult(
        report_path=candidate,
        structure_dir=Path("."),
        files=len(pdfs),
        flagged_files=int(header.get("flagged_files") or 0),
        flagged_pages=int(header.get("flagged_pages") or 0),
        rows=rows,
    )


def _load_sidecar_run(settings: Settings, reader_id: str, source: str) -> ReaderRun:
    path = sidecar_path(settings, reader_id, source)
    run = ReaderRun(reader_id=reader_id, state="active", sidecar=str(path))
    if not path.is_file():
        run.state = "error"
        run.error = f"missing sidecar: {path}"
        return run
    try:
        raw = load_cache_payload(path, kind="compare cache")
        run.doc = document_from_dict(raw)
    except ParseCacheError:
        raise
    except Exception as exc:
        run.state = "error"
        run.error = f"sidecar: {exc}"
    return run


def _flag_runs(
    source: str,
    runs: Sequence[ReaderRun],
    *,
    settings: Settings,
    hot_pages: tuple[tuple[str, int], ...] = HOT_PAGES,
) -> tuple[list[dict[str, Any]], int, int]:
    """Build file/page flag rows for one source. Returns (rows, file_flags, page_flags)."""
    successes = [run for run in runs if run.doc is not None]
    file_reasons: list[str] = []
    if any(run.error for run in runs):
        file_reasons.append("reader_error")
    if any(run.state == "timeout" for run in runs):
        file_reasons.append("timeout")
    for reason in _consensus_file_reasons(runs):
        if reason not in file_reasons:
            file_reasons.append(reason)
    notes = []
    if not settings.allow_external_calls:
        notes.append("air_gap")
    for run in runs:
        license_note = READER_LICENSE_NOTES.get(run.reader_id)
        if license_note:
            notes.append(f"{run.reader_id}:{license_note}")

    rows: list[dict[str, Any]] = []
    flagged_files = 0
    flagged_pages = 0
    prefer = _agree_prefer_id(runs)
    if file_reasons:
        flagged_files = 1
        rows.append(
            {
                "kind": "file_flag",
                "source": source,
                "reasons": file_reasons,
                "notes": notes,
                "readers": [run.reader_id for run in runs],
                "samples": _samples_for_file(runs),
                "agree_prefer": "",
            }
        )
    else:
        rows.append(
            {
                "kind": "file_agree",
                "source": source,
                "prefer": prefer,
                "readers": [run.reader_id for run in runs],
                "notes": notes,
            }
        )

    page_maps = {
        run.reader_id: _page_map(run.doc)  # type: ignore[arg-type]
        for run in successes
        if run.doc is not None
    }
    page_words = {
        (reader_id, page): compare_words(_page_text(items))
        for reader_id, pages_for_reader in page_maps.items()
        for page, items in pages_for_reader.items()
    }
    pages: set[int] = set()
    for mapped in page_maps.values():
        pages.update(mapped.keys())
    name = Path(source).name
    for hot_name, hot_page in hot_pages:
        if name == hot_name:
            pages.add(hot_page)
    structured = {
        run.reader_id: _has_structure(run.doc)
        for run in successes
        if run.doc is not None
    }
    # Files whose stripped words agree stay off the page queue, except hot pages.
    inspect_pages = bool(file_reasons)
    for page in sorted(pages):
        reasons: list[str] = []
        if inspect_pages:
            # File pick covers word disagreement; queue pages only when a reader
            # is empty vs peers, which a file-level prefer cannot fix alone.
            page_runs = []
            for run in successes:
                items = page_maps.get(run.reader_id, {}).get(page, [])
                page_runs.append((run, items))
            for i, (left_run, left_items) in enumerate(page_runs):
                for right_run, right_items in page_runs[i + 1 :]:
                    for reason in _page_reasons(
                        left_items,
                        right_items,
                        left_structured=structured.get(left_run.reader_id, False),
                        right_structured=structured.get(right_run.reader_id, False),
                        left_words=page_words.get((left_run.reader_id, page)),
                        right_words=page_words.get((right_run.reader_id, page)),
                    ):
                        if reason == "empty_page" and reason not in reasons:
                            reasons.append(reason)
        if _is_hot_page(source, page, hot_pages) and "hot_page" not in reasons:
            reasons.append("hot_page")
        if not reasons:
            continue
        flagged_pages += 1
        rows.append(
            {
                "kind": "page_flag",
                "source": source,
                "page": page,
                "reasons": reasons,
                "samples": _samples_for_page(runs, page, page_maps=page_maps),
            }
        )
    return rows, flagged_files, flagged_pages


def compare_readers(
    settings: Settings,
    *,
    readers_raw: str | None = None,
    disable_raw: str | None = None,
    paths: Sequence[str | Path] | None = None,
    timeout_s: int | None = None,
    report_path: Path | None = None,
    on_status: Callable[[str], None] | None = None,
    on_progress: ProgressFn | None = None,
    from_sidecars: bool = False,
    force: bool = False,
    llm: bool = False,
    llm_client: Any = None,
    llm_complete: Callable[..., Any] | None = None,
    llm_probe: Callable[..., Any] | None = None,
    hot_pages: tuple[tuple[str, int], ...] | None = None,
) -> CompareResult:
    from grain.readers.optional import reader_settings_scope
    from grain.readers.timed import corpus_scratch

    with reader_settings_scope(settings), corpus_scratch(settings):
        return _compare_readers(
            settings,
            readers_raw=readers_raw,
            disable_raw=disable_raw,
            paths=paths,
            timeout_s=timeout_s,
            report_path=report_path,
            on_status=on_status,
            on_progress=on_progress,
            from_sidecars=from_sidecars,
            force=force,
            llm=llm,
            llm_client=llm_client,
            llm_complete=llm_complete,
            llm_probe=llm_probe,
            hot_pages=hot_pages,
        )


def _compare_readers(
    settings: Settings,
    *,
    readers_raw: str | None = None,
    disable_raw: str | None = None,
    paths: Sequence[str | Path] | None = None,
    timeout_s: int | None = None,
    report_path: Path | None = None,
    on_status: Callable[[str], None] | None = None,
    on_progress: ProgressFn | None = None,
    from_sidecars: bool = False,
    force: bool = False,
    llm: bool = False,
    llm_client: Any = None,
    llm_complete: Callable[..., Any] | None = None,
    llm_probe: Callable[..., Any] | None = None,
    hot_pages: tuple[tuple[str, int], ...] | None = None,
) -> CompareResult:
    """Run enabled PDF readers sequentially and write sidecars + a diff report.

    Default: reuse current shadows, re-read only missing or stale reader/file
    pairs, and serve the latest matching report when nothing changed.
    When `from_sidecars=True`, skip reader execution and re-flag existing Mill
    sidecars. Use this after changing compare rules.
    When `force=True`, re-run every enabled reader even if shadows are current.
    When `llm=True`, run the opt-in local shortlist after flags are written.
    A positive timeout caps each fresh read in a separate process.
    """
    corpus_id = resolve_corpus_id(settings)
    timeout_s = settings.reader_timeout_s if timeout_s is None else timeout_s
    hot_pages = HOT_PAGES if hot_pages is None else tuple(hot_pages)
    readers_raw = (
        readers_raw if readers_raw is not None else ",".join(settings.readers)
    )
    disable_raw = (
        disable_raw if disable_raw is not None else ",".join(settings.readers_disable)
    )
    pdfs = _pdf_paths(settings, paths)
    if pdfs and not from_sidecars:
        require_reader_models(
            readers_raw, disable_raw, allow_external_calls=settings.allow_external_calls
        )
    # All paths here are PDFs. Use the same eligible readers for reuse, progress and execution.
    enabled = enabled_readers_for_path(
        "any.pdf", readers_raw=readers_raw, disable_raw=disable_raw,
        allow_external_calls=settings.allow_external_calls,
    )
    allow, disabled = configured_allow_disable(readers_raw, disable_raw)
    allow_set = set(allow) if allow is not None else None
    skipped = []
    for reader in list_readers():
        if ".pdf" not in reader.extensions:
            continue
        state = reader_state(
            reader, disabled=set(disabled), allow=allow_set,
            allow_external_calls=settings.allow_external_calls,
        )
        if state != "active":
            skipped.append({"reader_id": reader.id, "state": state})
    fingerprints = {
        normalize_source(path): file_fingerprint(path) for path in pdfs
    }
    reuse_all = False
    if not force and not from_sidecars:
        reuse_all = True
        for path in pdfs:
            source = normalize_source(path)
            sha256 = fingerprints[source][0]
            if not enabled or any(
                not sidecar_is_current(
                    settings, reader.id, source, path, sha256=sha256
                )
                for reader in enabled
            ):
                reuse_all = False
                break
        if reuse_all:
            served = _serve_existing_report(
                pdfs=pdfs,
                readers_raw=readers_raw,
                disable_raw=disable_raw,
                report_path=report_path,
                llm=llm,
                allow_external_calls=settings.allow_external_calls,
                skipped=skipped,
                settings=settings,
                hot_pages=hot_pages,
            )
            if served is not None:
                served.structure_dir = structure_root(settings)
                if report_path is None:
                    prune_old_diff_reports(served.report_path.parent, served.report_path)
                notify(
                    on_status,
                    on_progress,
                    current=1,
                    total=1,
                    message=f"Compare reused existing report: {served.report_path.name}",
                    stage="Compare",
                )
                return served
            from_sidecars = True
            notify(
                on_status,
                on_progress,
                current=0,
                total=1,
                message="Compare sidecars current; reflagging without re-reading",
                stage="Compare",
            )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    report_root = ensure_corpus_dir(reports_dir(Path(settings.lance_dir), corpus_id))
    out = report_path or (report_root / f"{stamp}-reader-diff.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    structure_root(settings).mkdir(parents=True, exist_ok=True)
    ensure_corpus_dir(
        Path(settings.lance_dir) / "corpora" / corpus_id / "compare_cache"
    )

    header = {
        "kind": "report",
        "schema_version": REPORT_SCHEMA_VERSION,
        "ts": datetime.now(timezone.utc).isoformat(),
        "root": str(Path(settings.raw_docs_dir).resolve()),
        "files": len(pdfs),
        "readers_raw": readers_raw,
        "readers_disable": disable_raw,
        "timeout_s": timeout_s,
        "from_sidecars": from_sidecars,
        "force": force,
        "compare_rule": "stripped_words",
        "agree_prefer": PDF_READER_PREFERENCE[0],
        "allow_external_calls": settings.allow_external_calls,
        "air_gap": (not settings.allow_external_calls),
        "license_notes": READER_LICENSE_NOTES,
        "skipped_readers": skipped,
        "hot_pages": [{"file": name, "page": page} for name, page in hot_pages],
        "llm_shortlist": False,
        "llm_model": "",
    }

    rows = ReportRows(header)
    flagged_files = 0
    flagged_pages = 0
    agreed_files = 0
    active_reader = None
    step = 0
    total_steps = max(len(pdfs) * max(len(enabled), 1), 1)

    with ExitStack() as spool:
        spool.callback(rows.close)
        with ExitStack() as cleanup:
            for index, path in enumerate(pdfs, 1):
                source = normalize_source(path)
                runs: list[ReaderRun] = []
                if from_sidecars:
                    reader_ids = [reader.id for reader in enabled]
                    if not reader_ids:
                        # Fall back to any PDF reader that already wrote a sidecar.
                        reader_ids = [
                            reader.id
                            for reader in list_readers()
                            if ".pdf" in reader.extensions
                            and sidecar_path(settings, reader.id, source).is_file()
                        ]
                    for reader_id in reader_ids:
                        step += 1
                        notify(
                            on_status,
                            on_progress,
                            current=step,
                            total=total_steps,
                            message=f"Reflag {index} of {len(pdfs)}: {path.name} [{reader_id}]",
                            stage="Compare",
                        )
                        run = _load_sidecar_run(settings, reader_id, source)
                        runs.append(run)
                        rows._append(_metrics_row(source, run))
                else:
                    sha256, mtime, size = fingerprints[source]
                    for reader in enabled:
                        step += 1
                        if not force and sidecar_is_current(
                            settings, reader.id, source, path, sha256=sha256
                        ):
                            notify(
                                on_status,
                                on_progress,
                                current=step,
                                total=total_steps,
                                message=f"Reuse {index} of {len(pdfs)}: {path.name} [{reader.id}]",
                                stage="Compare",
                            )
                            run = _load_sidecar_run(settings, reader.id, source)
                            runs.append(run)
                            rows._append(_metrics_row(source, run))
                            continue
                        if not runs_in_worker(reader, timeout_s) and active_reader is not reader:
                            cleanup.close()
                            cleanup.callback(_unload, reader)
                            active_reader = reader
                        notify(
                            on_status,
                            on_progress,
                            current=step,
                            total=total_steps,
                            message=f"Compare {index} of {len(pdfs)}: {path.name} [{reader.id}]",
                            stage="Compare",
                        )
                        started = time.perf_counter()
                        run = ReaderRun(reader_id=reader.id, state="active")
                        try:
                            doc = read_with_timeout(
                                reader,
                                path,
                                timeout_s,
                                allow_external_calls=settings.allow_external_calls,
                            )
                            run.doc = doc
                            dest = sidecar_path(settings, reader.id, source)
                            _write_shadow_sidecar(
                                dest,
                                doc,
                                sha256=sha256,
                                mtime=mtime,
                                size=size,
                                settings=settings,
                            )
                            run.sidecar = str(dest)
                        except ReaderTimeout as exc:
                            run.error = f"timeout: {exc}"
                            run.state = "timeout"
                        except Exception as exc:
                            run.error = str(exc)
                            run.state = "error"
                        run.wall_s = time.perf_counter() - started
                        runs.append(run)
                        rows._append(_metrics_row(source, run))

                file_rows, file_n, page_n = _flag_runs(
                    source, runs, settings=settings, hot_pages=hot_pages
                )
                rows._extend(file_rows)
                flagged_files += file_n
                flagged_pages += page_n
                if file_n == 0:
                    agreed_files += 1

        cleanup.close()
        header["agreed_files"] = agreed_files
        header["flagged_files"] = flagged_files
        header["flagged_pages"] = flagged_pages
        rows._seal()
        with out.open("wb") as fh:
            fh.write(_encode_row(header))
            rows._copy_body(fh)
        chmod_owner_only(out)

        if llm:
            from grain.readers.shortlist import shortlist_readers, stamp_compare_report

            shortlist = shortlist_readers(
                settings,
                list(rows),  # The shortlist rescans rows for every flag.
                report_path=out,
                client=llm_client,
                complete_fn=llm_complete,
                probe_fn=llm_probe,
                on_status=on_status,
                on_progress=on_progress,
            )
            stamp_compare_report(out, shortlist)
            from grain.readers.shortlist import shortlist_ran

            header["llm_shortlist"] = shortlist_ran(shortlist)
            header["llm_model"] = shortlist.llm_model
            header["llm_ok"] = shortlist.llm_ok
            header["llm_error"] = shortlist.error
            header["llm_suggested"] = shortlist.suggested
            header["llm_pending"] = shortlist.pending_llm
            header["llm_failed"] = shortlist.failed

        if report_path is None:
            prune_old_diff_reports(out.parent, out)

        spool.pop_all()
        return CompareResult(
            report_path=out,
            structure_dir=structure_root(settings),
            files=len(pdfs),
            flagged_files=flagged_files,
            flagged_pages=flagged_pages,
            rows=rows,
        )
