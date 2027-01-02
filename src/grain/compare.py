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
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from weakref import finalize

from grain.ingest import corpus_files, file_fingerprint
from grain.store.corpus import configured_roots
from grain.readers import (
    MillDocument,
    configured_allow_disable,
    current_pdf_reader_preference,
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
_IDENTIFIER_RE = re.compile(
    r"\b(?:"
    r"\d{4}-\d{2}-\d{2}"
    r"|\d{1,3}(?:,\d{3})+(?:\.\d+)?"
    r"|\d+\.\d+"
    r"|\d+"
    r"|[A-Za-z]{1,8}-?\d{2,}[A-Za-z0-9-]*"
    r")\b"
)
_PAGE_NUMBER_RE = re.compile(r"^\d{1,3}$")
_SCAN_CACHE: OrderedDict[tuple[str, int, int], bool] = OrderedDict()
_SCAN_CACHE_MAX = 256
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}")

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
    from grain.readers.optional import reader_settings_scope

    with reader_settings_scope(settings):
        return _document_from_bakeoff_shadows(
            settings,
            source,
            readers_raw=readers_raw,
            disable_raw=disable_raw,
            prefer=prefer,
            page_prefers=page_prefers,
        )


def _document_from_bakeoff_shadows(
    settings: Settings,
    source: str,
    *,
    readers_raw: str | None = None,
    disable_raw: str | None = None,
    prefer: str | None = None,
    page_prefers: dict[int, str] | None = None,
) -> MillDocument | None:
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

    if not prefer_id:
        winner = _failsafe_clear_peer(winner, docs_by_reader)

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

    if not prefer_id and not page_pref_map:
        winner = _splice_clear_empty_pages(winner, docs_by_reader)
        winner = _splice_clear_dropped_tables(winner, docs_by_reader)

    fallback_from = winner.fallback_from or (
        preferred if winner.reader_id != preferred else ""
    )
    return replace(
        winner,
        fallback_from=fallback_from,
        readers_ran=tuple(docs_by_reader),
    )


def _failsafe_clear_peer(
    winner: MillDocument, docs_by_reader: dict[str, MillDocument]
) -> MillDocument:
    """Replace the winner only when peers agree and the winner clearly dropped text."""
    peers = [
        doc
        for rid, doc in docs_by_reader.items()
        if rid != winner.reader_id and doc.items
    ]
    if len(peers) < 2:
        return winner
    winner_words = compare_words(_doc_text(winner))
    peer_words = [compare_words(_doc_text(doc)) for doc in peers]
    if any(
        word_jaccard(peer_words[0], other) < WORD_JACCARD_MIN for other in peer_words[1:]
    ):
        return winner
    agreed = peer_words[0]
    if not agreed:
        return winner
    dropped_text = (
        len(winner_words) + PAGE_TOKEN_DELTA_ABS < len(agreed)
        and word_jaccard(winner_words, agreed) < WORD_JACCARD_MIN
    )
    winner_tables = _table_items(winner.items)
    peer_tables = [_table_items(doc.items) for doc in peers]
    dropped_tables = (not winner_tables) and all(peer_tables) and all(
        compare_words(" ".join(item.text for item in tables))
        and not set(compare_words(" ".join(item.text for item in tables))).issubset(
            set(winner_words)
        )
        for tables in peer_tables
    )
    if not dropped_text and not dropped_tables:
        return winner
    return replace(peers[0], fallback_from=winner.reader_id)


def _splice_clear_dropped_tables(
    winner: MillDocument, docs_by_reader: dict[str, MillDocument]
) -> MillDocument:
    """Fill pages whose tables the winner dropped when peers agree on those tables."""
    winner_pages = _page_map(winner)
    peer_maps = {
        rid: _page_map(doc) for rid, doc in docs_by_reader.items() if rid != winner.reader_id
    }
    pages = set(winner_pages)
    for mapped in peer_maps.values():
        pages.update(mapped)
    merged = list(winner.items)
    changed = False
    donor_id = ""
    for page in sorted(pages):
        winner_items = winner_pages.get(page, [])
        if _table_items(winner_items):
            continue
        donor: list | None = None
        page_donor_id = ""
        peer_table_words: list[list[str]] = []
        missing_table = False
        for rid, mapped in peer_maps.items():
            items = mapped.get(page, [])
            tables = _table_items(items)
            if not tables:
                missing_table = True
                continue
            words = compare_words(" ".join(item.text for item in tables))
            if not words:
                missing_table = True
                continue
            peer_table_words.append(words)
            if donor is None:
                donor = items
                page_donor_id = rid
        if missing_table or donor is None or len(peer_table_words) < 2:
            continue
        if any(
            word_jaccard(peer_table_words[0], other) < WORD_JACCARD_MIN
            for other in peer_table_words[1:]
        ):
            continue
        winner_words = set(compare_words(_page_text(winner_items)))
        if set(peer_table_words[0]).issubset(winner_words):
            continue
        before = [it for it in merged if it.locator < page]
        after = [it for it in merged if it.locator > page]
        merged = before + list(donor) + after
        changed = True
        if not donor_id:
            donor_id = page_donor_id
    if not changed:
        return winner
    return replace(
        winner,
        items=tuple(merged),
        fallback_from=winner.fallback_from or donor_id,
    )


def _splice_clear_empty_pages(
    winner: MillDocument, docs_by_reader: dict[str, MillDocument]
) -> MillDocument:
    """Fill empty winner pages from a peer when the other peers agree."""
    winner_pages = _page_map(winner)
    pages = set(winner_pages)
    peer_maps = {
        rid: _page_map(doc) for rid, doc in docs_by_reader.items() if rid != winner.reader_id
    }
    for mapped in peer_maps.values():
        pages.update(mapped)
    merged = list(winner.items)
    changed = False
    donor_id = ""
    for page in sorted(pages):
        winner_words = compare_words(_page_text(winner_pages.get(page, [])))
        if winner_words:
            continue
        peer_texts = []
        donor: list | None = None
        page_donor_id = ""
        empty_peer = False
        for rid, mapped in peer_maps.items():
            items = mapped.get(page, [])
            words = compare_words(_page_text(items))
            if len(words) < PAGE_EMPTY_MIN_WORDS:
                empty_peer = True
                continue
            peer_texts.append(words)
            if donor is None:
                donor = items
                page_donor_id = rid
        if empty_peer or donor is None or len(peer_texts) < 2:
            continue
        if any(word_jaccard(peer_texts[0], other) < WORD_JACCARD_MIN for other in peer_texts[1:]):
            continue
        before = [it for it in merged if it.locator < page]
        after = [it for it in merged if it.locator > page]
        merged = before + list(donor) + after
        changed = True
        if not donor_id:
            donor_id = page_donor_id
    if not changed:
        return winner
    return replace(
        winner,
        items=tuple(merged),
        fallback_from=winner.fallback_from or donor_id,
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
    left_text = _page_text(left_items)
    right_text = _page_text(right_items)
    page = 0
    for item in (*left_items, *right_items):
        locator = getattr(item, "locator", None)
        if locator is not None:
            page = int(locator)
            break
    ignore = {str(page)} if page else None
    for reason in _numeric_drop_reasons(left_text, right_text, ignore=ignore):
        if reason not in reasons:
            reasons.append(reason)
    for reason in _table_compare_reasons(left_items, right_items):
        if reason not in reasons:
            reasons.append(reason)
    for reason in _corruption_reasons(left_text, right_text):
        if reason not in reasons:
            reasons.append(reason)
    for reason in _corruption_reasons(right_text, left_text):
        if reason not in reasons:
            reasons.append(reason)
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
    from grain.ingest import _accept_corpus_path

    roots = configured_roots(settings)
    files: list[Path] = []
    if not paths:
        for root in roots.values():
            try:
                files.extend(corpus_files(root, strict=True))
            except OSError:
                continue
        return sorted({path for path in files if path.suffix.lower() == ".pdf"})
    for raw in paths:
        path = Path(raw)
        candidates = [path] if path.is_absolute() else [path]
        if not path.is_absolute():
            candidates.extend(Path(root) / path for root in roots.values())
        match = next((candidate for candidate in candidates if candidate.is_file()), None)
        if match is None:
            raise FileNotFoundError(raw)
        accepted = None
        for root in roots.values():
            accepted = _accept_corpus_path(match, Path(root))
            if accepted is not None:
                break
        if accepted is None:
            raise FileNotFoundError(
                f"refusing path outside corpus or locked/hidden: {raw}"
            )
        files.append(accepted)
    return [path for path in files if path.suffix.lower() == ".pdf"]


def _agree_prefer_id(runs: Sequence[ReaderRun]) -> str:
    """Default reader when stripped words agree: first PDF_READER_PREFERENCE success."""
    ok_ids = [run.reader_id for run in runs if run.doc is not None and not run.error]
    ok = set(ok_ids)
    for reader_id in current_pdf_reader_preference():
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
        or bool(header.get("compare_all_readers"))
        != (False if settings is None else _compare_all_readers(settings))
        or tuple(header.get("table_capable_readers") or ())
        != (
            ()
            if settings is None
            else tuple(getattr(settings, "table_capable_readers", ()) or ())
        )
        or tuple(header.get("pdf_reader_preference") or ())
        != (
            ()
            if settings is None
            else current_pdf_reader_preference()
        )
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


def _standalone_page_numbers(text: str) -> set[str]:
    found: set[str] = set()
    for line in (text or "").splitlines():
        stripped = line.strip()
        if _PAGE_NUMBER_RE.fullmatch(stripped):
            found.add(stripped)
    return found


def identifier_tokens(text: str, *, ignore: set[str] | None = None) -> list[str]:
    """Numeric values, dates, and identifier-like codes."""
    skip = set(ignore or ())
    skip.update(_standalone_page_numbers(text))
    tokens: list[str] = []
    for raw in _IDENTIFIER_RE.findall(text or ""):
        tok = raw.casefold()
        if "," in tok and tok.replace(",", "").replace(".", "").isdigit():
            tok = tok.replace(",", "")
        if tok in skip:
            continue
        tokens.append(tok)
    return tokens


def parse_table_rows(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in (text or "").splitlines():
        if "|" not in line or _TABLE_SEP_RE.match(line):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells:
            rows.append(cells)
    return rows


def _table_items(items: Sequence) -> list:
    return [item for item in items if getattr(item, "kind", "") == "table"]


def _table_shape(rows: Sequence[Sequence[str]]) -> tuple[int, int]:
    cols = max((len(row) for row in rows), default=0)
    return len(rows), cols


def _table_cells(rows: Sequence[Sequence[str]]) -> list[str]:
    return [cell for row in rows for cell in row]


def _garbled_ratio(text: str) -> float:
    body = text or ""
    if not body:
        return 0.0
    bad = sum(
        1
        for ch in body
        if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\t\r")
    )
    return bad / len(body)


def _compare_all_readers(settings: Settings) -> bool:
    return bool(getattr(settings, "compare_all_readers", False))


def initial_compare_readers(
    enabled: Sequence, settings: Settings
) -> list:
    """Primary reader plus a fast check, unless every enabled reader is requested."""
    readers = list(enabled)
    if not readers or _compare_all_readers(settings):
        return readers
    primary = readers[0]
    chosen = [primary]
    pypdf = next((reader for reader in readers if reader.id == "pypdf"), None)
    if pypdf is not None and pypdf.id != primary.id:
        chosen.append(pypdf)
    elif len(readers) > 1:
        chosen.append(readers[1])
    return chosen


def _table_capable_ids(settings: Settings) -> frozenset[str]:
    ids = getattr(settings, "table_capable_readers", ()) or ()
    return frozenset(str(item).strip().lower() for item in ids if str(item).strip())


def escalation_reader(
    enabled: Sequence, already: Sequence[str], settings: Settings
):
    """Next unused table-capable reader, else the next unused enabled reader."""
    ran = set(already)
    capable = _table_capable_ids(settings)
    for reader in enabled:
        if reader.id in capable and reader.id not in ran:
            return reader
    for reader in enabled:
        if reader.id not in ran:
            return reader
    return None


def pdf_has_scan(path: Path) -> bool:
    """True when a PDF page has images and thin or missing native text."""
    try:
        stat = path.stat()
        key = (str(path), int(stat.st_mtime_ns), int(stat.st_size))
    except OSError:
        return False
    cached = _SCAN_CACHE.get(key)
    if cached is not None:
        _SCAN_CACHE.move_to_end(key)
        return cached
    result = _pdf_has_scan_uncached(path)
    _SCAN_CACHE[key] = result
    while len(_SCAN_CACHE) > _SCAN_CACHE_MAX:
        _SCAN_CACHE.popitem(last=False)
    return result


def _pdf_has_scan_uncached(path: Path) -> bool:
    try:
        from pypdf import PdfReader

        from grain.readers.builtin.pypdf import page_image_count, page_needs_ocr
    except ImportError:
        return False
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 1024))
            tail = fh.read()
    except OSError:
        return False
    if b"%%EOF" not in tail:
        return False
    try:
        reader = PdfReader(str(path))
        for page in reader.pages:
            text = page.extract_text() or ""
            if page_image_count(page) > 0 and page_needs_ocr(page, text):
                return True
    except Exception:
        return False
    return False


_ESCALATE_PAGE_REASONS = frozenset(
    {
        "empty_page",
        "word_delta",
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


def runs_need_escalation(
    runs: Sequence[ReaderRun], path: Path | None = None
) -> bool:
    successes = [run for run in runs if run.doc is not None]
    if any(run.error or run.state == "timeout" for run in runs):
        return True
    if path is not None and pdf_has_scan(path):
        return True
    if any(_table_items(run.doc.items) for run in successes if run.doc is not None):
        return True
    if any(
        run.doc is not None and not compare_words(_doc_text(run.doc))
        for run in successes
    ):
        return True
    for i, left in enumerate(successes):
        if left.doc is None:
            continue
        left_words = compare_words(_doc_text(left.doc))
        left_ids = set(identifier_tokens(_doc_text(left.doc)))
        for right in successes[i + 1 :]:
            if right.doc is None:
                continue
            right_words = compare_words(_doc_text(right.doc))
            if _word_lists_disagree(
                left_words,
                right_words,
                abs_min=FILE_TOKEN_DELTA_ABS,
                ratio=FILE_TOKEN_DELTA_RATIO,
            ):
                return True
            right_ids = set(identifier_tokens(_doc_text(right.doc)))
            if left_ids != right_ids:
                return True
    page_maps = {
        run.reader_id: _page_map(run.doc)
        for run in successes
        if run.doc is not None
    }
    pages: set[int] = set()
    for mapped in page_maps.values():
        pages.update(mapped)
    structured = {
        run.reader_id: _has_structure(run.doc)
        for run in successes
        if run.doc is not None
    }
    for page in pages:
        page_runs = [
            (run, page_maps.get(run.reader_id, {}).get(page, []))
            for run in successes
        ]
        for i, (left_run, left_items) in enumerate(page_runs):
            for right_run, right_items in page_runs[i + 1 :]:
                reasons = _page_reasons(
                    left_items,
                    right_items,
                    left_structured=structured.get(left_run.reader_id, False),
                    right_structured=structured.get(right_run.reader_id, False),
                )
                if _ESCALATE_PAGE_REASONS.intersection(reasons):
                    return True
                left_text = _page_text(left_items)
                right_text = _page_text(right_items)
                if _garbled_ratio(left_text) >= 0.05 or _garbled_ratio(right_text) >= 0.05:
                    return True
    return False


def next_compare_reader(
    settings: Settings,
    enabled: Sequence,
    runs: Sequence[ReaderRun],
    path: Path,
):
    """One unused table-capable reader after the initial pair, unless that reader failed."""
    if _compare_all_readers(settings):
        return None
    initial_ids = {reader.id for reader in initial_compare_readers(enabled, settings)}
    ran = [run.reader_id for run in runs]
    escalated = [run for run in runs if run.reader_id not in initial_ids]
    if any(run.doc is not None and not run.error for run in escalated):
        return None
    if not escalated and not runs_need_escalation(runs, path):
        return None
    if escalated and not any(run.error or run.state == "timeout" for run in escalated):
        return None
    return escalation_reader(enabled, ran, settings)


def _numeric_drop_reasons(
    left_text: str, right_text: str, *, ignore: set[str] | None = None
) -> list[str]:
    left_ids = set(identifier_tokens(left_text, ignore=ignore))
    right_ids = set(identifier_tokens(right_text, ignore=ignore))
    if left_ids != right_ids:
        return ["numeric_drop"]
    return []


def _structured_items(items: Sequence) -> bool:
    return any(
        getattr(item, "kind", "") != "paragraph" or bool(getattr(item, "headings", ()))
        for item in items
    )


def _norm_table_cell(cell: str) -> str:
    return _WS_RE.sub(" ", (cell or "").strip()).casefold()


def _table_dup_mismatch(left_cells: Sequence[str], right_cells: Sequence[str]) -> bool:
    def _dup_ratio(cells: Sequence[str]) -> float:
        filled = [cell for cell in cells if cell]
        if len(filled) < 4:
            return 0.0
        top = max(filled.count(cell) for cell in set(filled))
        return top / len(filled)

    def _max_dup(cells: Sequence[str]) -> int:
        filled = [cell for cell in cells if cell]
        if not filled:
            return 0
        return max(filled.count(cell) for cell in set(filled))

    return abs(_dup_ratio(left_cells) - _dup_ratio(right_cells)) >= 0.34 or abs(
        _max_dup(left_cells) - _max_dup(right_cells)
    ) >= 2


def _table_compare_reasons(left_items: Sequence, right_items: Sequence) -> list[str]:
    reasons: list[str] = []
    left_tables = _table_items(left_items)
    right_tables = _table_items(right_items)
    if bool(left_tables) != bool(right_tables):
        structured_left = _structured_items(left_items)
        structured_right = _structured_items(right_items)
        table_words = compare_words(
            " ".join(item.text for item in (left_tables or right_tables))
        )
        other_words = set(
            compare_words(_page_text(right_items if left_tables else left_items))
        )
        dropped = bool(table_words) and not set(table_words).issubset(other_words)
        if dropped or (structured_left and structured_right):
            reasons.append("table_missing")
        return reasons
    if not left_tables:
        return reasons
    if len(left_tables) != len(right_tables):
        reasons.append("table_missing")
    left_rows = [row for item in left_tables for row in parse_table_rows(item.text)]
    right_rows = [row for item in right_tables for row in parse_table_rows(item.text)]
    if _table_shape(left_rows) != _table_shape(right_rows):
        reasons.append("table_shape")
    left_cells = [_norm_table_cell(cell) for cell in _table_cells(left_rows)]
    right_cells = [_norm_table_cell(cell) for cell in _table_cells(right_rows)]
    if left_cells != right_cells and sorted(left_cells) == sorted(right_cells):
        reasons.append("table_shift")
    left_empty = sum(1 for cell in left_cells if not cell)
    right_empty = sum(1 for cell in right_cells if not cell)
    if abs(left_empty - right_empty) >= 2:
        reasons.append("table_empty_cells")
    paired = (
        zip(left_tables, right_tables)
        if len(left_tables) == len(right_tables)
        else ()
    )
    dup = False
    for left_item, right_item in paired:
        left_table_cells = [
            _norm_table_cell(cell)
            for cell in _table_cells(parse_table_rows(left_item.text))
        ]
        right_table_cells = [
            _norm_table_cell(cell)
            for cell in _table_cells(parse_table_rows(right_item.text))
        ]
        if _table_dup_mismatch(left_table_cells, right_table_cells):
            dup = True
            break
    if dup:
        reasons.append("table_dup_cells")
    if left_cells != right_cells and "table_shift" not in reasons and "table_shape" not in reasons:
        reasons.append("table_shape")
    return reasons


def _repeat_ratio(values: Sequence[str]) -> float:
    if len(values) < 6:
        return 0.0
    top = max(values.count(item) for item in set(values))
    return top / len(values)


def _corruption_reasons(text: str, peer_text: str) -> list[str]:
    reasons: list[str] = []
    if _garbled_ratio(text) >= 0.05 and _garbled_ratio(peer_text) < 0.01:
        reasons.append("garbled")
    rows = parse_table_rows(text)
    cells = [cell for cell in _table_cells(rows) if cell]
    peer_cells = [
        cell for cell in _table_cells(parse_table_rows(peer_text)) if cell
    ]
    if _repeat_ratio(cells) >= 0.5 and _repeat_ratio(peer_cells) < 0.5:
        reasons.append("repeated_cells")
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    peer_lines = [line.strip() for line in (peer_text or "").splitlines() if line.strip()]
    if (
        _repeat_ratio(lines) >= 0.5
        and _repeat_ratio(peer_lines) < 0.5
        and "repeated_cells" not in reasons
    ):
        reasons.append("repeated_cells")
    return reasons


def needed_compare_reader_ids(
    settings: Settings,
    enabled: Sequence,
    source: str,
    path: Path,
    *,
    sha256: str | None = None,
) -> list[str]:
    """Readers whose shadows must be current before a compare report can be reused."""
    initial = initial_compare_readers(enabled, settings)
    ids = [reader.id for reader in initial]
    if _compare_all_readers(settings):
        return [reader.id for reader in enabled]
    runs: list[ReaderRun] = []
    for reader in initial:
        if not sidecar_is_current(
            settings, reader.id, source, path, sha256=sha256
        ):
            return ids
        runs.append(_load_sidecar_run(settings, reader.id, source))
    while True:
        extra = next_compare_reader(settings, enabled, runs, path)
        if extra is None:
            return ids
        ids.append(extra.id)
        if not sidecar_is_current(
            settings, extra.id, source, path, sha256=sha256
        ):
            return ids
        runs.append(_load_sidecar_run(settings, extra.id, source))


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
    successes_for_checks = [run for run in runs if run.doc is not None]
    for i, left in enumerate(successes_for_checks):
        if left.doc is None:
            continue
        for right in successes_for_checks[i + 1 :]:
            if right.doc is None:
                continue
            for reason in _numeric_drop_reasons(_doc_text(left.doc), _doc_text(right.doc)):
                if reason not in file_reasons:
                    file_reasons.append(reason)
            for reason in _table_compare_reasons(left.doc.items, right.doc.items):
                if reason not in file_reasons:
                    file_reasons.append(reason)
            for reason in _corruption_reasons(_doc_text(left.doc), _doc_text(right.doc)):
                if reason not in file_reasons:
                    file_reasons.append(reason)
            for reason in _corruption_reasons(_doc_text(right.doc), _doc_text(left.doc)):
                if reason not in file_reasons:
                    file_reasons.append(reason)
    notes = []
    if not settings.allow_external_calls:
        notes.append("air_gap")

    rows: list[dict[str, Any]] = []
    flagged_files = 0
    flagged_pages = 0
    prefer = _agree_prefer_id(runs)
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
    # Inspect pages for empty/table/identifier/corruption flags even when
    # file-level stripped words agree. word_delta stays a file-level pick.
    inspect_pages = True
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
                        if reason not in reasons and reason != "word_delta":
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
        for reason in reasons:
            if reason not in file_reasons and reason != "hot_page":
                file_reasons.append(reason)
    file_row: dict[str, Any]
    if file_reasons:
        flagged_files = 1
        file_row = {
            "kind": "file_flag",
            "source": source,
            "reasons": file_reasons,
            "notes": notes,
            "readers": [run.reader_id for run in runs],
            "samples": _samples_for_file(runs),
            "agree_prefer": "",
        }
    else:
        file_row = {
            "kind": "file_agree",
            "source": source,
            "prefer": prefer,
            "readers": [run.reader_id for run in runs],
            "notes": notes,
        }
    rows.insert(0, file_row)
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
            needed = needed_compare_reader_ids(
                settings, enabled, source, path, sha256=sha256
            )
            if not needed or any(
                not sidecar_is_current(
                    settings, reader_id, source, path, sha256=sha256
                )
                for reader_id in needed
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
        "roots": {
            root_id: str(Path(path).resolve(strict=False))
            for root_id, path in configured_roots(settings).items()
        },
        "files": len(pdfs),
        "readers_raw": readers_raw,
        "readers_disable": disable_raw,
        "timeout_s": timeout_s,
        "from_sidecars": from_sidecars,
        "force": force,
        "compare_rule": "stripped_words",
        "agree_prefer": current_pdf_reader_preference()[0],
        "allow_external_calls": settings.allow_external_calls,
        "air_gap": (not settings.allow_external_calls),
        "skipped_readers": skipped,
        "hot_pages": [{"file": name, "page": page} for name, page in hot_pages],
        "llm_shortlist": False,
        "llm_model": "",
        "compare_all_readers": _compare_all_readers(settings),
        "table_capable_readers": list(
            getattr(settings, "table_capable_readers", ()) or ()
        ),
        "pdf_reader_preference": list(current_pdf_reader_preference()),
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
                    needed = set(
                        needed_compare_reader_ids(
                            settings,
                            enabled,
                            source,
                            path,
                            sha256=fingerprints.get(source, (None,))[0],
                        )
                    )
                    reader_ids = [
                        reader.id
                        for reader in enabled
                        if reader.id in needed
                        or sidecar_path(settings, reader.id, source).is_file()
                    ]
                    if not reader_ids:
                        # Fall back to any PDF reader that already wrote a sidecar.
                        reader_ids = [
                            reader.id
                            for reader in list_readers()
                            if ".pdf" in reader.extensions
                            and sidecar_path(settings, reader.id, source).is_file()
                        ]
                    reader_ids = [
                        reader_id
                        for reader_id in reader_ids
                        if sidecar_path(settings, reader_id, source).is_file()
                    ]
                    if not reader_ids:
                        continue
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
                    pending = list(initial_compare_readers(enabled, settings))
                    seen_ids: set[str] = set()
                    while pending:
                        reader = pending.pop(0)
                        if reader.id in seen_ids:
                            continue
                        seen_ids.add(reader.id)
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
                            if not pending:
                                extra = next_compare_reader(
                                    settings, enabled, runs, path
                                )
                                if extra is not None:
                                    pending.append(extra)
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
                        if not pending:
                            extra = next_compare_reader(
                                settings, enabled, runs, path
                            )
                            if extra is not None:
                                pending.append(extra)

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

        from grain.readers.review import route_compare_flags_to_review

        route_compare_flags_to_review(settings, rows)
        spool.pop_all()
        return CompareResult(
            report_path=out,
            structure_dir=structure_root(settings),
            files=len(pdfs),
            flagged_files=flagged_files,
            flagged_pages=flagged_pages,
            rows=rows,
        )
