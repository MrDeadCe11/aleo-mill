"""Sequential PDF reader compare: Mill sidecars + diff flags.

One file at a time. One reader fully done before the next starts.
Does not write the live index.
"""

from __future__ import annotations

import hashlib
import json
import re
import signal
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from grain.ingest import corpus_files
from grain.readers import (
    MillDocument,
    configured_allow_disable,
    enabled_readers_for_path,
    list_readers,
    reader_state,
)
from grain.readers.codec import document_to_dict
from grain.spans import normalize_source
from mill.config import Settings
from mill.runs import RUNS_DIR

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
DEFAULT_TIMEOUT_S = 0

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_MD_CHROME_RE = re.compile(r"[|\-]+")
_WS_RE = re.compile(r"\s+")

HOT_PAGES: tuple[tuple[str, int], ...] = (
    ("niosh-87-113-confined-spaces.pdf", 5),
)

READER_LICENSE_NOTES: dict[str, str] = {
    "docling": "MIT",
    "unstructured": "Apache-2.0",
    "marker": "code Apache-2.0; weights RAIL revenue threshold",
    "mineru": "Apache-2.0 plus conditions",
    "pymupdf4llm": "AGPL-3.0 or Artifex commercial",
    "pypdf": "BSD-style (pypdf)",
}


class ReaderTimeout(TimeoutError):
    """Reader exceeded READER_TIMEOUT_S."""


@dataclass
class ReaderRun:
    reader_id: str
    state: str
    doc: MillDocument | None = None
    error: str = ""
    wall_s: float = 0.0
    sidecar: str = ""


@dataclass
class CompareResult:
    report_path: Path
    structure_dir: Path
    files: int = 0
    flagged_files: int = 0
    flagged_pages: int = 0
    rows: list[dict[str, Any]] = field(default_factory=list)


def structure_root(settings: Settings) -> Path:
    return Path(settings.lance_dir) / "structure"


def sidecar_path(settings: Settings, reader_id: str, source: str) -> Path:
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    stem = Path(source).stem[:48] or "doc"
    return structure_root(settings) / reader_id / f"{stem}-{digest}.json"


def latest_diff_report(directory: Path | None = None) -> Path | None:
    root = directory or RUNS_DIR
    if not root.is_dir():
        return None
    found = sorted(root.glob("*-reader-diff.jsonl"))
    return found[-1] if found else None


def load_diff_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # JSONL records end at \n. str.splitlines() also breaks on U+0085 NEL,
    # which PDF extracts can leave inside sample strings.
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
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


def _timeout_handler(signum: int, frame: object) -> None:
    raise ReaderTimeout("reader timed out")


def _read_with_timeout(reader, path: Path, timeout_s: int) -> MillDocument:
    if (
        timeout_s <= 0
        or not hasattr(signal, "SIGALRM")
        or threading.current_thread() is not threading.main_thread()
    ):
        doc = reader.read(path)
        return doc
    previous = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(int(timeout_s))
    try:
        return reader.read(path)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _unload(reader) -> None:
    unload = getattr(reader, "unload", None)
    if callable(unload):
        unload()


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


def _normalized_len(text: str) -> int:
    """Measure content length without markdown table padding or HTML comments."""
    cleaned = _HTML_COMMENT_RE.sub(" ", text)
    cleaned = _MD_CHROME_RE.sub(" ", cleaned)
    return len(_WS_RE.sub(" ", cleaned).strip())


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
    left_chars = _normalized_len(" ".join(item.text for item in left.doc.items))
    right_chars = _normalized_len(" ".join(item.text for item in right.doc.items))
    if _char_delta_flag(
        left_chars, right_chars, abs_min=FILE_CHAR_DELTA_ABS, ratio=FILE_CHAR_DELTA_RATIO
    ):
        reasons.append("char_delta")
    if _has_structure(left.doc) and _has_structure(right.doc):
        if _structure_delta_flag(
            _structure_counts(left.doc), _structure_counts(right.doc)
        ):
            reasons.append("structure_count")
    return reasons


def _page_reasons(
    left_items: Sequence,
    right_items: Sequence,
    *,
    left_structured: bool = True,
    right_structured: bool = True,
) -> list[str]:
    reasons: list[str] = []
    left_len = _normalized_len(_page_text(left_items))
    right_len = _normalized_len(_page_text(right_items))
    if bool(left_len) != bool(right_len) and max(left_len, right_len) >= PAGE_EMPTY_MIN_CHARS:
        reasons.append("empty_page")
    if _char_delta_flag(
        left_len,
        right_len,
        abs_min=PAGE_CHAR_DELTA_ABS,
        ratio=PAGE_CHAR_DELTA_RATIO,
    ):
        reasons.append("char_delta")
    if left_structured and right_structured and left_len and right_len:
        left_kinds = {item.kind for item in left_items}
        right_kinds = {item.kind for item in right_items}
        left_heads = sum(1 for item in left_items if item.kind == "heading")
        right_heads = sum(1 for item in right_items if item.kind == "heading")
        table_mismatch = ("table" in left_kinds) != ("table" in right_kinds)
        heading_mismatch = ((left_heads == 0) != (right_heads == 0)) and max(
            left_heads, right_heads
        ) >= 2
        if table_mismatch or heading_mismatch:
            reasons.append("role_heading")
    return reasons


def _is_hot_page(source: str, page: int) -> bool:
    name = Path(source).name
    return any(name == hot_name and page == hot_page for hot_name, hot_page in HOT_PAGES)


def _samples_for_file(runs: Sequence[ReaderRun]) -> dict[str, str]:
    samples: dict[str, str] = {}
    for run in runs:
        if run.doc is None:
            samples[run.reader_id] = run.error or "(no output)"
            continue
        text = "\n\n".join(item.text for item in run.doc.items if item.text.strip())
        samples[run.reader_id] = _clip(text)
    return samples


def _samples_for_page(runs: Sequence[ReaderRun], page: int) -> dict[str, str]:
    samples: dict[str, str] = {}
    for run in runs:
        if run.doc is None:
            samples[run.reader_id] = run.error or "(no output)"
            continue
        samples[run.reader_id] = _clip(_page_text(_page_map(run.doc).get(page, [])))
    return samples


def _pdf_paths(settings: Settings, paths: Sequence[str | Path] | None) -> list[Path]:
    files = corpus_files(settings.raw_docs_dir, paths)
    return [path for path in files if path.suffix.lower() == ".pdf"]


def compare_readers(
    settings: Settings,
    *,
    readers_raw: str | None = None,
    disable_raw: str | None = None,
    paths: Sequence[str | Path] | None = None,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    report_path: Path | None = None,
    on_status: Callable[[str], None] | None = None,
) -> CompareResult:
    """Run enabled PDF readers sequentially and write sidecars + a diff report."""
    readers_raw = (
        readers_raw if readers_raw is not None else ",".join(settings.readers)
    )
    disable_raw = (
        disable_raw if disable_raw is not None else ",".join(settings.readers_disable)
    )
    pdfs = _pdf_paths(settings, paths)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = report_path or (RUNS_DIR / f"{stamp}-reader-diff.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    structure_root(settings).mkdir(parents=True, exist_ok=True)

    allow, disabled = configured_allow_disable(readers_raw, disable_raw)
    allow_set = set(allow) if allow is not None else None
    skipped = []
    for reader in list_readers():
        if ".pdf" not in reader.extensions:
            continue
        state = reader_state(reader, disabled=set(disabled), allow=allow_set)
        if state != "active":
            skipped.append({"reader_id": reader.id, "state": state})

    header = {
        "kind": "report",
        "ts": datetime.now(timezone.utc).isoformat(),
        "files": len(pdfs),
        "readers_raw": readers_raw,
        "readers_disable": disable_raw,
        "timeout_s": timeout_s,
        "allow_external_calls": settings.allow_external_calls,
        "air_gap": (not settings.allow_external_calls),
        "license_notes": READER_LICENSE_NOTES,
        "skipped_readers": skipped,
        "hot_pages": [{"file": name, "page": page} for name, page in HOT_PAGES],
    }

    rows: list[dict[str, Any]] = [header]
    flagged_files = 0
    flagged_pages = 0
    active_reader = None

    for index, path in enumerate(pdfs, 1):
        source = normalize_source(path)
        enabled = list(
            enabled_readers_for_path(
                path, readers_raw=readers_raw, disable_raw=disable_raw
            )
        )
        runs: list[ReaderRun] = []
        for reader in enabled:
            if active_reader is not None and active_reader is not reader:
                _unload(active_reader)
            active_reader = reader
            if on_status is not None:
                on_status(
                    f"Compare {index} of {len(pdfs)}: {path.name} [{reader.id}]"
                )
            started = time.perf_counter()
            run = ReaderRun(reader_id=reader.id, state="active")
            try:
                doc = _read_with_timeout(reader, path, timeout_s)
                run.doc = doc
                dest = sidecar_path(settings, reader.id, source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(
                    json.dumps(document_to_dict(doc), ensure_ascii=False, indent=2)
                    + "\n",
                    encoding="utf-8",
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
            rows.append(_metrics_row(source, run))

        successes = [run for run in runs if run.doc is not None]
        file_reasons: list[str] = []
        if any(run.error for run in runs):
            file_reasons.append("reader_error")
        if any(run.state == "timeout" for run in runs):
            file_reasons.append("timeout")
        for i, left in enumerate(successes):
            for right in successes[i + 1 :]:
                for reason in _pair_file_reasons(left, right):
                    if reason not in file_reasons:
                        file_reasons.append(reason)
        notes = []
        if not settings.allow_external_calls:
            notes.append("air_gap")
        for run in runs:
            license_note = READER_LICENSE_NOTES.get(run.reader_id)
            if license_note:
                notes.append(f"{run.reader_id}:{license_note}")
        if file_reasons:
            flagged_files += 1
            rows.append(
                {
                    "kind": "file_flag",
                    "source": source,
                    "reasons": file_reasons,
                    "notes": notes,
                    "readers": [run.reader_id for run in runs],
                    "samples": _samples_for_file(runs),
                }
            )

        pages: set[int] = set()
        for run in successes:
            pages.update(_page_map(run.doc).keys())  # type: ignore[union-attr]
        name = Path(source).name
        for hot_name, hot_page in HOT_PAGES:
            if name == hot_name:
                pages.add(hot_page)
        structured = {
            run.reader_id: _has_structure(run.doc)
            for run in successes
            if run.doc is not None
        }
        for page in sorted(pages):
            reasons: list[str] = []
            page_runs = []
            for run in successes:
                items = _page_map(run.doc).get(page, [])  # type: ignore[union-attr]
                page_runs.append((run, items))
            for i, (left_run, left_items) in enumerate(page_runs):
                for right_run, right_items in page_runs[i + 1 :]:
                    for reason in _page_reasons(
                        left_items,
                        right_items,
                        left_structured=structured.get(left_run.reader_id, False),
                        right_structured=structured.get(right_run.reader_id, False),
                    ):
                        if reason not in reasons:
                            reasons.append(reason)
            if _is_hot_page(source, page) and "hot_page" not in reasons:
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
                    "samples": _samples_for_page(runs, page),
                }
            )

    if active_reader is not None:
        _unload(active_reader)

    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    return CompareResult(
        report_path=out,
        structure_dir=structure_root(settings),
        files=len(pdfs),
        flagged_files=flagged_files,
        flagged_pages=flagged_pages,
        rows=rows,
    )
