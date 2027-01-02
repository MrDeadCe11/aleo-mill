"""Ingest: load docs → chunk → embed → persist via SpanStore."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

from grain.embeddings import LocalEmbeddings
from grain.hygiene import (
    infer_role,
    is_hidden_or_lockfile,
    normalize_text,
    resolve_under_root,
    strip_running_headers_footers,
)
from grain.needles import load_needle_policy, needles_for_chunk_dicts
from grain.readers import (
    SUPPORTED_EXTENSIONS,
    enabled_readers_for_path,
    mill_document_to_pages,
    pages_to_document,
    read_document,
    read_epub,
    read_mill_document,
    read_pdf,
    require_reader_models,
    unload_readers,
)
from grain.readers.base import MillDocument, MillItem
from grain.readers.codec import document_from_dict
from grain.spans import normalize_source, span_id
from grain.store.corpus import (
    CorpusError,
    CorpusStore,
    SavepointError,
    StampMismatchError,
    configured_roots,
    corpus_stamp,
    path_to_source_key,
    source_key_for_path,
    source_key_to_path,
)
from grain.structure import (
    delete_sidecars_for_source,
    drop_orphan_active_sidecars,
    drop_stale_write_temps,
    drop_unreferenced_parse_cache,
    read_active_sidecar,
    sidecar_is_applied,
    stamp_sidecar_applied,
    structure_root,
    write_active_sidecar,
)
from grain.store import (
    MANIFEST_STATUS_DUPLICATE,
    MANIFEST_STATUS_FAILED,
    MANIFEST_STATUS_OK,
    MANIFEST_STATUS_SKIPPED,
    FileManifest,
    SpanStore,
    open_store,
    open_store_for_write,
)
from mill.config import Settings, parse_pdf_reader_fallback
from mill.progress import ProgressFn, notify
from mill.stamp import index_stamp_for

# Prefixes of `documents.error` that decide whether a full scan retries.
UPSERT_ERROR = "upsert:"
SIDECAR_ERROR = "sidecar:"
IO_ERROR = "io:"
SIZE_CAP_ERROR = "file too large:"
PAGE_CAP_ERROR = "too many pages:"
EXTRACT_CAP_ERROR = "extracted text too large:"


class RebuildAbortedError(RuntimeError):
    """A runtime or storage failure stopped a rebuild before publication."""


def is_transient_error(error: str) -> bool:
    """True for runtime or storage failures unrelated to document content."""
    return str(error or "").startswith((UPSERT_ERROR, SIDECAR_ERROR, IO_ERROR))


def is_kept_revision_error(error: str) -> bool:
    """True when a failed update kept the previous revision and should be retried."""
    text = str(error or "")
    return is_transient_error(text) or text.startswith((PAGE_CAP_ERROR, EXTRACT_CAP_ERROR))


def _cap_observed(error: str, prefix: str) -> int | None:
    rest = str(error or "")[len(prefix) :].strip()
    digits: list[str] = []
    for char in rest:
        if char.isdigit():
            digits.append(char)
        elif digits:
            break
    if not digits:
        return None
    return int("".join(digits))


def failed_extract_cap_retry(
    error: str, *, max_pages: int, max_extracted_bytes: int
) -> bool:
    """True when a failed extract-cap row should be read again under the current caps."""
    text = str(error or "")
    if text.startswith(PAGE_CAP_ERROR):
        observed = _cap_observed(text, PAGE_CAP_ERROR)
        return max_pages <= 0 or observed is None or observed <= max_pages
    if text.startswith(EXTRACT_CAP_ERROR):
        observed = _cap_observed(text, EXTRACT_CAP_ERROR)
        return (
            max_extracted_bytes <= 0
            or observed is None
            or observed <= max_extracted_bytes
        )
    return False


def _hygiene_for(settings):
    from grain.packs import hygiene_from_settings

    return hygiene_from_settings(settings)


def _accept_corpus_path(path: Path, raw_docs_dir: Path) -> Path | None:
    if not path.is_file():
        return None
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return None
    if is_hidden_or_lockfile(path, root=raw_docs_dir):
        return None
    return resolve_under_root(path, raw_docs_dir)


def _root_for_host(path: Path, roots: dict[str, Path]) -> Path | None:
    try:
        resolved = path.resolve()
    except OSError:
        return None
    matches: list[tuple[int, Path]] = []
    for root in roots.values():
        try:
            root_resolved = Path(root).resolve(strict=False)
            resolved.relative_to(root_resolved)
        except (OSError, ValueError):
            continue
        matches.append((len(root_resolved.parts), root_resolved))
    if not matches:
        return None
    matches.sort(reverse=True)
    return matches[0][1]


def _live_canonical(
    source: str, sha256: str, roots: dict[str, Path] | Path, review, max_bytes: int
) -> bool:
    """True when an out-of-batch source on disk still backs this content."""
    from grain.readers.review import file_review_for

    root_map = (
        roots
        if isinstance(roots, dict)
        else {"default": Path(roots)}
    )
    try:
        host = Path(source)
        root = _root_for_host(host, root_map)
        if root is None:
            return False
        path = _accept_corpus_path(host, root)
        if path is None or str(path) != source:
            return False
        decision = file_review_for(
            review, source, raw_docs_dir=root, roots=root_map
        )
        if decision is not None and decision.skip_index:
            return False
        digest, _, size = file_fingerprint(path)
    except OSError:
        return False
    return digest == sha256 and (max_bytes <= 0 or size <= max_bytes)


def corpus_files(
    raw_docs_dir: Path,
    paths: Sequence[str | Path] | None = None,
    *,
    strict: bool = False,
) -> list[Path]:
    """Every supported doc under `raw_docs_dir`, or just `paths`.

    Skips hidden paths, Office lockfiles, and symlinks that resolve outside the corpus root.
    A strict scan propagates directory errors before ingest reconciles missing files.
    """
    root = raw_docs_dir.resolve(strict=strict)
    if not paths:
        found: list[Path] = []
        if strict:
            if not root.is_dir():
                raise NotADirectoryError(root)

            def on_error(exc: OSError) -> None:
                raise exc

            def scan():
                for directory, subdirs, names in root.walk(on_error=on_error):
                    subdirs[:] = [name for name in subdirs if not name.startswith(".")]
                    yield from (directory / name for name in names)

            candidates = scan()
        else:
            candidates = raw_docs_dir.glob("**/*")
        for path in candidates:
            accepted = _accept_corpus_path(path, root)
            if accepted is not None:
                found.append(accepted)
        return sorted(set(found))
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        candidates = [path] if path.is_absolute() else [path, raw_docs_dir / path]
        match = next((candidate for candidate in candidates if candidate.is_file()), None)
        if match is None:
            raise FileNotFoundError(raw)
        accepted = _accept_corpus_path(match, root)
        if accepted is None:
            raise FileNotFoundError(f"refusing path outside corpus or locked/hidden: {raw}")
        files.append(accepted)
    return files


@dataclass(frozen=True)
class CorpusCoverage:
    corpus: list[Path]
    ingested: list[Path]
    missing: list[Path]
    extra: list[Path]
    failed: list[Path]
    duplicates: list[Path]
    skipped: list[Path] = field(default_factory=list)
    # Ingested files whose latest update failed, so an older revision is live.
    stale: list[Path] = field(default_factory=list)
    stale_errors: dict[Path, str] = field(default_factory=dict)


def corpus_coverage(
    raw_docs_dir: Path,
    *,
    store: SpanStore | None = None,
) -> CorpusCoverage:
    """Files on disk compared with the files manifest (O(files), not O(chunks))."""
    corpus = sorted(path.resolve() for path in corpus_files(raw_docs_dir))
    corpus_set = set(corpus)
    if store is None:
        return CorpusCoverage(
            corpus=corpus,
            ingested=[],
            missing=corpus,
            extra=[],
            failed=[],
            duplicates=[],
            skipped=[],
        )

    ok: set[Path] = set()
    failed: set[Path] = set()
    duplicates: set[Path] = set()
    skipped: set[Path] = set()
    stale: dict[Path, str] = {}
    known: set[Path] = set()
    for entry in store.list_manifest():
        path = Path(entry.source).resolve()
        known.add(path)
        if entry.status in {MANIFEST_STATUS_OK, MANIFEST_STATUS_DUPLICATE} and (
            is_kept_revision_error(entry.error)
        ):
            stale[path] = str(entry.error)
        if entry.status == MANIFEST_STATUS_OK:
            ok.add(path)
        elif entry.status == MANIFEST_STATUS_FAILED:
            failed.add(path)
        elif entry.status == MANIFEST_STATUS_DUPLICATE:
            duplicates.add(path)
        elif entry.status == MANIFEST_STATUS_SKIPPED:
            skipped.add(path)

    # Indexes written before the files table: fall back to span sources.
    if not known:
        known = store.list_sources()
        ok = set(known)

    covered = ok | duplicates
    stale_paths = sorted(corpus_set & stale.keys())
    return CorpusCoverage(
        corpus=corpus,
        ingested=sorted(corpus_set & covered),
        missing=sorted(corpus_set - covered - failed - skipped),
        extra=sorted(known - corpus_set),
        failed=sorted(corpus_set & failed),
        duplicates=sorted(corpus_set & duplicates),
        skipped=sorted(corpus_set & skipped),
        stale=stale_paths,
        stale_errors={path: stale[path] for path in stale_paths},
    )


def corpus_coverage_for(
    settings: Settings,
    *,
    store: SpanStore | None = None,
) -> CorpusCoverage:
    """Corpus coverage using `settings.store_backend` (or a warmed `store`)."""
    active = store if store is not None else open_store(settings)
    if isinstance(active, CorpusStore):
        active.rebind(settings)
    roots = (
        active._roots
        if isinstance(active, CorpusStore)
        else configured_roots(settings)
    )
    files: list[Path] = []
    scanned_roots: list[Path] = []
    for root in roots.values():
        try:
            files.extend(corpus_files(root, strict=True))
            scanned_roots.append(Path(root).resolve(strict=True))
        except OSError:
            continue
    corpus = sorted(set(path.resolve() for path in files))
    corpus_set = set(corpus)
    if active is None:
        return CorpusCoverage(
            corpus=corpus,
            ingested=[],
            missing=corpus,
            extra=[],
            failed=[],
            duplicates=[],
            skipped=[],
        )

    ok: set[Path] = set()
    failed: set[Path] = set()
    duplicates: set[Path] = set()
    skipped: set[Path] = set()
    stale: dict[Path, str] = {}
    known: set[Path] = set()
    for entry in active.list_manifest():
        path = Path(entry.source).resolve()
        known.add(path)
        if entry.status in {MANIFEST_STATUS_OK, MANIFEST_STATUS_DUPLICATE} and (
            is_kept_revision_error(entry.error)
        ):
            stale[path] = str(entry.error)
        if entry.status == MANIFEST_STATUS_OK:
            ok.add(path)
        elif entry.status == MANIFEST_STATUS_FAILED:
            failed.add(path)
        elif entry.status == MANIFEST_STATUS_DUPLICATE:
            duplicates.add(path)
        elif entry.status == MANIFEST_STATUS_SKIPPED:
            skipped.add(path)

    if not known:
        known = active.list_sources()
        ok = set(known)

    def _on_scanned_root(path: Path) -> bool:
        for root in scanned_roots:
            try:
                path.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    covered = ok | duplicates
    stale_paths = sorted(corpus_set & stale.keys())
    extra = sorted(
        path for path in (known - corpus_set) if _on_scanned_root(path)
    )
    return CorpusCoverage(
        corpus=corpus,
        ingested=sorted(corpus_set & covered),
        missing=sorted(corpus_set - covered - failed - skipped),
        extra=extra,
        failed=sorted(corpus_set & failed),
        duplicates=sorted(corpus_set & duplicates),
        skipped=sorted(corpus_set & skipped),
        stale=stale_paths,
        stale_errors={path: stale[path] for path in stale_paths},
    )


def format_coverage(coverage: CorpusCoverage) -> str:
    lines = [
        f"{len(coverage.ingested)} of {len(coverage.corpus)} corpus files are in the index."
    ]
    if coverage.missing:
        lines.append(f"{len(coverage.missing)} have not been ingested.")
    else:
        lines.append("Every corpus file has at least one stored chunk or duplicate marker.")
    skipped = getattr(coverage, "skipped", ())
    if skipped:
        lines.append(f"{len(skipped)} human-skipped (skip_index):")
        lines.extend(f"- {_display_path(path)}" for path in skipped[:12])
    if coverage.failed:
        lines.append(f"{len(coverage.failed)} failed:")
        lines.extend(f"- {_display_path(path)}" for path in coverage.failed[:12])
    stale = getattr(coverage, "stale", ())
    if stale:
        lines.append(
            f"{len(stale)} failed to update and kept the previous revision "
            "(the next full ingest retries):"
        )
        reasons = getattr(coverage, "stale_errors", {})
        for path in stale[:12]:
            reason = " ".join(str(reasons.get(path) or "").split())
            if len(reason) > 160:
                reason = reason[:157] + "..."
            lines.append(f"- {_display_path(path)}" + (f": {reason}" if reason else ""))
    if coverage.duplicates:
        lines.append(f"{len(coverage.duplicates)} exact duplicates of another indexed file.")
    if coverage.ingested:
        lines.append("Ingested:")
        lines.extend(f"- {_display_path(path)}" for path in coverage.ingested)
    if coverage.missing and len(coverage.missing) <= 12:
        lines.append("Not ingested:")
        lines.extend(f"- {_display_path(path)}" for path in coverage.missing)
    if coverage.extra:
        lines.append("Indexed paths no longer in the corpus:")
        lines.extend(f"- {_display_path(path)}" for path in coverage.extra)
    return "\n".join(lines)


def file_fingerprint(path: Path) -> tuple[str, float, int]:
    """Return `(sha256_hex, mtime, size)` for a corpus file."""
    resolved = path.resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as fh:
        while True:
            block = fh.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    stat = resolved.stat()
    return digest.hexdigest(), float(stat.st_mtime), int(stat.st_size)


_STRUCTURE_KINDS = frozenset({"heading", "table", "list", "figure", "footnote"})
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")


def has_usable_structure(items: Sequence[MillItem] | None) -> bool:
    """True when the reader emitted headings or typed items, not flat page text."""
    if not items:
        return False
    for item in items:
        if item.kind in _STRUCTURE_KINDS:
            return True
        if any(str(h).strip() for h in item.headings):
            return True
    return False


def _item_text(item: MillItem) -> str:
    return normalize_text(str(item.text or "")).strip()


def _strip_running_from_item(item: MillItem, noise: set[str]) -> MillItem | None:
    """Drop running-header lines from an item. None means the item was only noise."""
    if not noise:
        return item
    kept = [
        line
        for line in str(item.text or "").splitlines()
        if line.strip() and line.strip() not in noise
    ]
    body = "\n".join(kept).strip()
    if not body:
        return None
    if body == str(item.text or "").strip():
        return item
    return replace(item, text=body)


def page_structure_items(
    items: Sequence[MillItem] | None,
    page: int,
    content: str,
    stripped_running: Sequence[str] | None = None,
) -> list[MillItem]:
    """Items on `page` whose text still appears after running-header strip."""
    if not items:
        return []
    haystack = normalize_text(content)
    noise = {str(line).strip() for line in (stripped_running or ()) if str(line).strip()}
    kept: list[MillItem] = []
    for item in items:
        if int(item.locator) != int(page):
            continue
        cleaned = _strip_running_from_item(item, noise)
        if cleaned is None:
            continue
        body = _item_text(cleaned)
        if not body:
            continue
        needle = body.splitlines()[0].strip()
        if (needle and needle in haystack) or body in haystack:
            kept.append(cleaned)
    return kept


def split_text_windows(text: str, size: int, overlap: int) -> list[str]:
    """Hard-split one oversized string on newline/space, then character windows."""
    body = (text or "").strip()
    if not body:
        return []
    if size <= 0 or len(body) <= size:
        return [body]
    overlap = max(0, min(overlap, size - 1)) if size > 1 else 0
    chunks: list[str] = []
    start = 0
    n = len(body)
    while start < n:
        end = min(n, start + size)
        if end < n:
            cut = body.rfind("\n", start + 1, end)
            if cut <= start:
                cut = body.rfind(" ", start + 1, end)
            if cut > start:
                end = cut
        piece = body[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        nxt = end - overlap if overlap else end
        start = nxt if nxt > start else end
        while start < n and body[start].isspace():
            start += 1
    return chunks or [body]


def _pack_table_rows(prefix: str, rows: Sequence[str], size: int) -> list[str]:
    if not rows:
        return [prefix] if prefix else []
    chunks: list[str] = []
    current = [prefix] if prefix else []
    length = len(prefix)
    for row in rows:
        extra = len(row) + (1 if current else 0)
        if current and length + extra > size and (len(current) > (1 if prefix else 0)):
            chunks.append("\n".join(current))
            current = [prefix, row] if prefix else [row]
            length = (len(prefix) + 1 + len(row)) if prefix else len(row)
            continue
        current.append(row)
        length += extra
    if current:
        chunks.append("\n".join(current))
    return chunks


def split_table_chunks(text: str, size: int, overlap: int = 0) -> list[str]:
    """Split a table, repeating the header on each chunk when one is present."""
    body = (text or "").strip()
    if not body:
        return []
    if size <= 0 or len(body) <= size:
        return [body]
    lines = [line for line in body.splitlines() if line.strip()]
    if len(lines) >= 3 and _TABLE_SEP_RE.match(lines[1]):
        return _pack_table_rows(f"{lines[0]}\n{lines[1]}", lines[2:], size)
    if len(lines) >= 2 and "|" in lines[0]:
        return _pack_table_rows(lines[0], lines[1:], size)
    return split_text_windows(body, size, overlap)


def pack_structure_items(
    items: Sequence[MillItem],
    size: int,
    overlap: int = 0,
) -> list[tuple[str, list[str]]]:
    """Pack items on heading/item/table boundaries. Oversized items window-split."""
    packed: list[tuple[str, list[str]]] = []
    current: list[str] = []
    current_headings: tuple[str, ...] | None = None
    length = 0

    def flush() -> None:
        nonlocal current, current_headings, length
        if not current:
            return
        crumb = [str(h).strip() for h in (current_headings or ()) if str(h).strip()]
        packed.append(("\n\n".join(current), crumb))
        current = []
        current_headings = None
        length = 0

    def split_oversized(text: str, headings: tuple[str, ...], *, table: bool) -> None:
        nonlocal current, current_headings, length
        prefix = ""
        if current and current_headings == headings:
            prefix = "\n\n".join(current)
            current = []
            current_headings = None
            length = 0
        else:
            flush()
        pieces = split_table_chunks(text, size, overlap) if table else pack_blocks(
            [block.strip() for block in text.split("\n\n") if block.strip()] or [text],
            size,
            overlap,
        )
        if prefix and pieces:
            pieces = [f"{prefix}\n\n{pieces[0]}", *pieces[1:]]
        crumb = [str(h).strip() for h in headings if str(h).strip()]
        for piece in pieces:
            packed.append((piece, crumb))

    for item in items:
        text = _item_text(item)
        if not text:
            continue
        headings = tuple(str(h).strip() for h in item.headings if str(h).strip())
        if item.kind == "heading" and current:
            flush()
        if item.kind == "table" and size > 0 and len(text) > size:
            split_oversized(text, headings, table=True)
            continue
        if size > 0 and len(text) > size:
            split_oversized(text, headings, table=False)
            continue
        extra = len(text) + (2 if current else 0)
        heading_break = current_headings is not None and headings != current_headings
        if current and (heading_break or (size > 0 and length + extra > size)):
            flush()
        current.append(text)
        current_headings = headings
        length += extra
    flush()
    return packed


def pack_blocks(blocks: list[str], size: int, overlap: int) -> list[str]:
    """Join blank-line blocks up to `size` characters, repeating `overlap` at each boundary."""
    if not blocks:
        return []
    if size <= 0:
        return ["\n\n".join(blocks)]
    overlap = max(0, min(overlap, size - 1)) if size > 1 else 0
    chunks: list[str] = []
    start = 0
    while start < len(blocks):
        chosen: list[str] = []
        length = 0
        end = start
        while end < len(blocks):
            extra = len(blocks[end]) + (2 if chosen else 0)
            if chosen and length + extra > size:
                break
            chosen.append(blocks[end])
            length += extra
            end += 1
        if not chosen:
            chosen = [blocks[start]]
            end = start + 1
        joined = "\n\n".join(chosen)
        if len(chosen) == 1 and len(joined) > size:
            chunks.extend(split_text_windows(joined, size, overlap))
        else:
            chunks.append(joined)
        if end >= len(blocks):
            break
        back = end
        tail = 0
        while back > start + 1 and tail < overlap:
            back -= 1
            tail += len(blocks[back]) + 2
        start = back if back > start else start + 1
    return chunks


def headings_for_chunk(
    chunk: str,
    items: Sequence[MillItem] | None,
    page: int,
) -> list[str]:
    """Breadcrumb for a chunk from the first overlapping Mill item on `page`.

    Thin-structure items carry empty headings. Do not invent a crumb.
    """
    if not items:
        return []
    page_items = [
        item
        for item in items
        if int(item.locator) == int(page) and str(item.text or "").strip()
    ]
    if not page_items:
        return []
    haystack = normalize_text(chunk)
    for item in page_items:
        body = normalize_text(str(item.text or "")).strip()
        if not body:
            continue
        needle = body.splitlines()[0].strip()
        if (needle and needle in haystack) or body in haystack:
            return [str(h).strip() for h in item.headings if str(h).strip()]
    return []


def missing_lines(content: str, chunks: list[str]) -> list[str]:
    """Non-empty page lines that no chunk carries, allowing oversized-line splits."""
    have: set[str] = set()
    blob = " ".join(" ".join(chunk.split()) for chunk in chunks)
    for chunk in chunks:
        have.update(line.strip() for line in chunk.splitlines() if line.strip())
    missing: list[str] = []
    for line in content.splitlines():
        text = line.strip()
        if not text or text in have:
            continue
        tokens = text.split()
        blob_tokens = blob.split()
        cursor = 0
        covered = bool(tokens)
        for token in tokens:
            try:
                cursor = blob_tokens.index(token, cursor) + 1
            except ValueError:
                covered = False
                break
        if covered:
            continue
        missing.append(text)
    return missing


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(Path(__file__).resolve().parents[2]))
    except ValueError:
        return str(path)


class Ingestor:
    def __init__(
        self,
        settings: Settings,
        paths: Sequence[str | Path] | None = None,
        reader: Callable[[Path], list[dict]] = read_document,
        embeddings: LocalEmbeddings | None = None,
        store: SpanStore | None = None,
        plan=None,
    ):
        self.settings = settings
        self.hygiene = _hygiene_for(settings)
        self.paths = list(paths) if paths else []
        self.plan = plan
        self._reconcile = plan is None and not self.paths
        self.verify_hashes = False
        self.allow_mass_delete = False
        self._prune_blocked_roots: set[str] = set()
        self._mass_delete_prune: dict[str, set[str]] = {}
        self.reader = reader
        self.embeddings = (
            embeddings if embeddings is not None else LocalEmbeddings(settings)
        )
        self._store = store
        self._stamp = json.dumps(index_stamp_for(settings), sort_keys=True, default=str)
        self._needle_policy = None
        self._pending_applied_sidecars: list[Path] = []
        self._preserved_hashes: set[str] = set()

    @property
    def store(self) -> SpanStore:
        if self._store is None:
            self._store = open_store_for_write(self.settings)
        return self._store

    def chunk_page(
        self,
        page: dict,
        items: Sequence[MillItem] | None = None,
        *,
        structured: bool = False,
    ) -> list[dict] | None:
        """Pack heading/item/table bounds, or char windows. None if a line is missing."""
        content = normalize_text(str(page.get("content") or ""))
        page_number = int(page["page_number"])
        structured_items = (
            page_structure_items(
                items,
                page_number,
                content,
                stripped_running=page.get("stripped_running") or (),
            )
            if structured
            else []
        )
        packed_headings: list[list[str]] | None = None
        if structured and structured_items:
            packed = pack_structure_items(
                structured_items,
                self.settings.chunk_size,
                self.settings.chunk_overlap,
            )
            texts = [text for text, _crumb in packed]
            packed_headings = [crumb for _text, crumb in packed]
            if missing_lines(content, texts):
                packed_headings = None
                texts = []
        else:
            texts = []
        if not texts:
            blocks = [block.strip() for block in content.split("\n\n") if block.strip()]
            texts = pack_blocks(
                blocks, self.settings.chunk_size, self.settings.chunk_overlap
            )
            packed_headings = None
        missing = missing_lines(content, texts)
        if missing:
            label = _display_path(Path(page["path"]))
            print(
                f"skip {label} page {page['page_number']}: "
                f"{len(missing)} lines missing from chunks"
            )
            for line in missing[:8]:
                print(f"  {line}")
            return None
        source = normalize_source(page["path"])
        try:
            source_key = path_to_source_key(source, configured_roots(self.settings))
        except CorpusError:
            source_key = source_key_for_path(source, self.settings.raw_docs_dir)
        rows: list[dict] = []
        for ordinal, text in enumerate(texts):
            if packed_headings is not None:
                crumb = packed_headings[ordinal]
            else:
                crumb = headings_for_chunk(
                    text,
                    structured_items or items,
                    page_number,
                )
            rows.append(
                {
                    "path": source,
                    "page_number": page_number,
                    "ordinal": ordinal,
                    "chunk": text,
                    "role": infer_role(text, self.hygiene),
                    "headings": crumb,
                    "id": span_id(source_key, page_number, ordinal, text),
                }
            )
        return rows

    def upsert(self, chunks: list[dict]) -> int:
        """Refresh metadata for existing spans, embedding only new text."""
        if not chunks:
            return 0
        existing = self.store.refresh_span_metadata(chunks)
        fresh = [chunk for chunk in chunks if chunk["id"] not in existing]
        if not fresh:
            return 0
        lookup = getattr(self.store, "vectors_for_texts", None)
        reused: dict[str, list[float]] = {}
        missing = [chunk["chunk"] for chunk in fresh]
        if callable(lookup) and missing:
            reused.update(lookup(missing))
        pending = [chunk for chunk in fresh if chunk["chunk"] not in reused]
        ready = [chunk for chunk in fresh if chunk["chunk"] in reused]
        written = 0
        if ready:
            written += self.store.upsert(
                ready, [reused[chunk["chunk"]] for chunk in ready]
            )
        batch_size = max(1, int(self.settings.ingest_batch_size))
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            vectors = self.embeddings.embed_documents(
                [chunk["chunk"] for chunk in batch]
            )
            written += self.store.upsert(batch, vectors)
        return written

    def _package_document(self, doc: MillDocument) -> list[dict] | None:
        pages = strip_running_headers_footers(mill_document_to_pages(doc))
        packaged: list[dict] = []
        structured = has_usable_structure(doc.items)
        for page in pages:
            if not str(page.get("content") or "").strip():
                continue
            chunks = self.chunk_page(page, items=doc.items, structured=structured)
            if chunks is None:
                return None
            packaged.extend(chunks)
        return packaged

    def _sidecar_metadata_current(
        self,
        source: str,
        sidecar: dict,
    ) -> bool:
        """True when stored spans already match the sidecar flour."""
        try:
            doc = document_from_dict(sidecar)
        except (KeyError, TypeError, ValueError):
            return False
        if doc.source != source:
            doc = replace(doc, source=source)
        packaged = self._package_document(doc)
        if packaged is None:
            return False
        stored = self.store.spans_for_source(source)
        if len(stored) != len(packaged):
            return False
        by_id = {str(hit.get("id") or ""): hit for hit in stored}
        for chunk in packaged:
            hit = by_id.get(str(chunk["id"]))
            if hit is None or str(hit.get("text") or "") != str(chunk["chunk"]):
                return False
            meta = hit.get("metadata") or {}
            if str(meta.get("role") or "body") != str(chunk.get("role") or "body"):
                return False
            if list(hit.get("headings") or []) != list(chunk.get("headings") or []):
                return False
            if int(meta.get("page") or 0) != int(chunk["page_number"]):
                return False
            if int(meta.get("ordinal") or 0) != int(chunk["ordinal"]):
                return False
        return True

    def sync_file(self, chunks: list[dict]) -> int:
        """Drop orphaned ids for this source, then upsert only new hashed ids."""
        if not chunks:
            return 0
        source = chunks[0]["path"]
        new_ids = {chunk["id"] for chunk in chunks}
        orphans = [cid for cid in self.store.ids_for_source(source) if cid not in new_ids]
        if orphans:
            self.store.delete_ids(orphans)
        written = self.upsert(chunks)
        self._refresh_needles(chunks)
        return written

    def _needle_policy_cached(self):
        """Load discover/override policy once per ingest run."""
        if self._needle_policy is None:
            self._needle_policy = load_needle_policy(self.settings)
        return self._needle_policy

    def _refresh_needles(self, chunks: list[dict]) -> None:
        """Replace needles for this source using the same builder as `needles apply`."""
        if not chunks:
            return
        source = str(chunks[0]["path"])
        self.store.delete_needles_for_source(source)
        self.store.upsert_needles(
            needles_for_chunk_dicts(
                chunks, self._needle_policy_cached(), hygiene=self.hygiene
            )
        )

    def _run_rebuild_bakeoff(
        self,
        files: list[Path],
        *,
        on_status: Callable[[str], None] | None = None,
        on_progress: ProgressFn | None = None,
        rebuild: bool = True,
    ) -> bool:
        """Compare PDF readers for rebuild, or for new/changed files on incremental ingest."""
        if self.reader is not read_document:
            return False
        pdfs = [path for path in files if path.suffix.lower() == ".pdf"]
        if not pdfs:
            return False
        from grain.readers.review import file_review_for, load_review

        review = load_review(self.settings)
        max_bytes = int(self.settings.ingest_max_file_bytes or 0)
        eligible: list[Path] = []
        for path in pdfs:
            source = normalize_source(path)
            entry = file_review_for(
                review,
                source,
                raw_docs_dir=self.settings.raw_docs_dir,
                roots=self._roots(),
            )
            if entry is not None and entry.skip_index:
                continue
            if max_bytes > 0:
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                if size > max_bytes:
                    continue
            if not rebuild:
                try:
                    sha256, _mtime, _size = file_fingerprint(path)
                except OSError:
                    continue
                existing = self.store.get_manifest(source)
                if existing is None and self.plan is not None:
                    from grain.changes import CHANGE_RENAME
                    from grain.store.corpus import source_key_to_path

                    for op in self.plan.ops:
                        if op.kind != CHANGE_RENAME or not op.new_key:
                            continue
                        new_host = source_key_to_path(op.new_key, self.store._roots)
                        if normalize_source(new_host) == source:
                            old_host = source_key_to_path(
                                op.source_key, self.store._roots
                            )
                            existing = self.store.get_manifest(
                                normalize_source(old_host)
                            )
                            break
                if (
                    existing is not None
                    and str(existing.sha256 or "") == sha256
                    and existing.status
                    in {MANIFEST_STATUS_OK, MANIFEST_STATUS_DUPLICATE}
                ):
                    continue
            eligible.append(path)
        if not eligible:
            return False
        readers_raw = ",".join(self.settings.readers)
        disable_raw = ",".join(self.settings.readers_disable)
        enabled = enabled_readers_for_path(
            eligible[0], readers_raw=readers_raw, disable_raw=disable_raw,
            allow_external_calls=self.settings.allow_external_calls,
        )
        if len(enabled) < 2:
            return False
        from grain.compare import compare_readers

        notify(
            on_status,
            on_progress,
            current=0,
            total=1,
            message="Running PDF reader bakeoff…",
            stage="Bakeoff",
        )
        compare_readers(
            self.settings,
            readers_raw=readers_raw,
            disable_raw=disable_raw,
            paths=eligible,
            on_status=on_status,
            on_progress=on_progress,
            force=rebuild,
        )
        if not rebuild:
            # Subset compare writes a report for `eligible` only and would
            # otherwise replace the corpus-wide Compare/review report.
            from grain.compare import sidecar_path

            report_paths: list[Path] = []
            report_files: list[Path] = []
            for root in self._roots().values():
                try:
                    report_files.extend(corpus_files(root))
                except OSError:
                    continue
            for path in report_files:
                if path.suffix.lower() != ".pdf":
                    continue
                source = normalize_source(path)
                entry = file_review_for(
                    review,
                    source,
                    raw_docs_dir=self.settings.raw_docs_dir,
                    roots=self._roots(),
                )
                if entry is not None and entry.skip_index:
                    continue
                if max_bytes > 0:
                    try:
                        size = path.stat().st_size
                    except OSError:
                        continue
                    if size > max_bytes:
                        continue
                if any(
                    sidecar_path(self.settings, reader.id, source).is_file()
                    for reader in enabled
                ):
                    report_paths.append(path)
            if report_paths:
                compare_readers(
                    self.settings,
                    readers_raw=readers_raw,
                    disable_raw=disable_raw,
                    paths=report_paths,
                    on_status=on_status,
                    on_progress=on_progress,
                    from_sidecars=True,
                )
        return True

    def _prepare_pdf_readers(self, files: list[Path], review) -> None:
        """Check the readers this batch needs before replacing any content."""
        from grain.readers.review import file_review_for

        pdfs = [path for path in files if path.suffix.lower() == ".pdf"]
        if not pdfs:
            return
        named: set[str] = set()
        for path in pdfs:
            entry = file_review_for(
                review,
                normalize_source(path),
                raw_docs_dir=self.settings.raw_docs_dir,
                roots=self._roots(),
            )
            if entry is not None and not entry.skip_index:
                named |= {
                    reader_id
                    for reader_id in (
                        entry.prefer,
                        *(page.prefer for page in entry.pages.values()),
                    )
                    if reader_id and reader_id not in self.settings.readers_disable
                }
        fallback = parse_pdf_reader_fallback(self.settings.pdf_reader_fallback)
        if fallback not in self.settings.readers_disable:
            named.add(fallback)
        require_reader_models(
            ",".join(self.settings.readers),
            ",".join(self.settings.readers_disable),
            named=named,
            allow_external_calls=self.settings.allow_external_calls,
        )

    def _require_matching_stamp(self) -> None:
        """Refuse to mutate an existing index when settings stamp drifted."""
        if self.store.count() <= 0:
            return
        existing = self.store.read_stamp()
        if existing == self._stamp:
            return
        if existing is None:
            raise StampMismatchError(
                "Index has no stamp; re-run with --rebuild to re-embed and stamp."
            )
        raise StampMismatchError(
            "Index stamp does not match current settings "
            f"(index stamp differs). Re-run with --rebuild."
        )

    def _clear_source_content(self, source: str) -> None:
        """Drop spans + needles for a source (used before failed/duplicate markers)."""
        prior = self.store.ids_for_source(source)
        if prior:
            self.store.delete_ids(prior)
        self.store.delete_needles_for_source(source)

    def _write_manifest(
        self,
        *,
        source: str,
        sha256: str,
        mtime: float,
        size: int,
        status: str,
        chunk_count: int = 0,
        duplicate_of: str = "",
        error: str = "",
        doc_date: str = "",
        reader: str = "",
        fallback_from: str = "",
        review_tags: str = "",
    ) -> None:
        self.store.upsert_manifest(
            FileManifest(
                source=source,
                sha256=sha256,
                mtime=mtime,
                size=size,
                chunk_count=chunk_count,
                doc_date=doc_date,
                status=status,
                duplicate_of=duplicate_of,
                stamp=self._stamp,
                error=error,
                reader=reader,
                fallback_from=fallback_from,
                review_tags=review_tags,
            )
        )

    def _drop_sidecars(self, source: str) -> None:
        if getattr(self.store, "_rebuild", False):
            return
        if getattr(self.store, "_incremental", False):
            digest = ""
            try:
                digest, _mtime, _size = file_fingerprint(Path(source))
            except OSError:
                entry = self.store.get_manifest(source)
                digest = str(entry.sha256 or "") if entry is not None else ""
            defer = getattr(self.store, "_deferred_cache_hashes", None)
            if digest and isinstance(defer, set):
                defer.add(digest)
            return
        delete_sidecars_for_source(
            self.settings.lance_dir,
            source,
            corpus_id=getattr(self.store, "corpus_id", None),
            settings=self.settings,
        )

    def _write_source_sidecar(
        self,
        doc: MillDocument,
        file_review,
    ) -> None:
        disabled = set(self.settings.readers_disable)
        page_prefers = (
            {
                p: d.prefer
                for p, d in file_review.pages.items()
                if d.prefer and d.prefer not in disabled
            }
            if file_review is not None
            else {}
        )
        dest = write_active_sidecar(
            self.settings,
            doc,
            sha256=getattr(self, "_active_sha256", "") or "",
            page_prefers=page_prefers,
        )
        self._active_cache_key = dest.stem
        self._pending_applied_sidecars.append(dest)

    def _source_savepoint(self, source: str):
        if isinstance(self.store, CorpusStore):
            return self.store.source_savepoint(source)
        return nullcontext()

    def _rows_for_sha256(self, sha256: str) -> list[FileManifest]:
        lookup = getattr(self.store, "manifests_for_sha256", None)
        if callable(lookup):
            return lookup(sha256)
        return [row for row in self.store.list_manifest() if row.sha256 == sha256]

    def _dedupe_preserved(
        self, source: str, is_live: Callable[[str, str], bool]
    ) -> None:
        """Demote a kept revision when another source now indexes its content."""
        entry = self.store.get_manifest(source)
        if entry is None or entry.status != MANIFEST_STATUS_OK:
            return
        rows = self._rows_for_sha256(entry.sha256)
        others = sorted(
            (
                row
                for row in rows
                if row.source != entry.source
                and row.status == MANIFEST_STATUS_OK
                and row.stamp == entry.stamp
            ),
            key=lambda row: (is_kept_revision_error(row.error), row.source),
        )
        canonical = next(
            (row.source for row in others if is_live(row.source, entry.sha256)), ""
        )
        if not canonical:
            return
        self._clear_source_content(entry.source)
        self.store.upsert_manifest(
            replace(
                entry,
                status=MANIFEST_STATUS_DUPLICATE,
                duplicate_of=canonical,
                chunk_count=0,
                reader="",
                fallback_from="",
            )
        )
        for row in rows:
            if row.status == MANIFEST_STATUS_DUPLICATE and row.duplicate_of == entry.source:
                self.store.upsert_manifest(replace(row, duplicate_of=canonical))

    def _batch_reader_id(self, path: Path, review) -> str:
        """Reader bucket used to keep one isolated worker warm across a batch."""
        from grain.readers.review import file_review_for

        suffix = path.suffix.lower()
        if suffix != ".pdf" or self.reader is not read_document:
            return suffix or "custom"
        entry = file_review_for(
            review,
            normalize_source(path),
            raw_docs_dir=self.settings.raw_docs_dir,
            roots=self._roots(),
        )
        if (
            entry is not None
            and entry.prefer
            and entry.prefer not in self.settings.readers_disable
        ):
            return entry.prefer
        enabled = enabled_readers_for_path(
            path,
            readers_raw=",".join(self.settings.readers),
            disable_raw=",".join(self.settings.readers_disable),
            allow_external_calls=self.settings.allow_external_calls,
        )
        return enabled[0].id if enabled else "pdf"

    def _pdf_page_limit_error(self, path: Path) -> str:
        max_pages = int(self.settings.ingest_max_pages or 0)
        if max_pages <= 0 or path.suffix.lower() != ".pdf":
            return ""
        from grain.readers.review import pdf_page_count

        try:
            count = pdf_page_count(path)
        except Exception:
            return ""
        if count > max_pages:
            return f"{PAGE_CAP_ERROR} {count} > {max_pages}"
        return ""

    def _extract_page_count(self, pages: list[dict], doc: MillDocument | None) -> int:
        numbers = [int(page.get("page_number") or 0) for page in pages]
        if doc is not None:
            numbers.extend(int(item.locator) for item in doc.items)
        positive = [number for number in numbers if number > 0]
        return max(positive) if positive else len(pages)

    def _extract_limit_error(
        self, pages: list[dict], doc: MillDocument | None = None
    ) -> str:
        max_pages = int(self.settings.ingest_max_pages or 0)
        max_bytes = int(self.settings.ingest_max_extracted_bytes or 0)
        page_count = self._extract_page_count(pages, doc)
        if max_pages > 0 and page_count > max_pages:
            return f"{PAGE_CAP_ERROR} {page_count} > {max_pages}"
        if max_bytes > 0:
            nbytes = sum(
                len(str(page.get("content") or "").encode("utf-8")) for page in pages
            )
            if nbytes > max_bytes:
                return f"{EXTRACT_CAP_ERROR} {nbytes} bytes > {max_bytes}"
        return ""

    def _reject_extract(
        self,
        *,
        rebuild: bool,
        existing: FileManifest | None,
        source: str,
        sha256: str,
        mtime: float,
        size: int,
        error: str,
        label: str,
        reader: str,
        fallback_from: str,
    ) -> None:
        """Refuse an extract without dropping a previous valid revision."""
        if rebuild:
            raise RebuildAbortedError(
                f"rebuild aborted, previous index kept: {label}: {error}"
            )
        if existing is not None and existing.status in {
            MANIFEST_STATUS_OK,
            MANIFEST_STATUS_DUPLICATE,
        }:
            print(f"skip {label}: {error} (kept previous revision)")
            self._preserved_hashes.add(existing.sha256)
            self.store.upsert_manifest(replace(existing, error=error))
            return
        self._mark_failed(
            source=source,
            sha256=sha256,
            mtime=mtime,
            size=size,
            error=error,
            label=label,
            reader=reader,
            fallback_from=fallback_from,
        )

    def _mark_failed(
        self,
        *,
        source: str,
        sha256: str,
        mtime: float,
        size: int,
        error: str,
        label: str,
        reader: str = "",
        fallback_from: str = "",
    ) -> None:
        print(f"skip {label}: {error}")
        self._clear_source_content(source)
        self._drop_sidecars(source)
        self._write_manifest(
            source=source,
            sha256=sha256,
            mtime=mtime,
            size=size,
            status=MANIFEST_STATUS_FAILED,
            error=error,
            reader=reader,
            fallback_from=fallback_from,
        )

    def run(
        self,
        rebuild: bool = False,
        on_status: Callable[[str], None] | None = None,
        on_progress: ProgressFn | None = None,
    ) -> int:
        from grain.readers.optional import reader_settings_scope

        with reader_settings_scope(self.settings):
            return self._run_bound(
                rebuild, on_status=on_status, on_progress=on_progress
            )

    def _run_bound(
        self,
        rebuild: bool = False,
        on_status: Callable[[str], None] | None = None,
        on_progress: ProgressFn | None = None,
    ) -> int:
        from grain.readers.timed import corpus_scratch

        if self.plan is not None and not self.plan.ops:
            return 0
        self._pending_applied_sidecars = []
        self._preserved_hashes = set()
        if self._store is None:
            self._store = open_store_for_write(self.settings, rebuild=rebuild)
        files = (
            []
            if self.plan is not None
            else self._scan_corpus_files(rebuild=rebuild, on_status=on_status)
        )

        def after_commit() -> None:
            pending = list(dict.fromkeys(self._pending_applied_sidecars))
            self._pending_applied_sidecars = []
            for cache_path in pending:
                stamp_sidecar_applied(cache_path)
            if self._reconcile:
                keep = getattr(self.store, "list_sources", lambda: [])()
                keep_hashes = set(self._preserved_hashes)
                listing = getattr(self.store, "list_document_index", None)
                if callable(listing):
                    for row in listing():
                        if str(row.get("status") or "") not in {
                            MANIFEST_STATUS_OK,
                            MANIFEST_STATUS_DUPLICATE,
                        }:
                            continue
                        digest = str(row.get("sha256") or "")
                        if digest:
                            keep_hashes.add(digest)
                drop_orphan_active_sidecars(
                    self.settings, keep, keep_hashes=keep_hashes
                )
            else:
                drop = getattr(self.store, "drop_deferred_cache", None)
                if callable(drop):
                    drop()
            drop_stale_write_temps(structure_root(self.settings), max_age_s=0)
            listing = getattr(self.store, "list_document_index", None)
            if rebuild and callable(listing):
                keep_keys = {
                    str(row.get("parse_cache_key") or "")
                    for row in listing()
                    if str(row.get("parse_cache_key") or "")
                }
                drop_unreferenced_parse_cache(self.settings, keep_keys)

        with corpus_scratch(self.settings):
            if isinstance(self.store, CorpusStore):
                with self.store.ingest_session(
                    self.settings, rebuild=rebuild, after_commit=after_commit
                ):
                    written = self._index_files(
                        files, rebuild, on_status, on_progress
                    )
            else:
                written = self._index_files(files, rebuild, on_status, on_progress)
                self.store.finalize_ingest()
                after_commit()
            return written

    def _roots(self) -> dict:
        store_roots = getattr(self.store, "_roots", None)
        if store_roots:
            return store_roots
        return configured_roots(self.settings)

    def _scan_corpus_files(
        self,
        *,
        rebuild: bool = False,
        on_status: Callable[[str], None] | None = None,
    ) -> list[Path]:
        from grain.changes import plan_all_reconciliation

        roots = self._roots()
        self._prune_blocked_roots = set()
        self._mass_delete_prune = {}
        if self.paths:
            files: list[Path] = []
            for raw in self.paths:
                path = Path(raw)
                matched = None
                candidates = [path] if path.is_absolute() else [path]
                if not path.is_absolute():
                    candidates.extend(Path(root) / path for root in roots.values())
                for candidate in candidates:
                    if not candidate.is_file():
                        continue
                    for root in roots.values():
                        accepted = _accept_corpus_path(candidate, Path(root))
                        if accepted is not None:
                            matched = accepted
                            break
                    if matched is not None:
                        break
                if matched is None:
                    if any(Path(candidate).exists() for candidate in candidates):
                        raise FileNotFoundError(
                            f"refusing path outside corpus or locked/hidden: {raw}"
                        )
                    raise FileNotFoundError(raw)
                files.append(matched.resolve())
            return files
        files = []
        if rebuild or not isinstance(self.store, CorpusStore):
            for root_id, root in roots.items():
                try:
                    files.extend(corpus_files(root, None, strict=True))
                except OSError as exc:
                    if rebuild:
                        raise CorpusError(
                            f"corpus root is unavailable: {root_id}"
                        ) from exc
                    continue
            return sorted(set(files))
        if isinstance(self.store, CorpusStore):
            plans = plan_all_reconciliation(
                self.settings,
                store=self.store,
                allow_mass_delete=self.allow_mass_delete,
            )
            for plan in plans:
                if plan.uncertainty:
                    self._prune_blocked_roots.add(plan.root_id)
                elif plan.mass_delete_paused:
                    self._mass_delete_prune[plan.root_id] = set(plan.prune)
                    message = (
                        f"prune paused for {plan.root_id}: too many deletions; "
                        "re-run with --allow-mass-delete"
                    )
                    print(message)
                    notify(
                        on_status,
                        None,
                        current=0,
                        total=0,
                        message=message,
                        stage="Ingest",
                    )
                elif plan.prune_suppressed:
                    self._prune_blocked_roots.add(plan.root_id)
                if plan.uncertainty:
                    continue
                for key in plan.scanned:
                    files.append(source_key_to_path(key, roots))
            return sorted(set(files))
        for root in roots.values():
            files.extend(corpus_files(root, None, strict=True))
        return sorted(set(files))

    def _fingerprint_for_ingest(self, file: Path) -> tuple[str, float, int]:
        from grain.changes import HASH_MTIME_SKEW_S

        stat = file.stat()
        if not self.verify_hashes:
            entry = self.store.get_manifest(str(file))
            recent = abs(time.time() - float(stat.st_mtime)) <= HASH_MTIME_SKEW_S
            if (
                entry is not None
                and not recent
                and int(entry.size) == int(stat.st_size)
                and float(entry.mtime) == float(stat.st_mtime)
                and entry.sha256
            ):
                return entry.sha256, float(stat.st_mtime), int(stat.st_size)
        return file_fingerprint(file)

    def _plan_paths(self, plan) -> list[Path]:
        from grain.changes import CHANGE_REMOVE, CHANGE_RENAME, ChangeError
        from grain.store.corpus import source_key_to_path

        files: list[Path] = []
        seen: set[str] = set()
        # A copy removed or moved by this batch cannot be promoted in place.
        gone = {
            op.source_key
            for op in plan.ops
            if op.kind in {CHANGE_REMOVE, CHANGE_RENAME}
        }

        def add_path(source_key: str) -> None:
            host = source_key_to_path(source_key, self.store._roots)
            key = str(host)
            if key in seen:
                return
            seen.add(key)
            files.append(host)

        def add_promoted(op) -> None:
            for promo in op.promote:
                if promo not in gone:
                    add_path(promo)

        for op in plan.ops:
            if op.kind == CHANGE_RENAME:
                add_path(op.new_key)
                add_promoted(op)
                continue
            if op.kind == CHANGE_REMOVE:
                host = source_key_to_path(op.source_key, self.store._roots)
                if host.exists():
                    raise ChangeError("targeted deletion is not confirmed")
                add_promoted(op)
                continue
            add_path(op.source_key)
            add_promoted(op)
        return files

    def _follow_renames(self, review) -> None:
        """Mirror `rekey_source` on the loaded review.

        `load_review` uses its own connection and cannot see rekeyed rows
        until the session commits.
        """
        from grain.changes import CHANGE_RENAME
        from grain.readers.review import merge_renamed_review, with_skip_index
        from grain.store.corpus import source_key_review_label

        for op in self.plan.ops:
            if op.inherit_skip:
                target = source_key_review_label(op.source_key)
                review.files[target] = with_skip_index(review.files.get(target))
                continue
            if op.kind != CHANGE_RENAME:
                continue
            entry = review.files.pop(source_key_review_label(op.source_key), None)
            if entry is None:
                continue
            target = source_key_review_label(op.new_key)
            review.files[target] = merge_renamed_review(entry, review.files.get(target))

    def _apply_plan(self, plan) -> list[Path]:
        from grain.changes import CHANGE_REMOVE, CHANGE_RENAME
        from grain.store.corpus import source_key_to_path

        for op in plan.ops:
            if op.inherit_skip:
                self.store.inherit_skip_index(op.source_key)
                continue
            if op.kind == CHANGE_RENAME:
                old_host = source_key_to_path(op.source_key, self.store._roots)
                new_host = source_key_to_path(op.new_key, self.store._roots)
                rekey = getattr(self.store, "rekey_source", None)
                if callable(rekey):
                    rekey(str(old_host), str(new_host))
                continue
            if op.kind == CHANGE_REMOVE:
                host = source_key_to_path(op.source_key, self.store._roots)
                if host.exists():
                    from grain.changes import ChangeError

                    raise ChangeError("targeted deletion is not confirmed")
                self.store.delete_source(str(host))
        return self._plan_paths(plan)

    def _index_files(self, files, rebuild, on_status, on_progress) -> int:
        from grain.readers.review import load_review

        self._needle_policy = None
        review = load_review(self.settings)
        if self.plan is not None:
            files = self._plan_paths(self.plan)
            self.paths = [str(path) for path in files]
            self._follow_renames(review)
        self._stamp = json.dumps(corpus_stamp(self.settings, review), sort_keys=True)
        if self.reader is read_document:
            self._prepare_pdf_readers(files, review)
        drop_stale_write_temps(structure_root(self.settings))
        # Hashes whose canonical copy this batch may drop.
        touched: set[str] = set()
        if rebuild:
            self.store.rebuild()
            self._run_rebuild_bakeoff(
                files, on_status=on_status, on_progress=on_progress, rebuild=True
            )
        else:
            self._require_matching_stamp()
            self._run_rebuild_bakeoff(
                files, on_status=on_status, on_progress=on_progress, rebuild=False
            )
        review = load_review(self.settings)
        if self.plan is not None:
            self._follow_renames(review)
            for op in self.plan.ops:
                for key in (op.source_key, op.new_key):
                    entry = self.store.get_manifest(key) if key else None
                    if entry is not None and entry.status == MANIFEST_STATUS_OK:
                        touched.add(entry.sha256)
            files = self._apply_plan(self.plan)
            self.paths = [str(path) for path in files]
        if self.paths or self.plan is not None:
            manifest = {}
            for path in files:
                entry = self.store.get_manifest(str(path))
                if entry is not None:
                    manifest[str(path)] = entry
                    if entry.status == MANIFEST_STATUS_OK and not rebuild:
                        touched.add(entry.sha256)
        else:
            manifest = {entry.source: entry for entry in self.store.list_manifest()}
            # Use the complete, successful scan. A missing canonical cannot
            # suppress its surviving duplicates during this ingest.
            live = {str(path) for path in files}
            known = set(manifest) or {str(path) for path in self.store.list_sources()}
            blocked = getattr(self, "_prune_blocked_roots", set())
            mass_delete = getattr(self, "_mass_delete_prune", {})
            for source in sorted(known - live):
                try:
                    key = path_to_source_key(
                        source,
                        getattr(self.store, "_roots", None)
                        or configured_roots(self.settings),
                    )
                    root_id = key.split(":", 1)[0]
                except Exception:
                    key = ""
                    root_id = "default"
                if root_id in blocked:
                    continue
                if root_id in mass_delete and key not in mass_delete[root_id]:
                    continue
                self.store.delete_source(source)
                manifest.pop(source, None)

        def ingest_priority(path: Path) -> int:
            entry = manifest.get(str(path))
            if entry is None or entry.status != MANIFEST_STATUS_OK:
                return 2
            # Prefer apparently unchanged incumbents. Ordering is advisory;
            # hashing and successful indexing decide which copy is canonical.
            try:
                stat = path.stat()
            except OSError:
                return 1
            return 0 if (stat.st_mtime, stat.st_size) == (entry.mtime, entry.size) else 1

        files.sort(
            key=lambda path: (
                ingest_priority(path),
                self._batch_reader_id(path, review),
                str(path),
            )
        )
        written = 0
        try:
            written = self._run_files(
                files,
                manifest=manifest,
                review=review,
                rebuild=rebuild,
                on_status=on_status,
                on_progress=on_progress,
            )
            processed = {str(path) for path in files}
            orphans = self._orphaned_duplicates(touched, processed)
            if orphans:
                promoted = [Path(entry.source) for entry in orphans]
                if self.reader is read_document:
                    self._prepare_pdf_readers(promoted, review)
                # Keep a targeted run targeted without widening the caller's paths.
                targeted, self.paths = self.paths, [
                    *self.paths,
                    *(str(path) for path in promoted),
                ]
                try:
                    written += self._run_files(
                        promoted,
                        manifest={entry.source: entry for entry in orphans},
                        review=review,
                        on_status=on_status,
                        on_progress=on_progress,
                    )
                finally:
                    self.paths = targeted
                processed.update(str(path) for path in promoted)
            self._repoint_duplicates(touched, processed)
        finally:
            unload_readers()
        self.store.write_stamp(self._stamp)
        return written

    def _orphaned_duplicates(
        self, hashes: set[str], processed: set[str]
    ) -> list[FileManifest]:
        """Duplicates outside this batch that no longer have an `ok` copy."""
        roots = self._roots()
        orphans: list[FileManifest] = []
        for sha256 in sorted(hashes - {""}):
            rows = self._rows_for_sha256(sha256)
            if any(row.status == MANIFEST_STATUS_OK for row in rows):
                continue
            for row in sorted(rows, key=lambda row: row.source):
                if row.status != MANIFEST_STATUS_DUPLICATE or row.source in processed:
                    continue
                host = Path(row.source)
                root = _root_for_host(host, roots)
                if root is None:
                    continue
                try:
                    path = _accept_corpus_path(host, root)
                except OSError:
                    continue
                if path is not None and str(path) == row.source:
                    orphans.append(row)
        return orphans

    def _repoint_duplicates(self, hashes: set[str], processed: set[str]) -> None:
        """Point leftover duplicates at an `ok` copy of the same hash."""
        for sha256 in sorted(hashes - {""}):
            rows = self._rows_for_sha256(sha256)
            live = {row.source for row in rows if row.status == MANIFEST_STATUS_OK}
            if not live:
                continue
            canonical = min(live)
            for row in rows:
                if (
                    row.status == MANIFEST_STATUS_DUPLICATE
                    and row.source not in processed
                    and row.duplicate_of not in live
                ):
                    self.store.upsert_manifest(replace(row, duplicate_of=canonical))

    def _run_files(
        self,
        files: list[Path],
        *,
        manifest: dict[str, FileManifest],
        review,
        rebuild: bool = False,
        on_status: Callable[[str], None] | None = None,
        on_progress: ProgressFn | None = None,
    ) -> int:
        from grain.readers.review import file_review_for

        roots = self._roots()
        max_bytes = int(self.settings.ingest_max_file_bytes or 0)
        canonicals: dict[str, str] = {}
        outside_batch: dict[str, list[str]] = {}
        selected = {str(path) for path in files} if self.paths else set()
        lookup_sha = getattr(self.store, "manifests_for_sha256", None)
        if self.paths and not callable(lookup_sha):
            for entry in self.store.list_manifest():
                if (
                    entry.source not in selected
                    and entry.status == MANIFEST_STATUS_OK
                    and entry.stamp == self._stamp
                ):
                    outside_batch.setdefault(entry.sha256, []).append(entry.source)

        def external_canonical(sha256: str) -> str | None:
            # A targeted ingest leaves other sources alone, but only treats an
            # out-of-batch row as canonical if its on-disk source still matches.
            sources: list[str]
            if self.paths and callable(lookup_sha):
                sources = [
                    entry.source
                    for entry in lookup_sha(sha256)
                    if (
                        entry.source not in selected
                        and entry.status == MANIFEST_STATUS_OK
                        and entry.stamp == self._stamp
                    )
                ]
            else:
                sources = outside_batch.pop(sha256, [])
            for source in sources:
                if _live_canonical(source, sha256, roots, review, max_bytes):
                    canonicals[sha256] = source
                    return source
            return None

        written = 0
        preserved: list[str] = []
        total_files = len(files)
        for index, file in enumerate(files, 1):
            notify(
                on_status,
                on_progress,
                current=index,
                total=total_files,
                message=f"Ingesting {index} of {total_files}: {file.name}",
                stage="Ingest",
            )
            source = normalize_source(file)
            try:
                sha256, mtime, size = self._fingerprint_for_ingest(file)
            except FileNotFoundError:
                continue
            except OSError as exc:
                existing = self.store.get_manifest(source)
                error = f"{IO_ERROR} {exc}"
                if existing is not None and existing.status in {
                    MANIFEST_STATUS_OK,
                    MANIFEST_STATUS_DUPLICATE,
                }:
                    print(f"skip {file}: {error} (kept previous revision)")
                    self._preserved_hashes.add(existing.sha256)
                    self.store.upsert_manifest(replace(existing, error=error))
                    continue
                print(f"skip {file}: {error}")
                continue
            except Exception as exc:
                self._drop_sidecars(source)
                self._mark_failed(
                    source=source,
                    sha256="",
                    mtime=0.0,
                    size=0,
                    error=f"fingerprint: {exc}",
                    label=str(file),
                )
                continue

            file_review = file_review_for(
                review,
                source,
                raw_docs_dir=self.settings.raw_docs_dir,
                roots=roots,
            )
            review_tags = (
                ",".join(file_review.tags) if file_review is not None else ""
            )
            if file_review is not None and file_review.skip_index:
                self._clear_source_content(source)
                self._drop_sidecars(source)
                self._write_manifest(
                    source=source,
                    sha256=sha256,
                    mtime=mtime,
                    size=size,
                    status=MANIFEST_STATUS_SKIPPED,
                    error=file_review.notes or "skip_index",
                    review_tags=review_tags,
                )
                continue

            disabled = set(self.settings.readers_disable)
            preferred_reader = (
                file_review.prefer
                if file_review is not None and file_review.prefer not in disabled
                else ""
            )
            page_prefers = (
                {
                    p: d.prefer
                    for p, d in file_review.pages.items()
                    if d.prefer and d.prefer not in disabled
                }
                if file_review is not None
                else {}
            )

            if max_bytes > 0 and size > max_bytes:
                self._mark_failed(
                    source=source,
                    sha256=sha256,
                    mtime=mtime,
                    size=size,
                    error=f"{SIZE_CAP_ERROR} {size} bytes > {max_bytes}",
                    label=str(file),
                )
                continue

            existing = manifest.get(source)
            if (
                existing is not None
                and existing.sha256
                and existing.sha256 != sha256
            ):
                defer = getattr(self.store, "_deferred_cache_hashes", None)
                if isinstance(defer, set):
                    defer.add(existing.sha256)
            prefer_matches = (
                not preferred_reader
                or existing is None
                or (
                    existing.reader == preferred_reader
                    and not existing.fallback_from
                )
            )
            unchanged = (
                existing is not None
                and existing.sha256 == sha256
                and existing.stamp == self._stamp
            )
            sidecar: dict = {}
            sidecar_file: Path | None = None
            self._active_sha256 = sha256
            self._active_cache_key = ""
            if prefer_matches and not rebuild:
                sidecar_file, sidecar = read_active_sidecar(
                    self.settings, source, page_prefers=page_prefers
                )
                if sidecar and str(sidecar.get("sha256") or "") not in {"", sha256}:
                    sidecar = {}
                if (
                    sidecar
                    and preferred_reader
                    and (
                        str(sidecar.get("reader_id") or "") != preferred_reader
                        or str(sidecar.get("fallback_from") or "")
                    )
                ):
                    sidecar = {}
            sidecar_ready = (
                bool(sidecar)
                and unchanged
                and existing is not None
                and existing.status == MANIFEST_STATUS_OK
                and prefer_matches
            )
            already_indexed = sidecar_ready and sidecar_is_applied(sidecar)
            if sidecar_ready and not already_indexed:
                already_indexed = self._sidecar_metadata_current(source, sidecar)
                if already_indexed and sidecar_file is not None:
                    self._pending_applied_sidecars.append(sidecar_file)
            canonical = canonicals.get(sha256)
            if canonical is None and not already_indexed:
                canonical = external_canonical(sha256)
            if canonical is not None and canonical != source:
                self._clear_source_content(source)
                if (
                    unchanged
                    and existing is not None
                    and existing.status == MANIFEST_STATUS_DUPLICATE
                    and existing.duplicate_of == canonical
                ):
                    if (
                        is_kept_revision_error(existing.error)
                        or existing.review_tags != review_tags
                    ):
                        self.store.upsert_manifest(
                            replace(existing, error="", review_tags=review_tags)
                        )
                    continue
                self._write_manifest(
                    source=source,
                    sha256=sha256,
                    mtime=mtime,
                    size=size,
                    status=MANIFEST_STATUS_DUPLICATE,
                    duplicate_of=canonical,
                    doc_date=datetime.fromtimestamp(mtime, tz=timezone.utc).date().isoformat(),
                    review_tags=review_tags,
                )
                continue
            if already_indexed:
                if existing is not None and (
                    is_kept_revision_error(existing.error)
                    or existing.review_tags != review_tags
                ):
                    self.store.upsert_manifest(
                        replace(existing, error="", review_tags=review_tags)
                    )
                canonicals[sha256] = source
                continue
            reader_id = ""
            fallback_from = ""
            doc: MillDocument | None = None
            page_limit = self._pdf_page_limit_error(Path(source))
            if page_limit:
                self._reject_extract(
                    rebuild=rebuild,
                    existing=existing,
                    source=source,
                    sha256=sha256,
                    mtime=mtime,
                    size=size,
                    error=page_limit,
                    label=str(file),
                    reader=reader_id,
                    fallback_from=fallback_from,
                )
                if (
                    not rebuild
                    and existing is not None
                    and existing.status == MANIFEST_STATUS_OK
                    and existing.sha256
                ):
                    canonicals.setdefault(existing.sha256, source)
                    preserved.append(source)
                continue
            try:
                if sidecar:
                    # Reuse cached flour for unchanged source text.
                    try:
                        doc = document_from_dict(sidecar)
                        if doc.source != source:
                            doc = replace(doc, source=source)
                    except (KeyError, TypeError, ValueError):
                        doc = None
                if doc is not None:
                    pages = mill_document_to_pages(doc)
                    reader_id = doc.reader_id
                    fallback_from = doc.fallback_from
                elif self.reader is read_document:
                    def _on_reader(rid: str, *, _index=index, _name=file.name) -> None:
                        notify(
                            on_status,
                            on_progress,
                            current=_index,
                            total=total_files,
                            message=f"Ingesting {_index} of {total_files}: {_name} [{rid}]",
                            stage="Ingest",
                        )

                    readers_raw = ",".join(self.settings.readers)
                    disable_raw = ",".join(self.settings.readers_disable)
                    if Path(source).suffix.lower() == ".pdf":
                        from grain.compare import document_from_bakeoff_shadows

                        doc = document_from_bakeoff_shadows(
                            self.settings,
                            source,
                            readers_raw=readers_raw,
                            disable_raw=disable_raw,
                            prefer=preferred_reader or None,
                            page_prefers=page_prefers or None,
                        )
                    else:
                        doc = None
                    if doc is None:
                        doc = read_mill_document(
                            Path(source),
                            readers_raw=readers_raw,
                            disable_raw=disable_raw,
                            fallback=self.settings.pdf_reader_fallback,
                            prefer=preferred_reader or None,
                            page_prefers=page_prefers or None,
                            on_reader=_on_reader,
                            keep_loaded=True,
                            timeout_s=self.settings.reader_timeout_s,
                            allow_external_calls=self.settings.allow_external_calls,
                        )
                    pages = mill_document_to_pages(doc)
                    reader_id = doc.reader_id
                    fallback_from = doc.fallback_from
                    if fallback_from and fallback_from != reader_id:
                        preferred = preferred_reader
                        if not preferred:
                            enabled = enabled_readers_for_path(
                                Path(source),
                                readers_raw=readers_raw,
                                disable_raw=disable_raw,
                                allow_external_calls=self.settings.allow_external_calls,
                            )
                            preferred = enabled[0].id if enabled else reader_id
                        if reader_id == preferred:
                            suffix = f" [{reader_id}; filled from {fallback_from}]"
                        else:
                            suffix = f" [{reader_id} fallback from {fallback_from}]"
                    else:
                        suffix = f" [{reader_id}]"
                    notify(
                        on_status,
                        on_progress,
                        current=index,
                        total=total_files,
                        message=f"Ingesting {index} of {total_files}: {file.name}{suffix}",
                        stage="Ingest",
                    )
                else:
                    pages = self.reader(Path(source))
                    reader_id = "custom"
                    doc = pages_to_document(
                        source,
                        pages,
                        reader_id=reader_id,
                    )
            except Exception as exc:
                self._mark_failed(
                    source=source,
                    sha256=sha256,
                    mtime=mtime,
                    size=size,
                    error=f"read: {exc}",
                    label=str(file),
                    reader=reader_id,
                    fallback_from=fallback_from,
                )
                continue

            limit_error = self._extract_limit_error(pages, doc)
            if limit_error:
                self._reject_extract(
                    rebuild=rebuild,
                    existing=existing,
                    source=source,
                    sha256=sha256,
                    mtime=mtime,
                    size=size,
                    error=limit_error,
                    label=str(file),
                    reader=reader_id,
                    fallback_from=fallback_from,
                )
                if (
                    not rebuild
                    and existing is not None
                    and existing.status == MANIFEST_STATUS_OK
                    and existing.sha256
                ):
                    canonicals.setdefault(existing.sha256, source)
                    preserved.append(source)
                continue

            pages = strip_running_headers_footers(pages)
            packaged: list[dict] = []
            packaging_failed = False
            structured = has_usable_structure(doc.items if doc is not None else None)
            for page in pages:
                if not str(page.get("content") or "").strip():
                    continue
                chunks = self.chunk_page(
                    page,
                    items=doc.items if doc is not None else None,
                    structured=structured,
                )
                if chunks is None:
                    packaging_failed = True
                    packaged = []
                    break
                packaged.extend(chunks)
            if packaging_failed:
                self._mark_failed(
                    source=source,
                    sha256=sha256,
                    mtime=mtime,
                    size=size,
                    error="chunk packaging dropped lines",
                    label=str(file),
                    reader=reader_id,
                    fallback_from=fallback_from,
                )
                continue

            if doc is None:
                self._mark_failed(
                    source=source,
                    sha256=sha256,
                    mtime=mtime,
                    size=size,
                    error="missing Mill document for sidecar",
                    label=str(file),
                    reader=reader_id,
                    fallback_from=fallback_from,
                )
                continue
            stage = UPSERT_ERROR
            try:
                # The cache write is atomic and goes last, so a failure at
                # either stage leaves spans, needles and cache as they were.
                # A rebuild drops its whole staged generation instead.
                with nullcontext() if rebuild else self._source_savepoint(source):
                    wrote = self.sync_file(packaged) if packaged else 0
                    if not packaged:
                        self._clear_source_content(source)
                    stage = SIDECAR_ERROR
                    self._write_source_sidecar(doc, file_review)
                written += wrote
            except SavepointError:
                raise
            except Exception as exc:
                error = f"{stage} {exc}"
                if rebuild:
                    if isinstance(exc, CorpusError):
                        raise
                    # Publishing would replace the live index with a partial one.
                    raise RebuildAbortedError(
                        f"rebuild aborted, previous index kept: {file}: {error}"
                    ) from exc
                if existing is not None and existing.status in {
                    MANIFEST_STATUS_OK,
                    MANIFEST_STATUS_DUPLICATE,
                }:
                    print(f"skip {file}: {error} (kept previous revision)")
                    self._preserved_hashes.add(existing.sha256)
                    if existing.status == MANIFEST_STATUS_OK and existing.sha256:
                        canonicals.setdefault(existing.sha256, source)
                        preserved.append(source)
                    # The error marks the row for coverage and the next scan.
                    self.store.upsert_manifest(replace(existing, error=error))
                    continue
                self._mark_failed(
                    source=source,
                    sha256=sha256,
                    mtime=mtime,
                    size=size,
                    error=error,
                    label=str(file),
                    reader=reader_id,
                    fallback_from=fallback_from,
                )
                continue

            self._write_manifest(
                source=source,
                sha256=sha256,
                mtime=mtime,
                size=size,
                status=MANIFEST_STATUS_OK,
                chunk_count=len(packaged),
                doc_date=datetime.fromtimestamp(mtime, tz=timezone.utc).date().isoformat(),
                reader=reader_id,
                fallback_from=fallback_from,
                review_tags=review_tags,
            )
            setter = getattr(self.store, "set_parse_cache_key", None)
            if callable(setter) and self._active_cache_key:
                setter(source, self._active_cache_key)
            canonicals[sha256] = source
        in_batch = {str(path) for path in files}

        def is_live(other: str, digest: str) -> bool:
            return other in in_batch or _live_canonical(
                other, digest, roots, review, max_bytes
            )

        for source in preserved:
            self._dedupe_preserved(source, is_live)
        if total_files:
            notify(
                on_status,
                on_progress,
                current=total_files,
                total=total_files,
                message=f"Ingested {total_files} file(s)",
                stage="Ingest",
            )
        return written


def ingest(
    settings: Settings,
    rebuild: bool = False,
    paths: Sequence[str | Path] | None = None,
    reader: Callable[[Path], list[dict]] = read_document,
    on_status: Callable[[str], None] | None = None,
    on_progress: ProgressFn | None = None,
    *,
    embeddings: LocalEmbeddings | None = None,
    store: SpanStore | None = None,
) -> int:
    """Index documents. Return number of chunks written.

    If rebuild=True, wipe the existing store first. When two or more PDF
    readers are enabled, rebuild also runs the sequential bakeoff, then
    indexes reviewed/default flour from those shadows.
    Incremental ingest reuses current bakeoff shadows when they exist.
    `paths` limits the run to those files. An empty list indexes `settings.raw_docs_dir`.
    """
    return Ingestor(
        settings, paths, reader, embeddings=embeddings, store=store
    ).run(rebuild, on_status=on_status, on_progress=on_progress)
