"""Ingest: load docs → chunk → embed → persist via SpanStore."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
    mill_document_to_pages,
    read_document,
    read_epub,
    read_mill_document,
    read_pdf,
)
from grain.spans import normalize_source, span_id
from grain.store import (
    MANIFEST_STATUS_DUPLICATE,
    MANIFEST_STATUS_FAILED,
    MANIFEST_STATUS_OK,
    FileManifest,
    SpanStore,
    open_store,
)
from mill.config import Settings
from mill.stamp import index_stamp_for


def _activate_packs(settings) -> None:
    from grain.packs import activate

    activate(
        getattr(settings, "language_packs", ("en",)),
        getattr(settings, "context_packs", ("base",)),
    )


class StampMismatchError(RuntimeError):
    """Index stamp does not match current settings; ingest requires `--rebuild`."""


def _accept_corpus_path(path: Path, raw_docs_dir: Path) -> Path | None:
    if not path.is_file():
        return None
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return None
    if is_hidden_or_lockfile(path, root=raw_docs_dir):
        return None
    return resolve_under_root(path, raw_docs_dir)


def corpus_files(
    raw_docs_dir: Path,
    paths: Sequence[str | Path] | None = None,
) -> list[Path]:
    """Every supported doc under `raw_docs_dir`, or just `paths`.

    Skips hidden paths, Office lockfiles, and symlinks that resolve outside the corpus root.
    """
    root = raw_docs_dir.resolve()
    if not paths:
        found: list[Path] = []
        for path in raw_docs_dir.glob("**/*"):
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
        )

    ok: set[Path] = set()
    failed: set[Path] = set()
    duplicates: set[Path] = set()
    known: set[Path] = set()
    for entry in store.list_manifest():
        path = Path(entry.source).resolve()
        known.add(path)
        if entry.status == MANIFEST_STATUS_OK:
            ok.add(path)
        elif entry.status == MANIFEST_STATUS_FAILED:
            failed.add(path)
        elif entry.status == MANIFEST_STATUS_DUPLICATE:
            duplicates.add(path)

    # Indexes written before the files table: fall back to span sources.
    if not known:
        known = store.list_sources()
        ok = set(known)

    covered = ok | duplicates
    return CorpusCoverage(
        corpus=corpus,
        ingested=sorted(corpus_set & covered),
        missing=sorted(corpus_set - covered - failed),
        extra=sorted(known - corpus_set),
        failed=sorted(corpus_set & failed),
        duplicates=sorted(corpus_set & duplicates),
    )


def corpus_coverage_for(
    settings: Settings,
    *,
    store: SpanStore | None = None,
) -> CorpusCoverage:
    """Corpus coverage using `settings.store_backend` (or a warmed `store`)."""
    active = store if store is not None else open_store(settings)
    return corpus_coverage(settings.raw_docs_dir, store=active)


def format_coverage(coverage: CorpusCoverage) -> str:
    lines = [
        f"{len(coverage.ingested)} of {len(coverage.corpus)} corpus files are in the index."
    ]
    if coverage.missing:
        lines.append(f"{len(coverage.missing)} have not been ingested.")
    else:
        lines.append("Every corpus file has at least one stored chunk or duplicate marker.")
    if coverage.failed:
        lines.append(f"{len(coverage.failed)} failed:")
        lines.extend(f"- {_display_path(path)}" for path in coverage.failed[:12])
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
        chunks.append("\n\n".join(chosen))
        if end >= len(blocks):
            break
        back = end
        tail = 0
        while back > start + 1 and tail < overlap:
            back -= 1
            tail += len(blocks[back]) + 2
        start = back if back > start else start + 1
    return chunks


def missing_lines(content: str, chunks: list[str]) -> list[str]:
    """Non-empty page lines that no chunk carries in full."""
    have: set[str] = set()
    for chunk in chunks:
        have.update(line.strip() for line in chunk.splitlines() if line.strip())
    return [
        line.strip()
        for line in content.splitlines()
        if line.strip() and line.strip() not in have
    ]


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
    ):
        self.settings = settings
        _activate_packs(settings)
        self.paths = list(paths) if paths else []
        self.reader = reader
        self.embeddings = (
            embeddings if embeddings is not None else LocalEmbeddings(settings)
        )
        self.store: SpanStore = (
            store if store is not None else open_store(settings)
        )
        self._stamp = json.dumps(
            index_stamp_for(settings), sort_keys=True, default=str
        )
        self._needle_policy = None

    def chunk_page(self, page: dict) -> list[dict] | None:
        """Pack the page into windows. None means a line never landed in a chunk."""
        content = normalize_text(str(page.get("content") or ""))
        blocks = [block.strip() for block in content.split("\n\n") if block.strip()]
        texts = pack_blocks(
            blocks, self.settings.chunk_size, self.settings.chunk_overlap
        )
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
        return [
            {
                "path": source,
                "page_number": page["page_number"],
                "ordinal": ordinal,
                "chunk": text,
                "role": infer_role(text),
                "id": span_id(source, page["page_number"], ordinal, text),
            }
            for ordinal, text in enumerate(texts)
        ]

    def upsert(self, chunks: list[dict]) -> int:
        """Embed and write chunks in fixed batches. Skip ids already present (dedup)."""
        if not chunks:
            return 0
        ids = [chunk["id"] for chunk in chunks]
        existing = self.store.existing_ids(ids)
        fresh = [chunk for chunk in chunks if chunk["id"] not in existing]
        if not fresh:
            return 0
        batch_size = max(1, int(self.settings.ingest_batch_size))
        written = 0
        for start in range(0, len(fresh), batch_size):
            batch = fresh[start : start + batch_size]
            vectors = self.embeddings.embed_documents(
                [chunk["chunk"] for chunk in batch]
            )
            written += self.store.upsert(batch, vectors)
        return written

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
            needles_for_chunk_dicts(chunks, self._needle_policy_cached())
        )

    def _duplicate_still_valid(self, entry: FileManifest, sha256: str) -> bool:
        """True when a duplicate row still points at an ok canonical with the same hash."""
        if entry.status != MANIFEST_STATUS_DUPLICATE:
            return False
        if not entry.duplicate_of:
            return False
        canonical = self.store.get_manifest(entry.duplicate_of)
        return (
            canonical is not None
            and canonical.status == MANIFEST_STATUS_OK
            and canonical.sha256 == sha256
            and canonical.sha256 == entry.sha256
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
            )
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
    ) -> int:
        files = corpus_files(self.settings.raw_docs_dir, self.paths)
        self._needle_policy = None
        if rebuild:
            self.store.rebuild()
        else:
            self._require_matching_stamp()
        written = 0
        for index, file in enumerate(files, 1):
            if on_status is not None:
                on_status(f"Ingesting {index} of {len(files)}: {file.name}")
            source = normalize_source(file)
            try:
                sha256, mtime, size = file_fingerprint(file)
            except Exception as exc:
                self._mark_failed(
                    source=source,
                    sha256="",
                    mtime=0.0,
                    size=0,
                    error=f"fingerprint: {exc}",
                    label=str(file),
                )
                continue

            max_bytes = int(getattr(self.settings, "ingest_max_file_bytes", 0) or 0)
            if max_bytes > 0 and size > max_bytes:
                self._mark_failed(
                    source=source,
                    sha256=sha256,
                    mtime=mtime,
                    size=size,
                    error=f"file too large: {size} bytes > {max_bytes}",
                    label=str(file),
                )
                continue

            existing = self.store.get_manifest(source)
            # Skip unchanged ok / still-valid duplicates. Failed rows always retry.
            if (
                existing is not None
                and existing.sha256 == sha256
                and existing.stamp == self._stamp
            ):
                if existing.status == MANIFEST_STATUS_OK:
                    continue
                if existing.status == MANIFEST_STATUS_DUPLICATE and self._duplicate_still_valid(
                    existing, sha256
                ):
                    continue

            canonical = self.store.find_manifest_by_sha256(sha256)
            if canonical is not None and canonical.source != source:
                self._clear_source_content(source)
                self._write_manifest(
                    source=source,
                    sha256=sha256,
                    mtime=mtime,
                    size=size,
                    status=MANIFEST_STATUS_DUPLICATE,
                    duplicate_of=canonical.source,
                    doc_date=datetime.fromtimestamp(mtime, tz=timezone.utc).date().isoformat(),
                )
                continue

            reader_id = ""
            fallback_from = ""
            try:
                if self.reader is read_document:
                    def _on_reader(rid: str, *, _index=index, _name=file.name) -> None:
                        if on_status is not None:
                            on_status(
                                f"Ingesting {_index} of {len(files)}: {_name} [{rid}]"
                            )

                    doc = read_mill_document(
                        Path(source),
                        readers_raw=",".join(self.settings.readers),
                        disable_raw=",".join(self.settings.readers_disable),
                        fallback=self.settings.pdf_reader_fallback,
                        on_reader=_on_reader,
                    )
                    pages = mill_document_to_pages(doc)
                    reader_id = doc.reader_id
                    fallback_from = doc.fallback_from
                    if on_status is not None:
                        suffix = (
                            f" [{reader_id} fallback from {fallback_from}]"
                            if fallback_from
                            else f" [{reader_id}]"
                        )
                        on_status(
                            f"Ingesting {index} of {len(files)}: {file.name}{suffix}"
                        )
                else:
                    pages = self.reader(Path(source))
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

            pages = strip_running_headers_footers(pages)
            packaged: list[dict] = []
            packaging_failed = False
            for page in pages:
                if not str(page.get("content") or "").strip():
                    continue
                chunks = self.chunk_page(page)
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

            try:
                wrote = self.sync_file(packaged) if packaged else 0
                if not packaged:
                    self._clear_source_content(source)
                written += wrote
            except Exception as exc:
                self._mark_failed(
                    source=source,
                    sha256=sha256,
                    mtime=mtime,
                    size=size,
                    error=f"upsert: {exc}",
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
            )
        self.store.finalize_ingest()
        self.store.write_stamp(self._stamp)
        return written


def ingest(
    settings: Settings,
    rebuild: bool = False,
    paths: Sequence[str | Path] | None = None,
    reader: Callable[[Path], list[dict]] = read_document,
    on_status: Callable[[str], None] | None = None,
    *,
    embeddings: LocalEmbeddings | None = None,
    store: SpanStore | None = None,
) -> int:
    """Index documents. Return number of chunks written.

    If rebuild=True, wipe the existing store first.
    `paths` limits the run to those files. An empty list indexes `settings.raw_docs_dir`.
    """
    return Ingestor(
        settings, paths, reader, embeddings=embeddings, store=store
    ).run(rebuild, on_status=on_status)
