"""Ingest: load docs → chunk → embed → persist via SpanStore."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from grain.embeddings import LocalEmbeddings
from grain.readers import (
    SUPPORTED_EXTENSIONS,
    read_document,
    read_epub,
    read_pdf,
)
from grain.spans import normalize_source, span_id
from grain.store import SpanStore, open_store
from mill.config import Settings


def corpus_files(
    raw_docs_dir: Path,
    paths: Sequence[str | Path] | None = None,
) -> list[Path]:
    """Every supported doc under `raw_docs_dir`, or just `paths`."""
    if not paths:
        return sorted(
            path
            for path in raw_docs_dir.glob("**/*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        candidates = [path] if path.is_absolute() else [path, raw_docs_dir / path]
        match = next((candidate for candidate in candidates if candidate.is_file()), None)
        if match is None:
            raise FileNotFoundError(raw)
        files.append(match)
    return files


@dataclass(frozen=True)
class CorpusCoverage:
    corpus: list[Path]
    ingested: list[Path]
    missing: list[Path]
    extra: list[Path]


def corpus_coverage(
    raw_docs_dir: Path,
    *,
    store: SpanStore | None = None,
) -> CorpusCoverage:
    """Files on disk compared with `source` paths stored in the active index."""
    corpus = sorted(path.resolve() for path in corpus_files(raw_docs_dir))
    stored = store.list_sources() if store is not None else set()
    corpus_set = set(corpus)
    ingested = sorted(corpus_set & stored)
    return CorpusCoverage(
        corpus=corpus,
        ingested=ingested,
        missing=sorted(corpus_set - stored),
        extra=sorted(stored - corpus_set),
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
        lines.append("Every corpus file has at least one stored chunk.")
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
        self.paths = list(paths) if paths else []
        self.reader = reader
        self.embeddings = (
            embeddings if embeddings is not None else LocalEmbeddings(settings)
        )
        self.store: SpanStore = (
            store if store is not None else open_store(settings)
        )

    def load_documents(self) -> list[dict]:
        documents = []
        for file in corpus_files(self.settings.raw_docs_dir, self.paths):
            try:
                documents.extend(self.reader(file))
            except Exception as exc:
                print(f"skip {file}: {exc}")
                continue
        return documents

    def chunk_page(self, page: dict) -> list[dict] | None:
        """Pack the page into windows. None means a line never landed in a chunk."""
        content = page["content"]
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
                "id": span_id(source, page["page_number"], ordinal, text),
            }
            for ordinal, text in enumerate(texts)
        ]

    def upsert(self, chunks: list[dict]) -> int:
        """Embed and write chunks. Skip ids already present (dedup)."""
        if not chunks:
            return 0
        ids = [chunk["id"] for chunk in chunks]
        existing = self.store.existing_ids(ids)
        fresh = [chunk for chunk in chunks if chunk["id"] not in existing]
        if not fresh:
            return 0
        vectors = self.embeddings.embed_documents([chunk["chunk"] for chunk in fresh])
        return self.store.upsert(fresh, vectors)

    def sync_file(self, chunks: list[dict]) -> int:
        """Drop orphaned ids for this source, then upsert only new hashed ids."""
        if not chunks:
            return 0
        source = chunks[0]["path"]
        new_ids = {chunk["id"] for chunk in chunks}
        orphans = [cid for cid in self.store.ids_for_source(source) if cid not in new_ids]
        if orphans:
            self.store.delete_ids(orphans)
        return self.upsert(chunks)

    def run(
        self,
        rebuild: bool = False,
        on_status: Callable[[str], None] | None = None,
    ) -> int:
        files = corpus_files(self.settings.raw_docs_dir, self.paths)
        if rebuild:
            self.store.rebuild()
        written = 0
        for index, file in enumerate(files, 1):
            if on_status is not None:
                on_status(f"Ingesting {index} of {len(files)}: {file.name}")
            try:
                pages = self.reader(
                    file.resolve() if hasattr(file, "resolve") else file
                )
            except Exception as exc:
                print(f"skip {file}: {exc}")
                continue
            packaged: list[dict] = []
            for page in pages:
                chunks = self.chunk_page(page)
                if chunks is None:
                    packaged = []
                    break
                packaged.extend(chunks)
            if not packaged:
                continue
            written += self.sync_file(packaged)
        self.store.finalize_ingest()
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
