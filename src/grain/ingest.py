"""Ingest: load docs → chunk → embed → persist vector store.

Suggested path (you may diverge):
1. Find PDF/TXT/MD under settings.raw_docs_dir
2. Extract text (start with one PDF; handle corrupt files without dying)
3. Chunk with overlap
4. Embed via LocalEmbeddings
5. Write to settings.chroma_dir (or your store)

Prove: chunk count > 0 and store exists on disk (docs/PLAN.md step 4).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from pypdf import PdfReader

from mill.config import Settings
from grain.embeddings import LocalEmbeddings
from grain.spans import normalize_source, span_id


def corpus_files(
    raw_docs_dir: Path,
    paths: Sequence[str | Path] | None = None,
) -> list[Path]:
    """Every PDF under `raw_docs_dir`, or just `paths` when that list is non-empty."""
    if not paths:
        return sorted(path for path in raw_docs_dir.glob("**/*.pdf") if path.is_file())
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
    chroma_dir: Path,
    collection_name: str,
) -> CorpusCoverage:
    """PDFs on disk compared with `source` paths stored in the collection."""
    corpus = sorted(path.resolve() for path in corpus_files(raw_docs_dir))
    stored = _stored_sources(chroma_dir, collection_name)
    corpus_set = set(corpus)
    ingested = sorted(corpus_set & stored)
    return CorpusCoverage(
        corpus=corpus,
        ingested=ingested,
        missing=sorted(corpus_set - stored),
        extra=sorted(stored - corpus_set),
    )


def format_coverage(coverage: CorpusCoverage) -> str:
    lines = [
        f"{len(coverage.ingested)} of {len(coverage.corpus)} corpus PDFs are in the index."
    ]
    if coverage.missing:
        lines.append(f"{len(coverage.missing)} have not been ingested.")
    else:
        lines.append("Every corpus PDF has at least one stored chunk.")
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
    return [line.strip() for line in content.splitlines() if line.strip() and line.strip() not in have]


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(Path(__file__).resolve().parents[2]))
    except ValueError:
        return str(path)


def _stored_sources(chroma_dir: Path, collection_name: str) -> set[Path]:
    if not chroma_dir.exists():
        return set()
    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    try:
        collection = client.get_collection(collection_name, embedding_function=None)
    except Exception:
        return set()
    root = Path(__file__).resolve().parents[2]
    sources: set[Path] = set()
    for meta in collection.get(include=["metadatas"])["metadatas"]:
        raw = (meta or {}).get("source")
        if not raw:
            continue
        path = Path(raw)
        sources.add(path.resolve() if path.is_absolute() else (root / path).resolve())
    return sources


def _ocr_tools_available() -> bool:
    return shutil.which("pdftoppm") is not None and shutil.which("tesseract") is not None


def _ocr_page(path: Path, page_number: int) -> str:
    """Rasterize one 1-based page and read it with Tesseract."""
    with tempfile.TemporaryDirectory() as tmp:
        prefix = str(Path(tmp) / "page")
        subprocess.run(
            [
                "pdftoppm",
                "-f",
                str(page_number),
                "-l",
                str(page_number),
                "-png",
                "-r",
                "200",
                str(path),
                prefix,
            ],
            check=True,
            capture_output=True,
        )
        images = sorted(Path(tmp).glob("page*.png"))
        if not images:
            return ""
        result = subprocess.run(
            ["tesseract", str(images[0]), "stdout", "-l", "eng"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout


def read_pdf(path: Path) -> list[dict]:
    """Pages from one PDF. Swap this function to change the PDF library.

    Each page is ``{"path", "page_number", "content"}``. ``page_number`` is 1-based.
    Empty pages are omitted. A page with no embedded text is read with Tesseract
    when ``pdftoppm`` and ``tesseract`` are on ``PATH``.
    """
    reader = PdfReader(str(path))
    pages = []
    ocr_available = _ocr_tools_available()
    warned = False
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        page_number = index + 1
        if not text.strip():
            if not ocr_available:
                if not warned:
                    print(f"skip ocr {path}: pdftoppm or tesseract not installed")
                    warned = True
                continue
            try:
                text = _ocr_page(path, page_number)
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f"skip ocr {path} page {page_number}: {exc}")
                continue
        if not text.strip():
            continue
        pages.append({
            "path": normalize_source(path),
            "page_number": page_number,
            "content": text,
        })
    return pages


class Ingestor:
    def __init__(
        self,
        settings: Settings,
        paths: Sequence[str | Path] | None = None,
        reader: Callable[[Path], list[dict]] = read_pdf,
        embeddings: LocalEmbeddings | None = None,
    ):
        self.settings = settings
        self.paths = list(paths) if paths else []
        self.reader = reader
        self.embeddings = embeddings if embeddings is not None else LocalEmbeddings(settings)
        self.chroma = chromadb.PersistentClient(
            path=str(settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = None
    def _open_collection(self, rebuild: bool) -> None:
        self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        if rebuild:
            try:
                self.chroma.delete_collection(self.settings.collection_name)
            except ValueError:
                pass
        self.collection = self.chroma.get_or_create_collection(
            name=self.settings.collection_name,
            embedding_function=None,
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
        texts = pack_blocks(blocks, self.settings.chunk_size, self.settings.chunk_overlap)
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

    def _ids_for_source(self, source: str) -> list[str]:
        if self.collection is None:
            return []
        try:
            found = self.collection.get(where={"source": source}, include=[])
        except Exception:
            return []
        return list(found.get("ids") or [])

    def upsert(self, chunks: list[dict]) -> int:
        """Embed and write chunks. Skip ids already present (dedup)."""
        if not chunks or self.collection is None:
            return 0
        ids = [chunk["id"] for chunk in chunks]
        existing = set()
        try:
            found = self.collection.get(ids=ids, include=[])
            existing = set(found.get("ids") or [])
        except Exception:
            existing = set()
        fresh = [chunk for chunk in chunks if chunk["id"] not in existing]
        if not fresh:
            return 0
        vectors = self.embeddings.embed_documents([chunk["chunk"] for chunk in fresh])
        self.collection.upsert(
            ids=[chunk["id"] for chunk in fresh],
            documents=[chunk["chunk"] for chunk in fresh],
            metadatas=[
                {
                    "source": chunk["path"],
                    "page": int(chunk["page_number"]),
                    "ordinal": int(chunk["ordinal"]),
                }
                for chunk in fresh
            ],
            embeddings=vectors,
        )
        return len(fresh)

    def sync_file(self, chunks: list[dict]) -> int:
        """Drop orphaned ids for this source, then upsert only new hashed ids."""
        if not chunks or self.collection is None:
            return 0
        source = chunks[0]["path"]
        new_ids = {chunk["id"] for chunk in chunks}
        orphans = [cid for cid in self._ids_for_source(source) if cid not in new_ids]
        if orphans:
            self.collection.delete(ids=orphans)
        return self.upsert(chunks)

    def run(
        self,
        rebuild: bool = False,
        on_status: Callable[[str], None] | None = None,
    ) -> int:
        files = corpus_files(self.settings.raw_docs_dir, self.paths)
        self._open_collection(rebuild)
        written = 0
        for index, file in enumerate(files, 1):
            if on_status is not None:
                on_status(f"Ingesting {index} of {len(files)}: {file.name}")
            try:
                pages = self.reader(file.resolve() if hasattr(file, "resolve") else file)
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
        return written


def ingest(
    settings: Settings,
    rebuild: bool = False,
    paths: Sequence[str | Path] | None = None,
    reader: Callable[[Path], list[dict]] = read_pdf,
    on_status: Callable[[str], None] | None = None,
    *,
    embeddings: LocalEmbeddings | None = None,
) -> int:
    """Index documents. Return number of chunks written.

    If rebuild=True, wipe the existing store first.
    `paths` limits the run to those files. An empty list indexes `settings.raw_docs_dir`.
    `reader` turns one file into pages. The default is `read_pdf`.
    Pass warmed `embeddings` from Mill to avoid reloading the model.
    """
    return Ingestor(settings, paths, reader, embeddings=embeddings).run(
        rebuild, on_status=on_status
    )
