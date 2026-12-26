"""Rebuild runs the PDF reader bakeoff, then indexes chosen flour from shadows."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from grain.compare import document_from_bakeoff_shadows, latest_diff_report, sidecar_path
from grain.ingest import Ingestor
from grain.readers import MillDocument, MillItem, register_reader, unregister_reader
from grain.readers.review import (
    ReaderReview,
    review_path,
    save_review,
    set_file_review,
    set_page_review,
)
from grain.spans import normalize_source
from grain.store import LanceStore
from mill.config import Settings, load_settings


class _StubEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class _CountingPdfReader:
    extensions = frozenset({".pdf"})

    def __init__(self, reader_id: str, pages: dict[int, str], reads: list[str]) -> None:
        self.id = reader_id
        self._pages = pages
        self._reads = reads

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
        self._reads.append(f"{self.id}:{path.name}")
        items = tuple(
            MillItem(
                kind="paragraph",
                text=text,
                locator=page,
                locator_type="page",
            )
            for page, text in sorted(self._pages.items())
        )
        return MillDocument(
            source=normalize_source(path),
            reader_id=self.id,
            locator_type="page",
            items=items,
        )

    def unload(self) -> None:
        return None


def _settings(root: Path, readers: tuple[str, ...]) -> Settings:
    base = load_settings(dotenv_path=root / "synthetic.env")
    raw = root / "raw"
    lance = root / "lance"
    raw.mkdir(parents=True, exist_ok=True)
    lance.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        raw_docs_dir=raw,
        lance_dir=lance,
        collection_name="rebuild_bakeoff",
        store_backend="lance",
        reranker_model="",
        readers=readers,
        readers_disable=(),
        pdf_reader_fallback="",
        embedding_model="fake-embed",
        allow_external_calls=False,
    )


class RebuildBakeoffTests(unittest.TestCase):
    def test_rebuild_runs_all_readers_and_indexes_shadow_winner(self) -> None:
        reads: list[str] = []
        register_reader(
            _CountingPdfReader("bake_a", {1: "Alpha bakeoff lockout procedure."}, reads)
        )
        register_reader(
            _CountingPdfReader("bake_b", {1: "Beta bakeoff lockout procedure."}, reads)
        )
        self.addCleanup(unregister_reader, "bake_a")
        self.addCleanup(unregister_reader, "bake_b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, ("bake_a", "bake_b"))
            pdf = settings.raw_docs_dir / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            runs = root / "runs"
            runs.mkdir()
            store = LanceStore(settings.lance_dir, settings.collection_name)
            with patch("grain.compare.RUNS_DIR", runs):
                wrote = Ingestor(
                    settings, embeddings=_StubEmbeddings(), store=store
                ).run(rebuild=True)
                report = latest_diff_report(runs)
            self.assertGreater(wrote, 0)
            self.assertEqual(reads, ["bake_a:manual.pdf", "bake_b:manual.pdf"])
            source = normalize_source(pdf)
            self.assertTrue(sidecar_path(settings, "bake_a", source).is_file())
            self.assertTrue(sidecar_path(settings, "bake_b", source).is_file())
            self.assertIsNotNone(report)
            manifest = store.get_manifest(source)
            self.assertIsNotNone(manifest)
            assert manifest is not None
            self.assertEqual(manifest.reader, "bake_a")
            texts = [str(row["text"]) for row in store.iter_spans()]
            self.assertTrue(any("Alpha bakeoff" in text for text in texts))
            self.assertFalse(any("Beta bakeoff" in text for text in texts))

            reads.clear()
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            self.assertEqual(reads, [])

            extra = settings.raw_docs_dir / "extra.pdf"
            extra.write_bytes(b"%PDF-1.4\n%extra\n")
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            self.assertEqual(reads, ["bake_a:extra.pdf"])

    def test_rebuild_honors_review_prefer_from_shadows(self) -> None:
        reads: list[str] = []
        register_reader(
            _CountingPdfReader("bake_pref_a", {1: "Alpha prefer lockout procedure."}, reads)
        )
        register_reader(
            _CountingPdfReader("bake_pref_b", {1: "Beta prefer lockout procedure."}, reads)
        )
        self.addCleanup(unregister_reader, "bake_pref_a")
        self.addCleanup(unregister_reader, "bake_pref_b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, ("bake_pref_a", "bake_pref_b"))
            pdf = settings.raw_docs_dir / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            local_review = root / "readers.review.yaml"
            rev = ReaderReview()
            set_file_review(
                rev,
                pdf,
                prefer="bake_pref_b",
                tags=["ok"],
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(rev, local_review)
            self.assertEqual(review_path(settings), local_review)
            runs = root / "runs"
            runs.mkdir()
            store = LanceStore(settings.lance_dir, settings.collection_name)
            with patch("grain.compare.RUNS_DIR", runs):
                Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                    rebuild=True
                )
            self.assertEqual(
                reads, ["bake_pref_a:manual.pdf", "bake_pref_b:manual.pdf"]
            )
            manifest = store.get_manifest(normalize_source(pdf))
            assert manifest is not None
            self.assertEqual(manifest.reader, "bake_pref_b")
            texts = [str(row["text"]) for row in store.iter_spans()]
            self.assertTrue(any("Beta prefer" in text for text in texts))

    def test_rebuild_splices_page_prefers_from_shadows(self) -> None:
        reads: list[str] = []
        register_reader(
            _CountingPdfReader(
                "bake_page_a",
                {1: "Alpha page one lockout.", 2: "Alpha page two lockout."},
                reads,
            )
        )
        register_reader(
            _CountingPdfReader(
                "bake_page_b",
                {1: "Beta page one lockout.", 2: "Beta page two lockout."},
                reads,
            )
        )
        self.addCleanup(unregister_reader, "bake_page_a")
        self.addCleanup(unregister_reader, "bake_page_b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, ("bake_page_a", "bake_page_b"))
            pdf = settings.raw_docs_dir / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            local_review = root / "readers.review.yaml"
            rev = ReaderReview()
            set_file_review(
                rev,
                pdf,
                prefer="bake_page_a",
                tags=["ok"],
                raw_docs_dir=settings.raw_docs_dir,
            )
            set_page_review(
                rev,
                pdf,
                2,
                prefer="bake_page_b",
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(rev, local_review)
            runs = root / "runs"
            runs.mkdir()
            store = LanceStore(settings.lance_dir, settings.collection_name)
            with patch("grain.compare.RUNS_DIR", runs):
                Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                    rebuild=True
                )
            texts = " ".join(str(row["text"]) for row in store.iter_spans())
            self.assertIn("Alpha page one", texts)
            self.assertIn("Beta page two", texts)
            self.assertNotIn("Alpha page two", texts)
            self.assertNotIn("Beta page one", texts)
            chosen = document_from_bakeoff_shadows(
                settings,
                normalize_source(pdf),
                readers_raw="bake_page_a,bake_page_b",
                disable_raw="",
                prefer="bake_page_a",
                page_prefers={2: "bake_page_b"},
            )
            self.assertIsNotNone(chosen)
            assert chosen is not None
            self.assertEqual(
                [item.text for item in chosen.items],
                ["Alpha page one lockout.", "Beta page two lockout."],
            )

    def test_incremental_prefer_reindexes_from_shadows_and_prunes(self) -> None:
        reads: list[str] = []
        register_reader(
            _CountingPdfReader("bake_inc_a", {1: "Alpha incremental lockout."}, reads)
        )
        register_reader(
            _CountingPdfReader("bake_inc_b", {1: "Beta incremental lockout."}, reads)
        )
        self.addCleanup(unregister_reader, "bake_inc_a")
        self.addCleanup(unregister_reader, "bake_inc_b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, ("bake_inc_a", "bake_inc_b"))
            pdf = settings.raw_docs_dir / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            local_review = root / "readers.review.yaml"
            local_review.write_text("files: {}\n", encoding="utf-8")
            runs = root / "runs"
            runs.mkdir()
            store = LanceStore(settings.lance_dir, settings.collection_name)
            with patch("grain.compare.RUNS_DIR", runs):
                Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                    rebuild=True
                )
            texts = [str(row["text"]) for row in store.iter_spans()]
            self.assertTrue(any("Alpha incremental" in text for text in texts))
            rev = ReaderReview()
            set_file_review(
                rev,
                pdf,
                prefer="bake_inc_b",
                tags=["ok"],
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(rev, local_review)
            reads.clear()
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            self.assertEqual(reads, [])
            manifest = store.get_manifest(normalize_source(pdf))
            assert manifest is not None
            self.assertEqual(manifest.reader, "bake_inc_b")
            texts = [str(row["text"]) for row in store.iter_spans()]
            self.assertTrue(any("Beta incremental" in text for text in texts))
            self.assertFalse(any("Alpha incremental" in text for text in texts))
            spans_tbl = store._open_table()
            files_tbl = store._open_files()
            needles_tbl = store._open_needles()
            meta_tbl = store._open_meta()
            assert spans_tbl is not None
            self.assertEqual(len(spans_tbl.list_versions()), 1)
            if files_tbl is not None:
                self.assertEqual(len(files_tbl.list_versions()), 1)
            if needles_tbl is not None:
                self.assertEqual(len(needles_tbl.list_versions()), 1)
            if meta_tbl is not None:
                self.assertEqual(len(meta_tbl.list_versions()), 1)

    def test_incremental_ingest_drops_duplicate_shadows(self) -> None:
        reads: list[str] = []
        register_reader(
            _CountingPdfReader("bake_dup_a", {1: "Alpha duplicate lockout."}, reads)
        )
        register_reader(
            _CountingPdfReader("bake_dup_b", {1: "Beta duplicate lockout."}, reads)
        )
        self.addCleanup(unregister_reader, "bake_dup_a")
        self.addCleanup(unregister_reader, "bake_dup_b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, ("bake_dup_a", "bake_dup_b"))
            keep = settings.raw_docs_dir / "a-keep.pdf"
            dup = settings.raw_docs_dir / "b-dup.pdf"
            payload = b"%PDF-1.4\n%same\n"
            keep.write_bytes(payload)
            dup.write_bytes(payload)
            runs = root / "runs"
            runs.mkdir()
            store = LanceStore(settings.lance_dir, settings.collection_name)
            with patch("grain.compare.RUNS_DIR", runs):
                Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                    rebuild=True
                )
            dup_source = normalize_source(dup)
            leftover = sidecar_path(settings, "bake_dup_a", dup_source)
            leftover.parent.mkdir(parents=True, exist_ok=True)
            leftover.write_text("{}", encoding="utf-8")
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            self.assertFalse(leftover.is_file())
            self.assertTrue(
                sidecar_path(settings, "bake_dup_a", normalize_source(keep)).is_file()
            )
