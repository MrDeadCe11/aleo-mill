"""Rebuild runs the PDF reader bakeoff, then indexes chosen flour from shadows."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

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
from grain.store import open_store_for_write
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
            store = open_store_for_write(settings)
            wrote = Ingestor(
                settings, embeddings=_StubEmbeddings(), store=store
            ).run(rebuild=True)
            report = latest_diff_report(settings=settings)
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
            self.assertEqual(reads, ["bake_a:extra.pdf", "bake_b:extra.pdf"])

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
            rev = ReaderReview()
            set_file_review(
                rev,
                pdf,
                prefer="bake_pref_b",
                tags=["ok"],
                raw_docs_dir=settings.raw_docs_dir,
            )
            store = open_store_for_write(settings)
            save_review(rev, settings)
            self.assertEqual(review_path(settings).name, "state.db")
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
                1,
                prefer="bake_page_b",
                raw_docs_dir=settings.raw_docs_dir,
            )
            set_page_review(
                rev,
                pdf,
                2,
                prefer="bake_page_a",
                raw_docs_dir=settings.raw_docs_dir,
            )
            store = open_store_for_write(settings)
            save_review(rev, settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=True
            )
            texts = " ".join(str(row["text"]) for row in store.iter_spans())
            self.assertIn("Beta page one", texts)
            self.assertIn("Alpha page two", texts)
            self.assertNotIn("Alpha page one", texts)
            self.assertNotIn("Beta page two", texts)
            set_page_review(
                rev,
                pdf,
                2,
                prefer="bake_page_b",
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(rev, settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            texts = " ".join(str(row["text"]) for row in store.iter_spans())
            self.assertIn("Beta page one", texts)
            self.assertIn("Beta page two", texts)
            self.assertNotIn("Alpha page two", texts)
            set_page_review(
                rev,
                pdf,
                2,
                prefer="",
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(rev, settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            texts = " ".join(str(row["text"]) for row in store.iter_spans())
            self.assertIn("Alpha page two", texts)
            self.assertNotIn("Beta page two", texts)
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
            store = open_store_for_write(settings)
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
            save_review(rev, settings)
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
            assert spans_tbl is not None
            self.assertGreaterEqual(len(spans_tbl.list_versions()), 1)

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
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=True
            )
            keep_source = normalize_source(keep)
            dup_source = normalize_source(dup)
            shared = sidecar_path(settings, "bake_dup_a", keep_source)
            self.assertEqual(shared, sidecar_path(settings, "bake_dup_a", dup_source))
            self.assertTrue(shared.is_file())
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            self.assertTrue(sidecar_path(settings, "bake_dup_a", keep_source).is_file())
            self.assertEqual(
                sidecar_path(settings, "bake_dup_a", keep_source),
                sidecar_path(settings, "bake_dup_a", dup_source),
            )
            self.assertTrue(
                sidecar_path(settings, "bake_dup_a", normalize_source(keep)).is_file()
            )

    def test_rebuild_bakeoff_skips_skip_index_and_oversized_before_extract(self) -> None:
        reads: list[str] = []
        register_reader(
            _CountingPdfReader("bake_skip_a", {1: "Alpha skip lockout."}, reads)
        )
        register_reader(
            _CountingPdfReader("bake_skip_b", {1: "Beta skip lockout."}, reads)
        )
        self.addCleanup(unregister_reader, "bake_skip_a")
        self.addCleanup(unregister_reader, "bake_skip_b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = replace(
                _settings(root, ("bake_skip_a", "bake_skip_b")),
                ingest_max_file_bytes=20,
            )
            keep = settings.raw_docs_dir / "keep.pdf"
            skipped = settings.raw_docs_dir / "skipped.pdf"
            huge = settings.raw_docs_dir / "huge.pdf"
            keep.write_bytes(b"%PDF-1.4\n")
            skipped.write_bytes(b"%PDF-1.4s\n")
            huge.write_bytes(b"%PDF-1.4\n" + b"x" * 40)
            review = ReaderReview()
            set_file_review(
                review,
                skipped,
                tags=["skip_index"],
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(review, settings)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=True
            )
            self.assertEqual(
                sorted(reads),
                ["bake_skip_a:keep.pdf", "bake_skip_b:keep.pdf"],
            )
            self.assertFalse(
                sidecar_path(settings, "bake_skip_a", normalize_source(skipped)).is_file()
            )
            self.assertFalse(
                sidecar_path(settings, "bake_skip_a", normalize_source(huge)).is_file()
            )

    def test_rebuild_bakeoff_disabled_prefer_indexes_enabled_reader(self) -> None:
        reads: list[str] = []
        register_reader(
            _CountingPdfReader("bake_dis_a", {1: "Alpha disabled bakeoff."}, reads)
        )
        register_reader(
            _CountingPdfReader("bake_dis_b", {1: "Beta disabled bakeoff."}, reads)
        )
        register_reader(
            _CountingPdfReader("bake_dis_c", {1: "Gamma disabled bakeoff."}, reads)
        )
        self.addCleanup(unregister_reader, "bake_dis_a")
        self.addCleanup(unregister_reader, "bake_dis_b")
        self.addCleanup(unregister_reader, "bake_dis_c")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = replace(
                _settings(root, ("bake_dis_a", "bake_dis_b", "bake_dis_c")),
                readers_disable=("bake_dis_b",),
            )
            pdf = settings.raw_docs_dir / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            rev = ReaderReview()
            set_file_review(
                rev,
                pdf,
                prefer="bake_dis_b",
                tags=["ok"],
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(rev, settings)
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=True
            )
            manifest = store.get_manifest(normalize_source(pdf))
            assert manifest is not None
            self.assertNotEqual(manifest.reader, "bake_dis_b")
            self.assertNotIn("bake_dis_b:manual.pdf", reads)
            self.assertTrue(any(item.endswith(":manual.pdf") for item in reads))

    def test_skip_and_size_apply_before_parse_cache_reuse(self) -> None:
        reads: list[str] = []
        register_reader(
            _CountingPdfReader("bake_reuse_a", {1: "Alpha reuse lockout."}, reads)
        )
        self.addCleanup(unregister_reader, "bake_reuse_a")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = replace(
                _settings(root, ("bake_reuse_a",)),
                pdf_reader_fallback="",
            )
            pdf = settings.raw_docs_dir / "keep.pdf"
            pdf.write_bytes(b"%PDF-1.4 keep\n")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=True
            )
            self.assertTrue(reads)
            reads.clear()
            review = ReaderReview()
            set_file_review(
                review,
                pdf,
                tags=["skip_index"],
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(review, settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            self.assertEqual(reads, [])
            from grain.store import MANIFEST_STATUS_SKIPPED

            manifest = store.get_manifest(normalize_source(pdf))
            assert manifest is not None
            self.assertEqual(manifest.status, MANIFEST_STATUS_SKIPPED)

            clear_review = ReaderReview()
            save_review(clear_review, settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            reads.clear()
            capped = replace(settings, ingest_max_file_bytes=4)
            Ingestor(capped, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            self.assertEqual(reads, [])
            failed = store.get_manifest(normalize_source(pdf))
            assert failed is not None
            self.assertIn("bytes", str(failed.error or "").lower())

    def test_incremental_compares_changed_pdf_and_skips_unchanged(self) -> None:
        reads: list[str] = []
        register_reader(
            _CountingPdfReader("bake_chg_a", {1: "Alpha changed lockout."}, reads)
        )
        register_reader(
            _CountingPdfReader("bake_chg_b", {1: "Beta changed lockout."}, reads)
        )
        self.addCleanup(unregister_reader, "bake_chg_a")
        self.addCleanup(unregister_reader, "bake_chg_b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, ("bake_chg_a", "bake_chg_b"))
            pdf = settings.raw_docs_dir / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=True
            )
            reads.clear()
            pdf.write_bytes(b"%PDF-1.4\n%changed\n")
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            self.assertEqual(reads, ["bake_chg_a:manual.pdf", "bake_chg_b:manual.pdf"])

    def test_failsafe_indexes_peer_when_primary_drops_page(self) -> None:
        reads: list[str] = []
        register_reader(
            _CountingPdfReader("bake_drop_a", {1: "Alpha page one lockout."}, reads)
        )
        register_reader(
            _CountingPdfReader(
                "bake_drop_b",
                {1: "Alpha page one lockout.", 2: "Peer page two lockout procedure."},
                reads,
            )
        )
        register_reader(
            _CountingPdfReader(
                "bake_drop_c",
                {1: "Alpha page one lockout.", 2: "Peer page two lockout procedure."},
                reads,
            )
        )
        self.addCleanup(unregister_reader, "bake_drop_a")
        self.addCleanup(unregister_reader, "bake_drop_b")
        self.addCleanup(unregister_reader, "bake_drop_c")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = replace(
                _settings(root, ("bake_drop_a", "bake_drop_b", "bake_drop_c")),
                compare_all_readers=True,
            )
            pdf = settings.raw_docs_dir / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=True
            )
            texts = " ".join(str(row["text"]) for row in store.iter_spans())
            self.assertIn("Peer page two", texts)

            rev = ReaderReview()
            set_file_review(
                rev,
                pdf,
                prefer="bake_drop_a",
                tags=["ok"],
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(rev, settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            texts = " ".join(str(row["text"]) for row in store.iter_spans())
            self.assertNotIn("Peer page two", texts)
            self.assertIn("Alpha page one", texts)

    def test_incremental_bakeoff_keeps_corpus_report_and_retries_failed(self) -> None:
        from grain.compare import load_diff_rows
        from grain.store import MANIFEST_STATUS_FAILED

        reads: list[str] = []
        register_reader(
            _CountingPdfReader("bake_rep_a", {1: "Alpha report lockout."}, reads)
        )
        register_reader(
            _CountingPdfReader("bake_rep_b", {1: "Beta report lockout."}, reads)
        )
        self.addCleanup(unregister_reader, "bake_rep_a")
        self.addCleanup(unregister_reader, "bake_rep_b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, ("bake_rep_a", "bake_rep_b"))
            first = settings.raw_docs_dir / "one.pdf"
            first.write_bytes(b"%PDF-1.4 one\n")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=True
            )
            report = latest_diff_report(settings=settings)
            self.assertIsNotNone(report)
            assert report is not None
            sources = {
                str(row.get("source") or "")
                for row in load_diff_rows(report)
                if row.get("kind") == "metrics"
            }
            self.assertTrue(any(src.endswith("one.pdf") for src in sources))

            extra = settings.raw_docs_dir / "two.pdf"
            extra.write_bytes(b"%PDF-1.4 two\n")
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            report = latest_diff_report(settings=settings)
            self.assertIsNotNone(report)
            assert report is not None
            sources = {
                str(row.get("source") or "")
                for row in load_diff_rows(report)
                if row.get("kind") == "metrics"
            }
            self.assertTrue(any(src.endswith("one.pdf") for src in sources))
            self.assertTrue(any(src.endswith("two.pdf") for src in sources))

            failed = store.get_manifest(normalize_source(first))
            assert failed is not None
            store.upsert_manifest(
                replace(failed, status=MANIFEST_STATUS_FAILED, error="forced")
            )
            before = latest_diff_report(settings=settings)
            assert before is not None
            before_ts = load_diff_rows(before)[0]["ts"]
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=False
            )
            after = latest_diff_report(settings=settings)
            self.assertIsNotNone(after)
            assert after is not None
            self.assertNotEqual(load_diff_rows(after)[0]["ts"], before_ts)
            retried = store.get_manifest(normalize_source(first))
            assert retried is not None
            self.assertEqual(retried.status, "ok")

    def test_failsafe_keeps_primary_when_only_one_peer_ran(self) -> None:
        reads: list[str] = []
        register_reader(
            _CountingPdfReader("bake_one_a", {1: "Alpha page one lockout."}, reads)
        )
        register_reader(
            _CountingPdfReader(
                "bake_one_b",
                {1: "Alpha page one lockout.", 2: "Peer page two lockout procedure."},
                reads,
            )
        )
        self.addCleanup(unregister_reader, "bake_one_a")
        self.addCleanup(unregister_reader, "bake_one_b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, ("bake_one_a", "bake_one_b"))
            pdf = settings.raw_docs_dir / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_StubEmbeddings(), store=store).run(
                rebuild=True
            )
            texts = " ".join(str(row["text"]) for row in store.iter_spans())
            self.assertIn("Alpha page one", texts)
            self.assertNotIn("Peer page two", texts)
            chosen = document_from_bakeoff_shadows(
                settings,
                normalize_source(pdf),
                readers_raw="bake_one_a,bake_one_b",
                disable_raw="",
            )
            self.assertIsNotNone(chosen)
            assert chosen is not None
            self.assertEqual(chosen.reader_id, "bake_one_a")
            self.assertNotEqual(chosen.fallback_from, chosen.reader_id)
