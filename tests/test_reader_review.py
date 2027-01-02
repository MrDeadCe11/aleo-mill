"""Tests for Step 4 Phase 4: human reader review, sidecar/PDF viewer helpers, and ingest overrides."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from grain.compare import sidecar_path
from grain.ingest import Ingestor, corpus_coverage
from grain.readers import (
    MillDocument,
    MillItem,
    get_reader,
    read_mill_document,
    register_reader,
    unregister_reader,
)
from grain.readers.codec import document_to_dict
from grain.readers.review import (
    ReaderReview,
    clear_review,
    decision_for_row,
    effective_status_for_row,
    file_review_for,
    load_review,
    load_sidecar_view,
    load_suggestions,
    pdf_page_count,
    queue_stats,
    render_pdf_page_png,
    review_path,
    save_review,
    set_file_review,
    set_page_review,
    suggested_path,
    suggestion_for_row,
)
from grain.spans import normalize_source
from grain.store import MANIFEST_STATUS_OK, MANIFEST_STATUS_SKIPPED
from mill.config import Settings, load_settings
from tests.helpers import synthetic_pdf


class _StubEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class _FakePdfReader:
    extensions = frozenset({".pdf"})

    def __init__(self, reader_id: str, pages: dict[int, str]) -> None:
        self.id = reader_id
        self._pages = pages

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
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


def _temp_settings(root: Path) -> Settings:
    base = load_settings(dotenv_path=root / "synthetic.env")
    raw = root / "raw"
    lance = root / "lance"
    raw.mkdir(parents=True, exist_ok=True)
    lance.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        raw_docs_dir=raw,
        lance_dir=lance,
        collection_name="review_test",
        store_backend="lance",
        reranker_model="",
    )


class ReaderReviewTests(unittest.TestCase):
    def test_review_yaml_roundtrip_and_key_matching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            pdf = raw_dir / "niosh" / "sample.pdf"
            pdf.parent.mkdir(parents=True, exist_ok=True)
            pdf.write_bytes(b"%PDF-1.4\n")
            yaml_path = root / "readers.review.yaml"

            rev = ReaderReview()
            key = set_file_review(
                rev,
                pdf,
                prefer="docling",
                tags=["ok", "Layout Fail"],
                notes="clean tables",
                raw_docs_dir=raw_dir,
            )
            self.assertEqual(key, "niosh/sample.pdf")
            set_page_review(
                rev,
                pdf,
                5,
                prefer="marker",
                tags=["ok"],
                notes="diagram labels",
                raw_docs_dir=raw_dir,
            )
            save_review(rev, yaml_path)

            loaded = load_review(yaml_path)
            entry = file_review_for(loaded, str(pdf), raw_docs_dir=raw_dir)
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertEqual(entry.prefer, "docling")
            self.assertEqual(entry.tags, ("ok", "layout_fail"))
            self.assertEqual(entry.notes, "clean tables")
            self.assertEqual(entry.pages[5].prefer, "marker")
            self.assertEqual(entry.pages[5].notes, "diagram labels")

            self.assertIsNotNone(
                file_review_for(loaded, "niosh/sample.pdf", raw_docs_dir=raw_dir)
            )

            # Clear page only preserves file override
            self.assertTrue(clear_review(loaded, pdf, page=5, raw_docs_dir=raw_dir))
            self.assertNotIn(5, loaded.files[key].pages)
            self.assertEqual(loaded.files[key].prefer, "docling")

            # Clear file removes empty entry
            self.assertTrue(clear_review(loaded, pdf, raw_docs_dir=raw_dir))
            self.assertNotIn(key, loaded.files)

    def test_queue_stats_and_file_level_inheritance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            pdf = raw_dir / "doc.pdf"
            rows = [
                {"kind": "file_flag", "source": str(pdf), "page": None, "reasons": ["char_delta"]},
                {"kind": "page_flag", "source": str(pdf), "page": 1, "reasons": ["char_delta"]},
                {"kind": "page_flag", "source": str(pdf), "page": 2, "reasons": ["empty_page"]},
            ]
            rev = ReaderReview()
            stats0 = queue_stats(rows, rev, raw_docs_dir=raw_dir)
            self.assertEqual(stats0.total_flagged, 3)
            self.assertEqual(stats0.pending, 3)
            self.assertEqual(stats0.pending_files, 1)
            self.assertEqual(stats0.pending_pages, 2)

            # Page-level decision resolves only page 2
            set_page_review(rev, pdf, 2, prefer="marker", tags=["ok"], raw_docs_dir=raw_dir)
            is_rev, label = effective_status_for_row(rev, rows[2], raw_docs_dir=raw_dir)
            self.assertTrue(is_rev)
            self.assertIn("prefer:marker", label)
            stats1 = queue_stats(rows, rev, raw_docs_dir=raw_dir)
            self.assertEqual(stats1.pending, 2)

            # File-level decision resolves file + inherits to unreviewed pages
            set_file_review(rev, pdf, prefer="docling", tags=["ok"], raw_docs_dir=raw_dir)
            is_rev_p1, label_p1 = effective_status_for_row(rev, rows[1], raw_docs_dir=raw_dir)
            self.assertTrue(is_rev_p1)
            self.assertTrue(label_p1.startswith("file:"))
            self.assertFalse(decision_for_row(rev, rows[1], raw_docs_dir=raw_dir).is_set)
            stats2 = queue_stats(rows, rev, raw_docs_dir=raw_dir)
            self.assertEqual(stats2.pending, 0)
            self.assertEqual(stats2.preferred_files, 1)

    def test_load_suggestions_phase3_slot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _temp_settings(Path(tmp))
            self.assertEqual(load_suggestions(settings), {})
            pdf = settings.raw_docs_dir / "a.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            from grain.readers.review import save_suggestions

            save_suggestions(
                settings,
                [
                    {
                        "source": str(pdf),
                        "page": 3,
                        "reader_id": "mineru",
                        "confidence": 0.91,
                        "reason_codes": ["tables_preserved"],
                        "notes": "cleaner table rows",
                    }
                ],
            )
            sugs = load_suggestions(settings)
            row = {"kind": "page_flag", "source": str(pdf), "page": 3}
            sug = suggestion_for_row(sugs, row, raw_docs_dir=settings.raw_docs_dir)
            self.assertIsNotNone(sug)
            assert sug is not None
            self.assertEqual(sug.reader_id, "mineru")
            self.assertAlmostEqual(sug.confidence or 0.0, 0.91)
            self.assertEqual(sug.label(), "mineru (0.91)")

    def test_load_sidecar_view_formats_full_page_items(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _temp_settings(Path(tmp))
            pdf = settings.raw_docs_dir / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            src = normalize_source(pdf)
            doc = MillDocument(
                source=src,
                reader_id="docling",
                locator_type="page",
                items=(
                    MillItem(kind="heading", text="Safety Rules", headings=("Safety Rules",), locator=1),
                    MillItem(kind="table", text="| A | B |\n|---|---|\n| 1 | 2 |", headings=("Safety Rules",), locator=1),
                    MillItem(kind="paragraph", text="Page two body", locator=2),
                ),
            )
            from grain.ingest import file_fingerprint
            from grain.structure import write_compare_shadow

            sha256, mtime, size = file_fingerprint(pdf)
            write_compare_shadow(settings, doc, sha256=sha256, mtime=mtime, size=size)

            v1 = load_sidecar_view(settings, "docling", src, page=1)
            self.assertTrue(v1.exists)
            self.assertEqual(v1.headings, 1)
            self.assertEqual(v1.tables, 1)
            self.assertEqual(v1.page_count, 2)
            self.assertIn("[HEADING] Safety Rules", v1.text)
            self.assertIn("[TABLE]", v1.text)
            self.assertNotIn("Page two body", v1.text)

            missing = load_sidecar_view(
                settings, "marker", src, page=1, fallback_sample="fallback text"
            )
            self.assertFalse(missing.exists)
            self.assertEqual(missing.text, "fallback text")

    def test_pdf_render_on_seed_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seed = synthetic_pdf(Path(tmp) / "synthetic-lockout.pdf")
            count = pdf_page_count(seed)
            png, w, h = render_pdf_page_png(seed, 1, dpi=72)
        self.assertGreaterEqual(count, 2)
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertGreater(w, 100)
        self.assertGreater(h, 100)

    def test_read_mill_document_prefer_and_page_prefers(self) -> None:
        from grain.readers import _READERS

        ra = _FakePdfReader("test_pref_a", {1: "A page 1", 2: "A page 2"})
        rb = _FakePdfReader("test_pref_b", {1: "B page 1", 2: "B page 2"})
        register_reader(ra)
        register_reader(rb)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                pdf = Path(tmp) / "doc.pdf"
                pdf.write_bytes(b"%PDF-1.4\n")

                doc = read_mill_document(
                    pdf,
                    readers_raw="test_pref_a,test_pref_b",
                    disable_raw="",
                    fallback="none",
                    prefer="test_pref_b",
                )
                self.assertEqual(doc.reader_id, "test_pref_b")
                self.assertEqual([it.text for it in doc.items], ["B page 1", "B page 2"])

                spliced = read_mill_document(
                    pdf,
                    readers_raw="test_pref_a,test_pref_b",
                    disable_raw="",
                    fallback="none",
                    prefer="test_pref_a",
                    page_prefers={2: "test_pref_b"},
                )
                self.assertEqual(spliced.reader_id, "test_pref_a")
                self.assertEqual([it.text for it in spliced.items], ["A page 1", "B page 2"])

                ignored = read_mill_document(
                    pdf,
                    readers_raw="test_pref_a,test_pref_b",
                    disable_raw="test_pref_b",
                    fallback="none",
                    prefer="test_pref_b",
                    page_prefers={2: "test_pref_b"},
                )
                self.assertEqual(ignored.reader_id, "test_pref_a")
                self.assertEqual(
                    [it.text for it in ignored.items], ["A page 1", "A page 2"]
                )
        finally:
            _READERS.pop("test_pref_a", None)
            _READERS.pop("test_pref_b", None)

    def test_disabled_prefer_does_not_reedit_or_reuse_stale_reader(self) -> None:
        from grain.changes import batch_from_reconciliation, plan_reconciliation
        from grain.readers import _READERS
        from grain.store.corpus import corpus_stamp, path_to_source_key

        ra = _FakePdfReader("test_dis_a", {1: "Alpha disabled prefer lockout."})
        rb = _FakePdfReader("test_dis_b", {1: "Beta disabled prefer lockout."})
        register_reader(ra)
        register_reader(rb)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                settings = replace(
                    _temp_settings(root),
                    readers=("test_dis_a", "test_dis_b"),
                    readers_disable=(),
                    pdf_reader_fallback="",
                )
                pdf = settings.raw_docs_dir / "manual.pdf"
                pdf.write_bytes(b"%PDF-1.4\n")
                from grain.store import open_store_for_write

                store = open_store_for_write(settings)
                emb = _StubEmbeddings()
                rev = ReaderReview()
                set_file_review(
                    rev,
                    pdf,
                    prefer="test_dis_b",
                    tags=["ok"],
                    raw_docs_dir=settings.raw_docs_dir,
                )
                save_review(rev, settings)
                Ingestor(settings, embeddings=emb, store=store).run(rebuild=True)
                manifest = store.get_manifest(normalize_source(pdf))
                assert manifest is not None
                self.assertEqual(manifest.reader, "test_dis_b")

                disabled = replace(settings, readers_disable=("test_dis_b",))
                stamp = corpus_stamp(disabled)
                self.assertNotIn("test_dis_b", stamp.get("model_pins") or {})
                Ingestor(disabled, embeddings=emb, store=store).run(rebuild=True)
                manifest = store.get_manifest(normalize_source(pdf))
                assert manifest is not None
                self.assertEqual(manifest.reader, "test_dis_a")
                plan = plan_reconciliation(disabled, store=store)
                batch = batch_from_reconciliation(disabled, store, plan)
                key = path_to_source_key(pdf.resolve(), store._roots)
                self.assertFalse(
                    any(op.source_key == key for op in batch.ops),
                    batch.ops,
                )
        finally:
            _READERS.pop("test_dis_a", None)
            _READERS.pop("test_dis_b", None)

    def test_ingest_honors_skip_index_and_prefer_review(self) -> None:
        from grain.readers import _READERS

        ra = _FakePdfReader("test_ing_a", {1: "Alpha reader text for lockout procedure."})
        rb = _FakePdfReader("test_ing_b", {1: "Beta reader text for lockout procedure."})
        register_reader(ra)
        register_reader(rb)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                settings = replace(
                    _temp_settings(root),
                    readers=("test_ing_a", "test_ing_b"),
                    readers_disable=(),
                    pdf_reader_fallback="",
                )
                pdf = settings.raw_docs_dir / "manual.pdf"
                pdf.write_bytes(b"%PDF-1.4\n")
                from grain.store import open_store_for_write

                store = open_store_for_write(settings)
                emb = _StubEmbeddings()

                # 1. Default rebuild bakeoff indexes test_ing_a
                wrote = Ingestor(settings, embeddings=emb, store=store).run(rebuild=True)
                self.assertGreater(wrote, 0)
                m1 = store.get_manifest(normalize_source(pdf))
                self.assertIsNotNone(m1)
                assert m1 is not None
                self.assertEqual(m1.status, MANIFEST_STATUS_OK)
                self.assertEqual(m1.reader, "test_ing_a")

                # 2. Human prefers test_ing_b -> next ingest re-reads with test_ing_b
                rev = ReaderReview()
                set_file_review(
                    rev, pdf, prefer="test_ing_b", tags=["ok"], raw_docs_dir=settings.raw_docs_dir
                )
                save_review(rev, settings)
                Ingestor(settings, embeddings=emb, store=store).run(rebuild=False)
                m2 = store.get_manifest(normalize_source(pdf))
                assert m2 is not None
                self.assertEqual(m2.reader, "test_ing_b")
                texts = [r["text"] for r in store.iter_spans()]
                self.assertTrue(any("Beta reader text" in t for t in texts))

                # 3. Human tags skip_index -> removes spans and marks manifest skipped
                set_file_review(
                    rev,
                    pdf,
                    tags=["skip_index", "bad_ocr"],
                    notes="garbled scan",
                    raw_docs_dir=settings.raw_docs_dir,
                )
                save_review(rev, settings)
                Ingestor(settings, embeddings=emb, store=store).run(rebuild=False)
                m3 = store.get_manifest(normalize_source(pdf))
                assert m3 is not None
                self.assertEqual(m3.status, MANIFEST_STATUS_SKIPPED)
                self.assertEqual(store.count(), 0)
                cov = corpus_coverage(settings.raw_docs_dir, store=store)
                self.assertEqual(len(cov.skipped), 1)
                self.assertEqual(len(cov.missing), 0)
        finally:
            _READERS.pop("test_ing_a", None)
            _READERS.pop("test_ing_b", None)

    def test_sibling_roots_cannot_share_review_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = _temp_settings(root / "left")
            right = _temp_settings(root / "right")
            sibling = root / "readers.review.yaml"
            sibling.write_text(
                "files:\n  shared.pdf:\n    prefer: docling\n    tags: [ok]\n",
                encoding="utf-8",
            )
            from grain.store import open_store_for_write

            open_store_for_write(left)
            open_store_for_write(right)
            rev = ReaderReview()
            set_file_review(
                rev, "left.pdf", prefer="marker", tags=["ok"], raw_docs_dir=left.raw_docs_dir
            )
            save_review(rev, left)
            self.assertEqual(load_review(right).files, {})
            self.assertIn("left.pdf", load_review(left).files)
            self.assertNotEqual(review_path(left), review_path(right))

    def test_review_source_key_rejects_unbound_root(self) -> None:
        from grain.store.corpus import CorpusError, review_source_key

        with tempfile.TemporaryDirectory() as tmp:
            settings = _temp_settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(CorpusError):
                review_source_key("other:note.txt", settings)
            self.assertEqual(
                review_source_key("default:note.txt", settings),
                "default:note.txt",
            )

    def test_ambiguous_table_flags_route_to_pending_review(self) -> None:
        from grain.compare import compare_readers
        from grain.readers.review import PENDING_REVIEW_TAG

        class _TablePdf:
            extensions = frozenset({".pdf"})

            def __init__(self, reader_id: str, table: str) -> None:
                self.id = reader_id
                self._table = table

            def available(self) -> bool:
                return True

            def read(self, path: Path) -> MillDocument:
                return MillDocument(
                    source=normalize_source(path),
                    reader_id=self.id,
                    locator_type="page",
                    items=(
                        MillItem(
                            kind="table",
                            text=self._table,
                            locator=1,
                            headings=("BOL",),
                        ),
                    ),
                )

        left = _TablePdf(
            "rev-tbl-a",
            "| SKU | Qty |\n|---|---|\n| AB-100 | 12 |\n| CD-200 | 4 |",
        )
        right = _TablePdf(
            "rev-tbl-b",
            "| SKU | Qty |\n|---|---|\n| 12 | AB-100 |\n| 4 | CD-200 |",
        )
        register_reader(left)
        register_reader(right)
        self.addCleanup(unregister_reader, left.id)
        self.addCleanup(unregister_reader, right.id)
        with tempfile.TemporaryDirectory() as tmp:
            settings = _temp_settings(Path(tmp))
            pdf = settings.raw_docs_dir / "bol.pdf"
            pdf.write_bytes(b"%PDF-1.4 bol")
            compare_readers(
                settings,
                readers_raw=".pdf:rev-tbl-a,rev-tbl-b",
                disable_raw="",
                report_path=Path(tmp) / "diff.jsonl",
            )
            review = load_review(settings)
            entry = file_review_for(
                review, pdf, raw_docs_dir=settings.raw_docs_dir
            )
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertIn(PENDING_REVIEW_TAG, entry.tags)
            self.assertFalse(entry.file_decision.is_set)
            rows = [
                {
                    "kind": "file_flag",
                    "source": str(pdf),
                    "page": None,
                    "reasons": ["table_shift"],
                }
            ]
            stats = queue_stats(rows, review, raw_docs_dir=settings.raw_docs_dir)
            self.assertEqual(stats.pending, 1)

            set_file_review(
                review,
                pdf,
                prefer="rev-tbl-a",
                tags=["ok"],
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(review, settings)
            compare_readers(
                settings,
                readers_raw=".pdf:rev-tbl-a,rev-tbl-b",
                disable_raw="",
                report_path=Path(tmp) / "diff2.jsonl",
                force=True,
            )
            kept = load_review(settings)
            decided = file_review_for(
                kept, pdf, raw_docs_dir=settings.raw_docs_dir
            )
            assert decided is not None
            self.assertEqual(decided.prefer, "rev-tbl-a")
            self.assertEqual(decided.tags, ("ok",))

    def test_clear_review_removes_needs_review_only_entry(self) -> None:
        from grain.readers.review import PENDING_REVIEW_TAG, ReviewDecision

        with tempfile.TemporaryDirectory() as tmp:
            settings = _temp_settings(Path(tmp))
            pdf = settings.raw_docs_dir / "pending.pdf"
            pdf.write_bytes(b"%PDF-1.4 pending")
            review = ReaderReview()
            set_file_review(
                review,
                pdf,
                tags=[PENDING_REVIEW_TAG],
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(review, settings)
            loaded = load_review(settings)
            self.assertTrue(
                clear_review(loaded, pdf, raw_docs_dir=settings.raw_docs_dir)
            )
            save_review(loaded, settings)
            self.assertIsNone(
                file_review_for(
                    load_review(settings), pdf, raw_docs_dir=settings.raw_docs_dir
                )
            )
            set_page_review(
                review,
                pdf,
                1,
                tags=[PENDING_REVIEW_TAG],
                raw_docs_dir=settings.raw_docs_dir,
            )
            entry = file_review_for(
                review, pdf, raw_docs_dir=settings.raw_docs_dir
            )
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertIn(PENDING_REVIEW_TAG, entry.pages[1].tags)
            self.assertFalse(ReviewDecision(tags=(PENDING_REVIEW_TAG,)).is_set)

    def test_file_level_review_blocks_page_needs_review_retag(self) -> None:
        from grain.compare import compare_readers
        from grain.readers.review import PENDING_REVIEW_TAG, route_compare_flags_to_review

        class _TablePdf:
            extensions = frozenset({".pdf"})

            def __init__(self, reader_id: str, table: str) -> None:
                self.id = reader_id
                self._table = table

            def available(self) -> bool:
                return True

            def read(self, path: Path) -> MillDocument:
                return MillDocument(
                    source=normalize_source(path),
                    reader_id=self.id,
                    locator_type="page",
                    items=(
                        MillItem(
                            kind="table",
                            text=self._table,
                            locator=1,
                            headings=("BOL",),
                        ),
                    ),
                )

        left = _TablePdf(
            "rev-page-a",
            "| SKU | Qty |\n|---|---|\n| AB-100 | 12 |\n| CD-200 | 4 |",
        )
        right = _TablePdf(
            "rev-page-b",
            "| SKU | Qty |\n|---|---|\n| 12 | AB-100 |\n| 4 | CD-200 |",
        )
        register_reader(left)
        register_reader(right)
        self.addCleanup(unregister_reader, left.id)
        self.addCleanup(unregister_reader, right.id)
        with tempfile.TemporaryDirectory() as tmp:
            settings = _temp_settings(Path(tmp))
            pdf = settings.raw_docs_dir / "bol.pdf"
            pdf.write_bytes(b"%PDF-1.4 bol")
            review = ReaderReview()
            set_file_review(
                review,
                pdf,
                prefer="rev-page-a",
                tags=["ok"],
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(review, settings)
            result = compare_readers(
                settings,
                readers_raw=".pdf:rev-page-a,rev-page-b",
                disable_raw="",
                report_path=Path(tmp) / "diff.jsonl",
            )
            route_compare_flags_to_review(settings, result.rows)
            kept = file_review_for(
                load_review(settings), pdf, raw_docs_dir=settings.raw_docs_dir
            )
            assert kept is not None
            self.assertEqual(kept.prefer, "rev-page-a")
            self.assertEqual(kept.tags, ("ok",))
            self.assertFalse(
                any(PENDING_REVIEW_TAG in dec.tags for dec in kept.pages.values())
            )


if __name__ == "__main__":
    unittest.main()
