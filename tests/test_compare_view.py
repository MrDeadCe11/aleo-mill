"""Compare review queue: saved human picks leave the working list."""

from __future__ import annotations

import gc
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from mill.config import load_settings
from tests.helpers import synthetic_pdf


def _temp_settings(root: Path):
    base = load_settings(dotenv_path=root / "synthetic.env")
    raw = root / "raw"
    lance = root / "lance"
    raw.mkdir(parents=True, exist_ok=True)
    lance.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        raw_docs_dir=raw,
        lance_dir=lance,
        collection_name="compare_view_test",
        store_backend="lance",
        reranker_model="",
    )


def _write_report(path: Path, sources: list[Path]) -> None:
    rows = [
        {
            "kind": "report",
            "schema_version": 1,
            "files": len(sources),
            "flagged_files": len(sources),
            "flagged_pages": 0,
        }
    ]
    for source in sources:
        rows.append(
            {
                "kind": "file_flag",
                "source": str(source),
                "page": None,
                "reasons": ["word_delta"],
                "samples": {},
            }
        )
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


@unittest.skipUnless(os.environ.get("DISPLAY"), "Tk queue tests need a display")
class CompareReviewQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        import tkinter as tk
        from tkinter import ttk

        from app.compare_view import CompareReviewPane

        self._tmp = tempfile.TemporaryDirectory()
        self.root_dir = Path(self._tmp.name)
        self.settings = _temp_settings(self.root_dir)
        self.review_yaml = self.root_dir / "readers.review.yaml"
        self.pdf_a = self.settings.raw_docs_dir / "alpha.pdf"
        self.pdf_b = self.settings.raw_docs_dir / "bravo.pdf"
        synthetic_pdf(self.pdf_a)
        synthetic_pdf(self.pdf_b)
        self.report = self.root_dir / "queue-reader-diff.jsonl"
        _write_report(self.report, [self.pdf_a, self.pdf_b])

        self.tk_root = tk.Tk()
        self.tk_root.withdraw()
        frame = ttk.Frame(self.tk_root)
        frame.pack(fill="both", expand=True)
        self.pane = CompareReviewPane(frame, get_settings=lambda: self.settings)
        from grain.store.corpus import init_corpus

        init_corpus(self.settings)

    def tearDown(self) -> None:
        closer = getattr(self.pane, "close", None)
        if callable(closer):
            closer()
        self.pane = None  # type: ignore[assignment]
        self.tk_root.update_idletasks()
        self.tk_root.destroy()
        self.tk_root = None  # type: ignore[assignment]
        gc.collect()
        self._tmp.cleanup()

    def _queue_sources(self) -> list[str]:
        names: list[str] = []
        for iid in self.pane._tree.get_children():
            row = self.pane._tree_rows[iid]
            names.append(Path(str(row.get("source") or "")).name)
        return names

    def test_save_removes_row_from_pending_list(self) -> None:
        self.pane.show_report(self.report)
        self.assertEqual(self.pane._queue_filter.get(), "Pending")
        self.assertEqual(self._queue_sources(), ["alpha.pdf", "bravo.pdf"])

        self.pane._prefer_var.set("marker")
        self.pane._save_current(advance=False)

        self.assertEqual(self._queue_sources(), ["bravo.pdf"])
        self.assertNotIn("alpha.pdf", self._queue_sources())
        from grain.readers.review import file_review_for, load_review

        saved = file_review_for(
            load_review(self.settings),
            self.pdf_a,
            raw_docs_dir=self.settings.raw_docs_dir,
        )
        self.assertIsNotNone(saved)
        assert saved is not None
        self.assertEqual(saved.prefer, "marker")

    def test_save_from_all_drops_reviewed_row(self) -> None:
        self.pane.show_report(self.report)
        self.pane._queue_filter.set("All")
        self.pane._rebuild_tree()
        self.assertEqual(len(self._queue_sources()), 2)

        self.pane._prefer_var.set("docling")
        self.pane._save_current(advance=True)

        self.assertEqual(self.pane._queue_filter.get(), "Pending")
        self.assertEqual(self._queue_sources(), ["bravo.pdf"])

    def test_fully_reviewed_report_stays_on_empty_pending_queue(self) -> None:
        from grain.readers.review import ReaderReview, save_review, set_file_review

        review = ReaderReview()
        set_file_review(
            review, self.pdf_a, prefer="marker", tags=["ok"], raw_docs_dir=self.settings.raw_docs_dir
        )
        set_file_review(
            review, self.pdf_b, prefer="docling", tags=["ok"], raw_docs_dir=self.settings.raw_docs_dir
        )
        save_review(review, self.settings)
        self.pane.show_report(self.report)
        self.assertEqual(self.pane._queue_filter.get(), "Pending")
        self.assertEqual(self._queue_sources(), [])
        self.assertEqual(self.pane._scope_var.get(), "No row selected.")


class ComparePreviewPathTests(unittest.TestCase):
    def test_preview_resolves_source_key_inside_corpus(self) -> None:
        from app.compare_view import preview_corpus_path

        with tempfile.TemporaryDirectory() as tmp:
            settings = _temp_settings(Path(tmp))
            pdf = settings.raw_docs_dir / "alpha.pdf"
            synthetic_pdf(pdf)
            self.assertEqual(
                preview_corpus_path("default:alpha.pdf", settings),
                pdf.resolve(),
            )
            self.assertEqual(
                preview_corpus_path(str(pdf), settings),
                pdf.resolve(),
            )

    def test_preview_rejects_path_outside_corpus(self) -> None:
        from app.compare_view import preview_corpus_path

        with tempfile.TemporaryDirectory() as tmp:
            settings = _temp_settings(Path(tmp))
            outside = Path(tmp) / "secret.pdf"
            synthetic_pdf(outside)
            with self.assertRaises(FileNotFoundError):
                preview_corpus_path(str(outside), settings)

    def test_preview_dpi_respects_pixel_budget(self) -> None:
        from app.compare_view import preview_render_dpi

        with tempfile.TemporaryDirectory() as tmp:
            letter = Path(tmp) / "letter.pdf"
            synthetic_pdf(letter, pages=1)
            self.assertEqual(preview_render_dpi(letter, 1, 140), 140)
            huge = Path(tmp) / "huge.pdf"
            huge.write_bytes(
                b"%PDF-1.4\n"
                b"1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n"
                b"2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj\n"
                b"3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 4000 4000] >>endobj\n"
                b"trailer<< /Root 1 0 R >>\n%%EOF\n"
            )
            dpi = preview_render_dpi(huge, 1, 140)
            self.assertLess(dpi, 140)
            pixels = (4000 * dpi / 72.0) * (4000 * dpi / 72.0)
            self.assertLessEqual(pixels, 4_000_000)

    def test_fit_width_respects_pixel_budget(self) -> None:
        from app.compare_view import PREVIEW_MAX_PIXELS, preview_fit_size

        width, height = preview_fit_size(800, 1000, 4000)
        self.assertLessEqual(width * height, PREVIEW_MAX_PIXELS)
        self.assertGreater(width, 800)


if __name__ == "__main__":
    unittest.main()
