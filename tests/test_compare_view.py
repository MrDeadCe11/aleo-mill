"""Compare review queue: saved human picks leave the working list."""

from __future__ import annotations

import gc
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from mill.config import load_settings

SEED_PDF = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "raw"
    / "osha"
    / "osha-fs3529-lockout-tagout-factsheet.pdf"
)


def _temp_settings(root: Path):
    base = load_settings()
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
        self.pdf_a.write_bytes(SEED_PDF.read_bytes())
        self.pdf_b.write_bytes(SEED_PDF.read_bytes())
        self.report = self.root_dir / "queue-reader-diff.jsonl"
        _write_report(self.report, [self.pdf_a, self.pdf_b])

        self.tk_root = tk.Tk()
        self.tk_root.withdraw()
        frame = ttk.Frame(self.tk_root)
        frame.pack(fill="both", expand=True)
        self.pane = CompareReviewPane(frame, get_settings=lambda: self.settings)
        self.review_patch = patch(
            "app.compare_view.review_path", return_value=self.review_yaml
        )
        self.review_patch.start()

    def tearDown(self) -> None:
        self.review_patch.stop()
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
        saved = self.review_yaml.read_text(encoding="utf-8")
        self.assertIn("prefer: marker", saved)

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
        self.review_yaml.write_text(
            "files:\n"
            "  alpha.pdf:\n"
            "    prefer: marker\n"
            "    tags: [ok]\n"
            "  bravo.pdf:\n"
            "    prefer: docling\n"
            "    tags: [ok]\n",
            encoding="utf-8",
        )
        self.pane.show_report(self.report)
        self.assertEqual(self.pane._queue_filter.get(), "Pending")
        self.assertEqual(self._queue_sources(), [])
        self.assertEqual(self.pane._scope_var.get(), "No row selected.")


if __name__ == "__main__":
    unittest.main()
