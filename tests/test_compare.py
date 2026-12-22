"""Phase 2: sequential reader compare, sidecars, and diff flags."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from grain.compare import (
    compare_readers,
    flagged_rows,
    format_side_by_side,
    load_diff_rows,
    sidecar_path,
)
from grain.readers import (
    MillDocument,
    MillItem,
    register_reader,
    unregister_reader,
)
from mill.config import Settings

SEED_PDF = Path("data/raw/osha/osha3075-controlling-electrical-hazards.pdf")
HOT_PDF = Path("data/raw/niosh/niosh-87-113-confined-spaces.pdf")


def _settings(root: Path) -> Settings:
    return Settings(
        openai_base_url="http://127.0.0.1:9/v1",
        openai_api_key="x",
        llm_model="dummy",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        raw_docs_dir=root / "raw",
        lance_dir=root / "lance",
        collection_name="corpus",
        top_k=5,
        min_cosine=0.1,
        chunk_size=400,
        chunk_overlap=40,
        llm_temperature=0.0,
        llm_max_tokens=64,
        llm_thinking_budget=None,
        context_window=None,
        allow_external_calls=False,
        embedding_refresh=False,
    )


class _StubPdf:
    extensions = frozenset({".pdf"})

    def __init__(self, reader_id: str, text: str, kind: str = "paragraph") -> None:
        self.id = reader_id
        self.text = text
        self.kind = kind
        self.calls: list[str] = []

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
        self.calls.append(self.id)
        return MillDocument(
            source=str(path),
            reader_id=self.id,
            locator_type="page",
            items=(
                MillItem(
                    kind=self.kind,
                    text=self.text,
                    headings=("Scope",) if self.kind == "heading" else (),
                    locator=1,
                ),
            ),
        )


class ComparePhase2Tests(unittest.TestCase):
    def test_disagreeing_stubs_flag_file_and_page(self):
        left = _StubPdf("cmp-a", "Alpha text " * 40, kind="heading")
        right = _StubPdf("cmp-b", "Beta", kind="paragraph")
        order: list[str] = []

        orig_a, orig_b = left.read, right.read

        def wrap(stub, orig):
            def _read(path: Path) -> MillDocument:
                order.append(stub.id)
                return orig(path)

            return _read

        left.read = wrap(left, orig_a)  # type: ignore[method-assign]
        right.read = wrap(right, orig_b)  # type: ignore[method-assign]
        register_reader(left)
        register_reader(right)
        self.addCleanup(unregister_reader, "cmp-a")
        self.addCleanup(unregister_reader, "cmp-b")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            pdf = raw / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4 stub")
            settings = _settings(root)
            report = root / "diff.jsonl"
            result = compare_readers(
                settings,
                readers_raw=".pdf:cmp-a,cmp-b",
                disable_raw="",
                report_path=report,
            )
            self.assertEqual(order, ["cmp-a", "cmp-b"])
            rows = load_diff_rows(result.report_path)
            flags = flagged_rows(rows)
            kinds = {row["kind"] for row in flags}
            self.assertIn("file_flag", kinds)
            self.assertIn("page_flag", kinds)
            page = next(row for row in flags if row["kind"] == "page_flag")
            self.assertIn("cmp-a", page["samples"])
            self.assertIn("cmp-b", page["samples"])
            rendered = format_side_by_side(page)
            self.assertIn("=== cmp-a ===", rendered)
            self.assertIn("=== cmp-b ===", rendered)
            from grain.spans import normalize_source

            sidecar = sidecar_path(settings, "cmp-a", normalize_source(pdf))
            self.assertTrue(sidecar.is_file())
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(payload["reader_id"], "cmp-a")
            self.assertTrue({"source", "reader_id", "items"} <= set(payload))

    def test_seed_pypdf_compare_writes_metrics(self):
        if not SEED_PDF.is_file():
            self.skipTest("seed PDF missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            dest = raw / SEED_PDF.name
            dest.write_bytes(SEED_PDF.read_bytes())
            settings = _settings(root)
            result = compare_readers(
                settings,
                readers_raw=".pdf:pypdf",
                disable_raw="",
                paths=[dest],
                report_path=root / "seed-diff.jsonl",
            )
        metrics = [row for row in result.rows if row.get("kind") == "metrics"]
        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0]["reader_id"], "pypdf")
        self.assertGreater(metrics[0]["chars"], 0)
        self.assertGreaterEqual(metrics[0]["wall_s"], 0.0)

    def test_hot_page_always_sampled(self):
        if not HOT_PDF.is_file():
            self.skipTest("NIOSH-87 missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            dest = raw / HOT_PDF.name
            dest.write_bytes(HOT_PDF.read_bytes())
            settings = _settings(root)
            result = compare_readers(
                settings,
                readers_raw=".pdf:pypdf",
                disable_raw="",
                paths=[dest],
                report_path=root / "hot-diff.jsonl",
            )
        pages = [
            row
            for row in flagged_rows(result.rows)
            if row.get("kind") == "page_flag" and row.get("page") == 5
        ]
        self.assertTrue(pages)
        self.assertIn("hot_page", pages[0]["reasons"])
        self.assertIn("pypdf", pages[0]["samples"])

    def test_load_diff_rows_keeps_nel_inside_json_strings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nel.jsonl"
            path.write_text(
                json.dumps({"kind": "page_flag", "samples": {"pypdf": "a\x85b"}})
                + "\n",
                encoding="utf-8",
            )
            rows = load_diff_rows(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["samples"]["pypdf"], "a\x85b")

    def test_flat_vs_structured_and_table_padding_do_not_false_flag(self):
        class _DocStub:
            extensions = frozenset({".pdf"})

            def __init__(self, reader_id: str, items: tuple[MillItem, ...]) -> None:
                self.id = reader_id
                self._items = items

            def available(self) -> bool:
                return True

            def read(self, path: Path) -> MillDocument:
                return MillDocument(
                    source=str(path),
                    reader_id=self.id,
                    locator_type="page",
                    items=self._items,
                )

        # Flat pypdf-style reader vs structured reader with identical text + padded markdown table.
        flat = _DocStub(
            "cmp-flat",
            (
                MillItem(
                    kind="paragraph",
                    text="Scope\n\nCol Val\nA 1\nBody paragraph text for lockout procedure.",
                    locator=1,
                ),
            ),
        )
        padded_table = (
            "| Col" + " " * 120 + "| Val" + " " * 120 + "|\n"
            "|" + "-" * 124 + "|" + "-" * 124 + "|\n"
            "| A" + " " * 122 + "| 1" + " " * 122 + "|"
        )
        structured = _DocStub(
            "cmp-struct",
            (
                MillItem(kind="heading", text="Scope", headings=("Scope",), locator=1),
                MillItem(kind="table", text=padded_table, headings=("Scope",), locator=1),
                MillItem(
                    kind="paragraph",
                    text="Body paragraph text for lockout procedure.",
                    headings=("Scope",),
                    locator=1,
                ),
            ),
        )
        register_reader(flat)
        register_reader(structured)
        self.addCleanup(unregister_reader, "cmp-flat")
        self.addCleanup(unregister_reader, "cmp-struct")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            pdf = raw / "clean.pdf"
            pdf.write_bytes(b"%PDF-1.4 stub")
            result = compare_readers(
                _settings(root),
                readers_raw=".pdf:cmp-flat,cmp-struct",
                disable_raw="",
                report_path=root / "clean-diff.jsonl",
            )
        self.assertEqual(result.flagged_files, 0)
        self.assertEqual(result.flagged_pages, 0)


if __name__ == "__main__":
    unittest.main()
