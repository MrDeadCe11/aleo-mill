"""Phase 2: sequential reader compare, sidecars, and diff flags."""

from __future__ import annotations

import json
import multiprocessing
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import patch

from grain.compare import (
    HOT_PAGES,
    compare_readers,
    flagged_rows,
    format_side_by_side,
    latest_diff_report,
    load_diff_rows,
    sidecar_path,
)
from grain.structure import parse_cfg_hash, reader_cfg_hash
from grain.readers import (
    MillDocument,
    MillItem,
    register_reader,
    unregister_reader,
)
from mill.config import Settings
from tests.helpers import synthetic_pdf

HOT_PDF_NAME = "niosh-87-113-confined-spaces.pdf"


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


class _SlowPdf(_StubPdf):
    def read(self, path: Path) -> MillDocument:
        path.with_suffix(".pid").write_text(str(os.getpid()), encoding="utf-8")
        Event().wait(25)
        return super().read(path)


class ComparePhase2Tests(unittest.TestCase):
    def test_compare_unloads_reader_when_flagging_fails(self):
        reader = _StubPdf("cmp-cleanup", "Shared procedure.")
        register_reader(reader)
        self.addCleanup(unregister_reader, reader.id)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir()
            (settings.raw_docs_dir / "test.pdf").write_bytes(b"%PDF-1.4 stub")
            with (
                patch.object(reader, "unload", create=True) as unload,
                patch("grain.compare._flag_runs", side_effect=ValueError("flagging failed")),
                self.assertRaisesRegex(ValueError, "flagging failed"),
            ):
                compare_readers(
                    settings,
                    readers_raw=reader.id,
                    report_path=root / "diff.jsonl",
                )
            unload.assert_called_once_with()

    def test_compare_honors_settings_timeout_from_background_thread(self):
        reader = _SlowPdf("cmp-slow", "Shared procedure.")
        register_reader(reader)
        self.addCleanup(unregister_reader, reader.id)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = replace(_settings(root), reader_timeout_s=8)
            settings.raw_docs_dir.mkdir()
            pdf = settings.raw_docs_dir / "slow.pdf"
            pdf.write_bytes(b"%PDF-1.4 stub")
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(
                    compare_readers,
                    settings,
                    readers_raw=reader.id,
                    report_path=root / "diff.jsonl",
                ).result(timeout=20)
            metric = next(row for row in result.rows if row["kind"] == "metrics")
            self.assertEqual(metric["state"], "timeout", metric)
            pid = int(pdf.with_suffix(".pid").read_text(encoding="utf-8"))
            self.assertNotEqual(pid, os.getpid())
            self.assertNotIn(pid, [child.pid for child in multiprocessing.active_children()])
        self.assertEqual(metric["sidecar"], "")
        self.assertEqual(result.rows[0]["timeout_s"], 8)
        self.assertIn("timeout", flagged_rows(result.rows)[0]["reasons"])

    def test_compare_passes_allow_external_calls_to_reader(self):
        reader = _StubPdf("cmp-offline", "Shared procedure.")
        register_reader(reader)
        self.addCleanup(unregister_reader, reader.id)
        calls: list[tuple[float, object]] = []

        def fake(stub, path, timeout_s, *, allow_external_calls=None):
            calls.append((timeout_s, allow_external_calls))
            return stub.read(path)

        for allow in (False, True):
            with self.subTest(allow=allow), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                settings = replace(
                    _settings(root), reader_timeout_s=5, allow_external_calls=allow
                )
                settings.raw_docs_dir.mkdir()
                (settings.raw_docs_dir / "test.pdf").write_bytes(b"%PDF-1.4 stub")
                calls.clear()
                with patch("grain.compare.read_with_timeout", side_effect=fake):
                    compare_readers(
                        settings, readers_raw=reader.id, report_path=root / "diff.jsonl"
                    )
                self.assertEqual(calls, [(5, allow)])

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
            file_row = next(row for row in flags if row["kind"] == "file_flag")
            self.assertIn("word_delta", file_row["reasons"])
            for row in flags:
                if row.get("kind") == "page_flag":
                    self.assertNotIn("word_delta", row.get("reasons") or [])
            self.assertIn("cmp-a", file_row["samples"])
            self.assertIn("cmp-b", file_row["samples"])
            rendered = format_side_by_side(file_row)
            self.assertIn("=== cmp-a ===", rendered)
            self.assertIn("=== cmp-b ===", rendered)
            from grain.spans import normalize_source

            sidecar = sidecar_path(settings, "cmp-a", normalize_source(pdf))
            self.assertTrue(sidecar.is_file())
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(payload["reader_id"], "cmp-a")
            self.assertEqual(payload["schema_version"], 1)
            self.assertTrue({"source", "reader_id", "items"} <= set(payload))

    def test_seed_pypdf_compare_writes_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            dest = synthetic_pdf(raw / "synthetic-electrical.pdf")
            settings = _settings(root)
            result = compare_readers(
                settings,
                readers_raw=".pdf:pypdf",
                disable_raw="",
                paths=[dest],
                timeout_s=20,
                report_path=root / "seed-diff.jsonl",
            )
        metrics = [row for row in result.rows if row.get("kind") == "metrics"]
        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0]["reader_id"], "pypdf")
        self.assertEqual(metrics[0]["state"], "active")
        self.assertGreater(metrics[0]["chars"], 0)
        self.assertGreaterEqual(metrics[0]["wall_s"], 0.0)

    def test_hot_page_always_sampled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            dest = synthetic_pdf(raw / HOT_PDF_NAME, pages=6)
            settings = _settings(root)
            production = compare_readers(
                settings,
                readers_raw=".pdf:pypdf",
                disable_raw="",
                paths=[dest],
                report_path=root / "hot-prod.jsonl",
            )
            result = compare_readers(
                settings,
                readers_raw=".pdf:pypdf",
                disable_raw="",
                paths=[dest],
                report_path=root / "hot-diff.jsonl",
                hot_pages=((HOT_PDF_NAME, 5),),
            )
        self.assertEqual(HOT_PAGES, ())
        self.assertFalse(
            any(
                row.get("kind") == "page_flag" and "hot_page" in (row.get("reasons") or [])
                for row in production.rows
            )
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
        agree = [row for row in result.rows if row.get("kind") == "file_agree"]
        self.assertEqual(len(agree), 1)
        self.assertEqual(agree[0]["prefer"], "cmp-flat")

    def test_markdown_formatting_does_not_flag(self):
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

        markdown = _DocStub(
            "cmp-md",
            (
                MillItem(
                    kind="paragraph",
                    text="### **Training Requirements**\n\nBody paragraph for lockout.",
                    locator=1,
                ),
            ),
        )
        typed = _DocStub(
            "cmp-typed",
            (
                MillItem(
                    kind="heading",
                    text="Training Requirements",
                    headings=("Training Requirements",),
                    locator=1,
                ),
                MillItem(
                    kind="paragraph",
                    text="Body paragraph for lockout.",
                    headings=("Training Requirements",),
                    locator=1,
                ),
            ),
        )
        register_reader(markdown)
        register_reader(typed)
        self.addCleanup(unregister_reader, "cmp-md")
        self.addCleanup(unregister_reader, "cmp-typed")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            pdf = raw / "fmt.pdf"
            pdf.write_bytes(b"%PDF-1.4 stub")
            result = compare_readers(
                _settings(root),
                readers_raw=".pdf:cmp-md,cmp-typed",
                disable_raw="",
                report_path=root / "fmt-diff.jsonl",
            )
        self.assertEqual(result.flagged_files, 0)
        self.assertEqual(result.flagged_pages, 0)

    def test_token_inflation_flags_even_when_unique_words_match(self):
        class _DocStub:
            extensions = frozenset({".pdf"})

            def __init__(self, reader_id: str, text: str) -> None:
                self.id = reader_id
                self.text = text

            def available(self) -> bool:
                return True

            def read(self, path: Path) -> MillDocument:
                return MillDocument(
                    source=str(path),
                    reader_id=self.id,
                    locator_type="page",
                    items=(MillItem(kind="paragraph", text=self.text, locator=1),),
                )

        base = "alpha bravo charlie delta echo foxtrot golf hotel " * 8
        inflated = (base + " ") * 3
        left = _DocStub("cmp-base", base)
        right = _DocStub("cmp-inflate", inflated)
        register_reader(left)
        register_reader(right)
        self.addCleanup(unregister_reader, "cmp-base")
        self.addCleanup(unregister_reader, "cmp-inflate")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            pdf = raw / "dup.pdf"
            pdf.write_bytes(b"%PDF-1.4 stub")
            result = compare_readers(
                _settings(root),
                readers_raw=".pdf:cmp-base,cmp-inflate",
                disable_raw="",
                report_path=root / "dup-diff.jsonl",
            )
        self.assertEqual(result.flagged_files, 1)
        reasons = next(
            row["reasons"] for row in result.rows if row.get("kind") == "file_flag"
        )
        self.assertIn("word_delta", reasons)

    def test_from_sidecars_reflags_without_reread(self):
        left = _StubPdf("cmp-side-a", "Shared lockout procedure text " * 12)
        right = _StubPdf("cmp-side-b", "Shared lockout procedure text " * 12)
        register_reader(left)
        register_reader(right)
        self.addCleanup(unregister_reader, "cmp-side-a")
        self.addCleanup(unregister_reader, "cmp-side-b")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            pdf = raw / "side.pdf"
            pdf.write_bytes(b"%PDF-1.4 stub")
            settings = _settings(root)
            first = compare_readers(
                settings,
                readers_raw=".pdf:cmp-side-a,cmp-side-b",
                disable_raw="",
                report_path=root / "first.jsonl",
            )
            self.assertEqual(first.flagged_files, 0)
            left.calls.clear()
            right.calls.clear()
            second = compare_readers(
                settings,
                readers_raw=".pdf:cmp-side-a,cmp-side-b",
                disable_raw="",
                report_path=root / "second.jsonl",
                from_sidecars=True,
            )
        self.assertEqual(left.calls, [])
        self.assertEqual(right.calls, [])
        self.assertEqual(second.flagged_files, 0)
        self.assertTrue(any(row.get("kind") == "file_agree" for row in second.rows))

    def test_compare_reuses_current_sidecars_and_report(self):
        left = _StubPdf("cmp-reuse-a", "Shared lockout procedure text " * 12)
        right = _StubPdf("cmp-reuse-b", "Shared lockout procedure text " * 12)
        register_reader(left)
        register_reader(right)
        self.addCleanup(unregister_reader, "cmp-reuse-a")
        self.addCleanup(unregister_reader, "cmp-reuse-b")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            pdf = raw / "reuse.pdf"
            pdf.write_bytes(b"%PDF-1.4 stub")
            settings = _settings(root)
            first = compare_readers(
                settings,
                readers_raw=".pdf:cmp-reuse-a,cmp-reuse-b",
                disable_raw="",
            )
            left.calls.clear()
            right.calls.clear()
            second = compare_readers(
                settings,
                readers_raw=".pdf:cmp-reuse-a,cmp-reuse-b",
                disable_raw="",
            )
            self.assertEqual(first.report_path.parent.name, "reports")
            self.assertEqual(left.calls, [])
            self.assertEqual(right.calls, [])
            self.assertEqual(second.report_path, first.report_path)
            self.assertEqual(second.flagged_files, first.flagged_files)
            third = compare_readers(
                settings,
                readers_raw=".pdf:cmp-reuse-a,cmp-reuse-b",
                disable_raw="",
                hot_pages=(("reuse.pdf", 1),),
            )
            self.assertEqual(
                third.rows[0].get("hot_pages"),
                [{"file": "reuse.pdf", "page": 1}],
            )
            self.assertTrue(
                any(
                    row.get("kind") == "page_flag"
                    and "hot_page" in (row.get("reasons") or [])
                    for row in third.rows
                )
            )

    def test_compare_keeps_only_the_latest_default_report(self):
        reader = _StubPdf("cmp-prune", "Shared lockout procedure text " * 12)
        register_reader(reader)
        self.addCleanup(unregister_reader, reader.id)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "prune.pdf").write_bytes(b"%PDF-1.4 stub")
            settings = _settings(root)
            first = compare_readers(
                settings,
                readers_raw=".pdf:cmp-prune",
                disable_raw="",
                force=True,
            )
            stale = first.report_path.parent / "20260101-000000-reader-diff.jsonl"
            stale.write_text('{"kind":"report","schema_version":1}\n', encoding="utf-8")
            checkout = root / "runs"
            checkout.mkdir()
            leaked = checkout / "20260101-000000-reader-diff.jsonl"
            leaked.write_text('{"kind":"report"}\n', encoding="utf-8")
            result = compare_readers(
                settings,
                readers_raw=".pdf:cmp-prune",
                disable_raw="",
                force=True,
            )
            self.assertFalse(stale.is_file())
            self.assertTrue(leaked.is_file())
            self.assertEqual(latest_diff_report(settings=settings), result.report_path)
            self.assertEqual(
                list(result.report_path.parent.glob("*-reader-diff.jsonl")),
                [result.report_path],
            )

    def test_compare_reads_only_missing_or_changed_files(self):
        left = _StubPdf("cmp-miss-a", "Shared lockout procedure text " * 12)
        right = _StubPdf("cmp-miss-b", "Shared lockout procedure text " * 12)
        register_reader(left)
        register_reader(right)
        self.addCleanup(unregister_reader, "cmp-miss-a")
        self.addCleanup(unregister_reader, "cmp-miss-b")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            first_pdf = raw / "one.pdf"
            first_pdf.write_bytes(b"%PDF-1.4 one")
            settings = _settings(root)
            compare_readers(
                settings,
                readers_raw=".pdf:cmp-miss-a,cmp-miss-b",
                disable_raw="",
                report_path=root / "first.jsonl",
            )
            left.calls.clear()
            right.calls.clear()
            second_pdf = raw / "two.pdf"
            second_pdf.write_bytes(b"%PDF-1.4 two")
            compare_readers(
                settings,
                readers_raw=".pdf:cmp-miss-a,cmp-miss-b",
                disable_raw="",
                report_path=root / "second.jsonl",
            )
            self.assertEqual(left.calls, ["cmp-miss-a"])
            self.assertEqual(right.calls, ["cmp-miss-b"])

            left.calls.clear()
            right.calls.clear()
            first_pdf.write_bytes(b"%PDF-1.4 one-changed")
            compare_readers(
                settings,
                readers_raw=".pdf:cmp-miss-a,cmp-miss-b",
                disable_raw="",
                report_path=root / "third.jsonl",
            )
            self.assertEqual(left.calls, ["cmp-miss-a"])
            self.assertEqual(right.calls, ["cmp-miss-b"])

            left.calls.clear()
            right.calls.clear()
            compare_readers(
                settings,
                readers_raw=".pdf:cmp-miss-a,cmp-miss-b",
                disable_raw="",
                report_path=root / "forced.jsonl",
                force=True,
            )
            self.assertEqual(left.calls, ["cmp-miss-a", "cmp-miss-a"])
            self.assertEqual(right.calls, ["cmp-miss-b", "cmp-miss-b"])

    def test_unsupported_report_schema_fails_closed(self):
        from grain.structure import ParseCacheError

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad-reader-diff.jsonl"
            path.write_text(
                json.dumps({"kind": "report", "schema_version": 99, "files": 0}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ParseCacheError):
                load_diff_rows(path)

    def test_sibling_corpora_do_not_share_compare_reports(self):
        reader = _StubPdf("cmp-sib", "Shared lockout procedure text " * 12)
        register_reader(reader)
        self.addCleanup(unregister_reader, reader.id)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = _settings(root / "left")
            right = _settings(root / "right")
            for settings in (left, right):
                settings.raw_docs_dir.mkdir(parents=True)
                (settings.raw_docs_dir / "sib.pdf").write_bytes(b"%PDF-1.4 stub")
            left_result = compare_readers(
                left, readers_raw=".pdf:cmp-sib", disable_raw="", force=True
            )
            right_result = compare_readers(
                right, readers_raw=".pdf:cmp-sib", disable_raw="", force=True
            )
            self.assertNotEqual(
                left_result.report_path.resolve(), right_result.report_path.resolve()
            )
            left_result.report_path.unlink()
            self.assertTrue(right_result.report_path.is_file())
            self.assertEqual(
                latest_diff_report(settings=right), right_result.report_path
            )


class StreamingReportTests(unittest.TestCase):
    def setUp(self):
        from grain.store.corpus import corpus_tmp_dir, resolve_corpus_id

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = _settings(self.root)
        self.settings.raw_docs_dir.mkdir()
        for name in ("c.pdf", "a.pdf", "b.pdf"):
            (self.settings.raw_docs_dir / name).write_bytes(b"%PDF-1.4 " + name.encode())
        for reader in (_StubPdf("cmp-s1", "Alpha text " * 40), _StubPdf("cmp-s2", "Beta")):
            register_reader(reader)
            self.addCleanup(unregister_reader, reader.id)
        self.scratch = lambda: corpus_tmp_dir(
            Path(self.settings.lance_dir), resolve_corpus_id(self.settings)
        )

    def _compare(self, **kwargs):
        return compare_readers(self.settings, readers_raw=".pdf:cmp-s1,cmp-s2",
                               disable_raw="", **kwargs)

    def test_rows_reach_disk_before_the_next_file(self):
        from grain import compare

        spools, written = [], []
        real_rows, real_flag = compare.ReportRows, compare._flag_runs

        def make(*args):
            spools.append(real_rows(*args))
            return spools[-1]

        def flag(*args, **kwargs):
            spools[-1]._seal()
            written.append(os.fstat(spools[-1]._body.fileno()).st_size)
            return real_flag(*args, **kwargs)

        with patch.object(compare, "ReportRows", make), patch.object(compare, "_flag_runs", flag):
            result = self._compare()
        self.assertEqual(len(written), 3)
        self.assertTrue(0 < written[0] < written[1] < written[2])
        self.assertIsInstance(result.rows, real_rows)
        self.assertEqual(list(self.scratch().iterdir()), [])

    def test_report_order_and_header_counts(self):
        result = self._compare()
        rows = load_diff_rows(result.report_path)
        header, body = rows[0], rows[1:]
        self.assertEqual(list(header)[-3:], ["agreed_files", "flagged_files", "flagged_pages"])
        self.assertEqual((header["files"], header["flagged_files"], header["agreed_files"]), (3, 3, 0))
        shape = [(Path(r["source"]).name, r["kind"], r.get("reader_id")) for r in body]
        self.assertEqual(shape, [
            (name, kind, reader)
            for name in ("a.pdf", "b.pdf", "c.pdf")
            for kind, reader in (("metrics", "cmp-s1"), ("metrics", "cmp-s2"), ("file_flag", None))
        ])
        raw = result.report_path.read_text(encoding="utf-8")
        self.assertEqual(raw, "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
        self.assertEqual(result.report_path.stat().st_mode & 0o777, 0o600)

        again = self._compare()
        self.assertEqual(again.report_path, result.report_path)
        result.report_path.unlink()
        for served in (result.rows, again.rows):
            self.assertEqual(list(served), rows)
            self.assertEqual(len(served), len(rows))
            self.assertEqual(served[0], header)
            self.assertEqual(served[-1], rows[-1])
            self.assertEqual(served[1:3], rows[1:3])
            with self.assertRaises(IndexError):
                served[len(rows)]

    def test_failed_compare_keeps_previous_report(self):
        from grain import compare

        out = self.root / "diff.jsonl"
        out.write_text("previous\n", encoding="utf-8")
        real = compare._flag_runs
        calls = []

        def flag(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise ValueError("flagging failed")
            return real(*args, **kwargs)

        with patch.object(compare, "_flag_runs", flag), self.assertRaises(ValueError):
            self._compare(report_path=out, force=True)
        self.assertEqual(out.read_text(encoding="utf-8"), "previous\n")
        self.assertEqual(list(self.scratch().iterdir()), [])

    def test_report_rows_close_on_gc_and_read_short_chunks(self):
        import gc
        import warnings

        from grain import compare

        rows = compare.ReportRows({"kind": "report", "schema_version": 1})
        body = {"kind": "metrics", "source": "a.pdf", "note": "x" * 40}
        rows._append(body)
        rows._seal()
        fd = rows._body.fileno()
        real = os.pread

        def short(read_fd, size, offset):
            return real(read_fd, 1, offset)

        with patch.object(compare.os, "pread", short):
            self.assertEqual(rows[1], body)
        rows.close()
        self.assertTrue(rows._body.closed)

        leftover = compare.ReportRows({"kind": "report"})
        leftover._append(body)
        leftover._seal()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            del leftover
            gc.collect()
        self.assertFalse(
            any(issubclass(item.category, ResourceWarning) for item in caught),
            caught,
        )

    def test_reuse_checks_header_before_spooling_rows(self):
        from grain import compare
        from grain.compare import _serve_existing_report
        from grain.spans import normalize_source

        self._compare()
        report = next((self.root / "lance").rglob("*-reader-diff.jsonl"))
        pdfs = [self.settings.raw_docs_dir / name for name in ("a.pdf", "b.pdf", "c.pdf")]
        opened = []
        real = compare.ReportRows

        def tracked(*args, **kwargs):
            opened.append(1)
            return real(*args, **kwargs)

        header = load_diff_rows(report)[0]
        kwargs = dict(
            pdfs=pdfs,
            readers_raw=header["readers_raw"],
            disable_raw=header["readers_disable"],
            report_path=report,
            llm=False,
            allow_external_calls=header["allow_external_calls"],
            skipped=header["skipped_readers"],
            settings=self.settings,
        )
        with patch.object(compare, "ReportRows", tracked):
            served = _serve_existing_report(**kwargs)
        self.assertIsNotNone(served)
        self.assertEqual(len(opened), 1)
        served.rows.close()

        opened.clear()
        with patch.object(compare, "ReportRows", tracked):
            self.assertIsNone(_serve_existing_report(**{**kwargs, "llm": True}))
        self.assertEqual(opened, [])

        bad = self.root / "bad.jsonl"
        bad.write_text(
            json.dumps({"kind": "report", "schema_version": 99, "files": 3})
            + "\n{\n",
            encoding="utf-8",
        )
        with self.assertRaises(compare.ParseCacheError):
            _serve_existing_report(**{**kwargs, "report_path": bad})
        self.assertEqual(
            {normalize_source(path) for path in pdfs},
            {row["source"] for row in load_diff_rows(report) if row.get("kind") == "metrics"},
        )

    def test_llm_stamp_failure_closes_spooled_rows(self):
        from grain import compare

        created = []
        real = compare.ReportRows

        def tracked(*args, **kwargs):
            created.append(real(*args, **kwargs))
            return created[-1]

        with (
            patch.object(compare, "ReportRows", tracked),
            patch(
                "grain.readers.shortlist.shortlist_readers",
                side_effect=RuntimeError("shortlist failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "shortlist failed"),
        ):
            self._compare(llm=True, force=True)
        self.assertTrue(created)
        self.assertTrue(created[-1]._body.closed)
        self.assertEqual(list(self.scratch().iterdir()), [])

    def test_reader_cfg_hash_invalidates_on_material_changes_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
        pypdf = reader_cfg_hash(settings, "pypdf")
        unstructured = reader_cfg_hash(settings, "unstructured")
        self.assertNotEqual(
            pypdf, reader_cfg_hash(replace(settings, ocr_dpi=300), "pypdf")
        )
        self.assertEqual(
            unstructured,
            reader_cfg_hash(replace(settings, ocr_dpi=300), "unstructured"),
        )
        self.assertNotEqual(
            unstructured,
            reader_cfg_hash(
                replace(settings, unstructured_strategy="fast"), "unstructured"
            ),
        )
        self.assertEqual(
            pypdf,
            reader_cfg_hash(
                replace(settings, unstructured_strategy="fast"), "pypdf"
            ),
        )
        image = reader_cfg_hash(settings, "image")
        self.assertEqual(image, reader_cfg_hash(replace(settings, ocr_dpi=300), "image"))
        self.assertNotEqual(
            image, reader_cfg_hash(replace(settings, ocr_languages="deu"), "image")
        )
        spliced = parse_cfg_hash(settings, "pypdf", {1: "docling"})
        self.assertNotEqual(
            spliced,
            parse_cfg_hash(
                replace(settings, docling_artifacts_path="/models/docling"),
                "pypdf",
                {1: "docling"},
            ),
        )
        disabled = replace(settings, readers_disable=("docling",))
        self.assertEqual(
            parse_cfg_hash(disabled, "pypdf", {1: "docling"}),
            reader_cfg_hash(disabled, "pypdf"),
        )

    def test_compare_rereads_when_reader_cfg_hash_changes(self):
        reader = _StubPdf("pypdf", "Shared lockout procedure text " * 12)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "hash.pdf").write_bytes(b"%PDF-1.4 stub")
            settings = _settings(root)
            with patch("grain.readers.get_reader", return_value=reader), patch(
                "grain.compare.enabled_readers_for_path", return_value=(reader,)
            ):
                first = compare_readers(
                    settings,
                    readers_raw=".pdf:pypdf",
                    disable_raw="",
                    report_path=root / "first.jsonl",
                )
                reader.calls.clear()
                compare_readers(
                    replace(settings, ocr_dpi=300),
                    readers_raw=".pdf:pypdf",
                    disable_raw="",
                    report_path=root / "second.jsonl",
                )
        self.assertTrue(first.rows)
        self.assertEqual(reader.calls, ["pypdf"])

    def test_llm_shortlist_stamped_only_when_llm_ran(self):
        left = _StubPdf("cmp-llm-off-a", "Alpha text " * 40)
        right = _StubPdf("cmp-llm-off-b", "Beta")
        register_reader(left)
        register_reader(right)
        self.addCleanup(unregister_reader, "cmp-llm-off-a")
        self.addCleanup(unregister_reader, "cmp-llm-off-b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "diff.pdf").write_bytes(b"%PDF-1.4 stub")
            settings = _settings(root)
            result = compare_readers(
                settings,
                readers_raw=".pdf:cmp-llm-off-a,cmp-llm-off-b",
                disable_raw="",
                report_path=root / "llm-down.jsonl",
                llm=True,
                llm_probe=lambda settings: type(
                    "Probe",
                    (),
                    {"ok": False, "settings": None, "error": "down"},
                )(),
            )
        self.assertFalse(result.rows[0].get("llm_shortlist"))
        self.assertFalse(result.rows[0].get("llm_ok"))

    def test_llm_shortlist_retries_when_completer_leaves_pending(self):
        left = _StubPdf("cmp-llm-pend-a", "Alpha text " * 40)
        right = _StubPdf("cmp-llm-pend-b", "Beta")
        register_reader(left)
        register_reader(right)
        self.addCleanup(unregister_reader, "cmp-llm-pend-a")
        self.addCleanup(unregister_reader, "cmp-llm-pend-b")
        probes = {"n": 0}

        def probe(settings):
            probes["n"] += 1
            return type(
                "Probe",
                (),
                {"ok": True, "settings": settings, "error": "", "served_model": "dummy"},
            )()

        def boom(*args, **kwargs):
            raise RuntimeError("completer down")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "diff.pdf").write_bytes(b"%PDF-1.4 stub")
            settings = _settings(root)
            first = compare_readers(
                settings,
                readers_raw=".pdf:cmp-llm-pend-a,cmp-llm-pend-b",
                disable_raw="",
                report_path=root / "llm-pending.jsonl",
                llm=True,
                llm_probe=probe,
                llm_complete=boom,
            )
            self.assertFalse(first.rows[0].get("llm_shortlist"))
            self.assertGreater(int(first.rows[0].get("llm_pending") or 0), 0)
            left.calls.clear()
            right.calls.clear()
            second = compare_readers(
                settings,
                readers_raw=".pdf:cmp-llm-pend-a,cmp-llm-pend-b",
                disable_raw="",
                report_path=root / "llm-pending.jsonl",
                llm=True,
                llm_probe=probe,
                llm_complete=boom,
            )
        self.assertEqual(left.calls, [])
        self.assertEqual(right.calls, [])
        self.assertGreaterEqual(probes["n"], 2)
        self.assertFalse(second.rows[0].get("llm_shortlist"))

    def test_numeric_drop_flags_when_word_jaccard_passes(self):
        shared = "Bill of lading carrier north dock lockout procedure " * 20
        left = _ItemsPdf(
            "cmp-num-a",
            (MillItem(kind="paragraph", text=shared + " Weight 1840 kg", locator=1),),
        )
        right = _ItemsPdf(
            "cmp-num-b",
            (MillItem(kind="paragraph", text=shared, locator=1),),
        )
        reasons = _compare_stub_reasons(self, left, right, "bol-num.pdf")
        self.assertIn("numeric_drop", reasons)

    def test_table_structure_flags_known_bol_faults(self):
        good = (
            "| SKU | Qty | Weight |\n|---|---|---|\n"
            "| AB-100 | 12 | 40 |\n| CD-200 | 4 | 18 |\n| EF-300 | 9 | 22 |"
        )
        missing_row = (
            "| SKU | Qty | Weight |\n|---|---|---|\n"
            "| AB-100 | 12 | 40 |\n| CD-200 | 4 | 18 |"
        )
        shifted = (
            "| SKU | Qty | Weight |\n|---|---|---|\n"
            "| 12 | AB-100 | 40 |\n| 4 | CD-200 | 18 |\n| 9 | EF-300 | 22 |"
        )
        empty_cells = (
            "| SKU | Qty | Weight |\n|---|---|---|\n"
            "| AB-100 |  |  |\n| CD-200 |  |  |\n| EF-300 | 9 | 22 |"
        )
        duplicated = (
            "| SKU | Qty | Weight |\n|---|---|---|\n"
            "| AB-100 | 12 | 40 |\n| AB-100 | 12 | 40 |\n| AB-100 | 12 | 40 |"
        )
        left = _ItemsPdf(
            "cmp-tbl-a",
            (MillItem(kind="table", text=good, locator=1, headings=("BOL",)),),
        )
        for reader_id, table, expected in (
            ("cmp-tbl-miss", missing_row, "table_shape"),
            ("cmp-tbl-shift", shifted, "table_shift"),
            ("cmp-tbl-empty", empty_cells, "table_empty_cells"),
            ("cmp-tbl-dup", duplicated, "table_dup_cells"),
        ):
            with self.subTest(reader_id=reader_id):
                right = _ItemsPdf(
                    reader_id,
                    (MillItem(kind="table", text=table, locator=1, headings=("BOL",)),),
                )
                reasons = _compare_stub_reasons(self, left, right, f"{reader_id}.pdf")
                self.assertIn(expected, reasons)

        no_table = _ItemsPdf(
            "cmp-tbl-none",
            (MillItem(kind="heading", text="BOL", locator=1, headings=("BOL",)),),
        )
        reasons = _compare_stub_reasons(self, left, no_table, "bol-missing-table.pdf")
        self.assertIn("table_missing", reasons)

    def test_garbled_and_repeated_boilerplate_flag(self):
        clean = "Lockout tagout permit retained for one year. " * 8
        garbled = _ItemsPdf(
            "cmp-garbled",
            (MillItem(kind="paragraph", text=clean + ("\ufffd" * 40), locator=1),),
        )
        peer = _ItemsPdf(
            "cmp-clean",
            (MillItem(kind="paragraph", text=clean, locator=1),),
        )
        reasons = _compare_stub_reasons(self, garbled, peer, "garbled.pdf")
        self.assertIn("garbled", reasons)

        repeated = _ItemsPdf(
            "cmp-repeat",
            (
                MillItem(
                    kind="paragraph",
                    text="\n".join(["CONFIDENTIAL COPY"] * 8 + ["actual row"]),
                    locator=1,
                ),
            ),
        )
        reasons = _compare_stub_reasons(self, repeated, peer, "repeat.pdf")
        self.assertIn("repeated_cells", reasons)

    def test_tiered_compare_escalates_on_tables_and_all_readers_runs_every_reader(self):
        plain_a = _StubPdf("cmp-tier-a", "Plain lockout procedure text " * 12)
        plain_b = _StubPdf("cmp-tier-b", "Plain lockout procedure text " * 12)
        plain_c = _StubPdf("cmp-tier-c", "Plain lockout procedure text " * 12)
        for reader in (plain_a, plain_b, plain_c):
            register_reader(reader)
            self.addCleanup(unregister_reader, reader.id)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "plain.pdf").write_bytes(b"%PDF-1.4 stub")
            settings = _settings(root)
            compare_readers(
                settings,
                readers_raw=".pdf:cmp-tier-a,cmp-tier-b,cmp-tier-c",
                disable_raw="",
                report_path=root / "plain.jsonl",
            )
            self.assertEqual(plain_a.calls, ["cmp-tier-a"])
            self.assertEqual(plain_b.calls, ["cmp-tier-b"])
            self.assertEqual(plain_c.calls, [])

            table_a = _ItemsPdf(
                "cmp-tier-ta",
                (
                    MillItem(
                        kind="table",
                        text="| SKU | Qty |\n|---|---|\n| AB-100 | 12 |",
                        locator=1,
                    ),
                ),
            )
            table_b = _ItemsPdf(
                "cmp-tier-tb",
                (
                    MillItem(
                        kind="table",
                        text="| SKU | Qty |\n|---|---|\n| AB-100 | 12 |",
                        locator=1,
                    ),
                ),
            )
            table_c = _ItemsPdf(
                "cmp-tier-tc",
                (
                    MillItem(
                        kind="table",
                        text="| SKU | Qty |\n|---|---|\n| AB-100 | 12 |",
                        locator=1,
                    ),
                ),
            )
            for reader in (table_a, table_b, table_c):
                register_reader(reader)
                self.addCleanup(unregister_reader, reader.id)
            (raw / "plain.pdf").unlink()
            (raw / "table.pdf").write_bytes(b"%PDF-1.4 table")
            compare_readers(
                settings,
                readers_raw=".pdf:cmp-tier-ta,cmp-tier-tb,cmp-tier-tc",
                disable_raw="",
                report_path=root / "table.jsonl",
            )
            self.assertEqual(table_c.calls, ["cmp-tier-tc"])

            all_a = _StubPdf("cmp-all-a", "Plain lockout procedure text " * 12)
            all_b = _StubPdf("cmp-all-b", "Plain lockout procedure text " * 12)
            all_c = _StubPdf("cmp-all-c", "Plain lockout procedure text " * 12)
            for reader in (all_a, all_b, all_c):
                register_reader(reader)
                self.addCleanup(unregister_reader, reader.id)
            (raw / "table.pdf").unlink()
            (raw / "all.pdf").write_bytes(b"%PDF-1.4 all")
            compare_readers(
                replace(settings, compare_all_readers=True),
                readers_raw=".pdf:cmp-all-a,cmp-all-b,cmp-all-c",
                disable_raw="",
                report_path=root / "all.jsonl",
            )
            self.assertEqual(all_c.calls, ["cmp-all-c"])

    def test_reuse_path_escalates_when_cached_readers_disagree(self):
        left = _StubPdf("cmp-esc-a", "Alpha lockout procedure text " * 12)
        mid = _StubPdf("cmp-esc-b", "Beta lockout procedure text " * 12)
        extra = _StubPdf("cmp-esc-c", "Alpha lockout procedure text " * 12)
        for reader in (left, mid, extra):
            register_reader(reader)
            self.addCleanup(unregister_reader, reader.id)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "esc.pdf").write_bytes(b"%PDF-1.4 stub")
            settings = _settings(root)
            compare_readers(
                replace(settings, compare_all_readers=True),
                readers_raw=".pdf:cmp-esc-a,cmp-esc-b",
                disable_raw="",
                report_path=root / "seed.jsonl",
                force=True,
            )
            left.calls.clear()
            mid.calls.clear()
            extra.calls.clear()
            compare_readers(
                settings,
                readers_raw=".pdf:cmp-esc-a,cmp-esc-b,cmp-esc-c",
                disable_raw="",
                report_path=root / "esc.jsonl",
            )
            self.assertEqual(left.calls, [])
            self.assertEqual(mid.calls, [])
            self.assertEqual(extra.calls, ["cmp-esc-c"])

    def test_tiered_compare_stops_after_one_successful_escalation(self):
        readers = [
            _ItemsPdf(
                f"cmp-cap-{name}",
                (
                    MillItem(
                        kind="table",
                        text="| SKU | Qty |\n|---|---|\n| AB-100 | 12 |",
                        locator=1,
                    ),
                ),
            )
            for name in ("a", "b", "c", "d")
        ]
        for reader in readers:
            register_reader(reader)
            self.addCleanup(unregister_reader, reader.id)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "cap.pdf").write_bytes(b"%PDF-1.4 table")
            compare_readers(
                _settings(root),
                readers_raw=".pdf:cmp-cap-a,cmp-cap-b,cmp-cap-c,cmp-cap-d",
                disable_raw="",
                report_path=root / "cap.jsonl",
            )
        self.assertEqual(readers[0].calls, ["cmp-cap-a"])
        self.assertEqual(readers[1].calls, ["cmp-cap-b"])
        self.assertEqual(readers[2].calls, ["cmp-cap-c"])
        self.assertEqual(readers[3].calls, [])

    def test_from_sidecars_skips_tiered_readers_that_never_ran(self):
        left = _StubPdf("cmp-side-a", "Plain lockout procedure text " * 12)
        mid = _StubPdf("cmp-side-b", "Plain lockout procedure text " * 12)
        extra = _StubPdf("cmp-side-c", "Plain lockout procedure text " * 12)
        for reader in (left, mid, extra):
            register_reader(reader)
            self.addCleanup(unregister_reader, reader.id)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "side.pdf").write_bytes(b"%PDF-1.4 stub")
            settings = _settings(root)
            first = compare_readers(
                settings,
                readers_raw=".pdf:cmp-side-a,cmp-side-b,cmp-side-c",
                disable_raw="",
                report_path=root / "first.jsonl",
            )
            self.assertEqual(extra.calls, [])
            second = compare_readers(
                settings,
                readers_raw=".pdf:cmp-side-a,cmp-side-b,cmp-side-c",
                disable_raw="",
                report_path=root / "second.jsonl",
                from_sidecars=True,
            )
        self.assertEqual(first.flagged_files, 0)
        self.assertEqual(second.flagged_files, 0)
        metrics = [row["reader_id"] for row in second.rows if row.get("kind") == "metrics"]
        self.assertEqual(metrics, ["cmp-side-a", "cmp-side-b"])
        self.assertFalse(
            any("reader_error" in (row.get("reasons") or []) for row in second.rows)
        )

    def test_page_numeric_drop_flags_when_file_words_agree(self):
        shared = "Bill of lading carrier north dock lockout procedure " * 8
        left = _ItemsPdf(
            "cmp-page-num-a",
            (
                MillItem(kind="paragraph", text=shared + " Weight 1840 kg", locator=1),
                MillItem(kind="paragraph", text=shared, locator=2),
            ),
        )
        right = _ItemsPdf(
            "cmp-page-num-b",
            (
                MillItem(kind="paragraph", text=shared, locator=1),
                MillItem(kind="paragraph", text=shared + " Weight 1840 kg", locator=2),
            ),
        )
        register_reader(left)
        register_reader(right)
        self.addCleanup(unregister_reader, left.id)
        self.addCleanup(unregister_reader, right.id)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "bol-page-num.pdf").write_bytes(b"%PDF-1.4 stub")
            result = compare_readers(
                _settings(root),
                readers_raw=".pdf:cmp-page-num-a,cmp-page-num-b",
                disable_raw="",
                report_path=root / "diff.jsonl",
            )
        reasons = [
            reason
            for row in result.rows
            for reason in (row.get("reasons") or [])
        ]
        self.assertIn("numeric_drop", reasons)
        kinds = [row.get("kind") for row in result.rows]
        self.assertIn("file_flag", kinds)
        self.assertNotIn("file_agree", kinds)
        self.assertGreaterEqual(result.flagged_files, 1)

    def test_dropped_small_quantity_flags_numeric_drop(self):
        shared = "Bill of lading carrier north dock lockout procedure " * 20
        left = _ItemsPdf(
            "cmp-qty-a",
            (MillItem(kind="paragraph", text=shared + " Qty 12", locator=1),),
        )
        right = _ItemsPdf(
            "cmp-qty-b",
            (MillItem(kind="paragraph", text=shared, locator=1),),
        )
        reasons = _compare_stub_reasons(self, left, right, "bol-qty.pdf")
        self.assertIn("numeric_drop", reasons)

    def test_page_numbers_and_grouped_thousands_do_not_flag_numeric_drop(self):
        shared = "Bill of lading carrier north dock lockout procedure " * 20
        left = _ItemsPdf(
            "cmp-page-no-a",
            (
                MillItem(
                    kind="paragraph",
                    text=shared + " Weight 1,840 kg\n12",
                    locator=1,
                ),
            ),
        )
        right = _ItemsPdf(
            "cmp-page-no-b",
            (MillItem(kind="paragraph", text=shared + " Weight 1840 kg", locator=1),),
        )
        reasons = _compare_stub_reasons(self, left, right, "bol-page-no.pdf")
        self.assertNotIn("numeric_drop", reasons)

    def test_agreed_repeated_boilerplate_does_not_flag(self):
        repeated = "\n".join(["CONFIDENTIAL COPY"] * 8 + ["actual row"])
        left = _ItemsPdf(
            "cmp-repeat-a",
            (MillItem(kind="paragraph", text=repeated, locator=1),),
        )
        right = _ItemsPdf(
            "cmp-repeat-b",
            (MillItem(kind="paragraph", text=repeated, locator=1),),
        )
        reasons = _compare_stub_reasons(self, left, right, "repeat-agree.pdf")
        self.assertNotIn("repeated_cells", reasons)

    def test_reuse_rejects_changed_pdf_reader_preference(self):
        left = _StubPdf("cmp-pref-a", "Plain lockout procedure text " * 12)
        right = _StubPdf("cmp-pref-b", "Plain lockout procedure text " * 12)
        for reader in (left, right):
            register_reader(reader)
            self.addCleanup(unregister_reader, reader.id)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "pref.pdf").write_bytes(b"%PDF-1.4 stub")
            settings = _settings(root)
            first = compare_readers(
                settings,
                readers_raw=".pdf:cmp-pref-a,cmp-pref-b",
                disable_raw="",
                report_path=root / "pref.jsonl",
            )
            self.assertEqual(first.rows[0].get("pdf_reader_preference")[0], "docling")
            left.calls.clear()
            right.calls.clear()
            second = compare_readers(
                replace(
                    settings,
                    pdf_reader_preference=(
                        "pypdf",
                        "docling",
                        "marker",
                        "mineru",
                        "pymupdf4llm",
                        "unstructured",
                    ),
                ),
                readers_raw=".pdf:cmp-pref-a,cmp-pref-b",
                disable_raw="",
                report_path=root / "pref.jsonl",
            )
        self.assertEqual(second.rows[0].get("pdf_reader_preference")[0], "pypdf")
        self.assertEqual(left.calls, [])
        self.assertEqual(right.calls, [])


class _ItemsPdf:
    extensions = frozenset({".pdf"})

    def __init__(self, reader_id: str, items: tuple[MillItem, ...]) -> None:
        self.id = reader_id
        self._items = items
        self.calls: list[str] = []

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
        self.calls.append(self.id)
        return MillDocument(
            source=str(path),
            reader_id=self.id,
            locator_type="page",
            items=self._items,
        )


def _compare_stub_reasons(test, left, right, name: str) -> list[str]:
    register_reader(left)
    register_reader(right)
    test.addCleanup(unregister_reader, left.id)
    test.addCleanup(unregister_reader, right.id)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = root / "raw"
        raw.mkdir()
        (raw / name).write_bytes(b"%PDF-1.4 stub")
        result = compare_readers(
            _settings(root),
            readers_raw=f".pdf:{left.id},{right.id}",
            disable_raw="",
            report_path=root / "diff.jsonl",
        )
    reasons: list[str] = []
    for row in result.rows:
        for reason in row.get("reasons") or []:
            if reason not in reasons:
                reasons.append(reason)
    return reasons


if __name__ == "__main__":
    unittest.main()
