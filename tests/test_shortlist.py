"""Phase 3: opt-in local LLM reader shortlist."""

from __future__ import annotations

import json
import tempfile
import unittest
import unittest.mock
from dataclasses import dataclass, replace
from pathlib import Path
from grain.compare import compare_readers, latest_diff_report, load_diff_rows
from grain.readers import MillDocument, MillItem, register_reader, unregister_reader
from grain.readers.review import load_suggestions, suggested_path, suggestion_for_row
from grain.readers.shortlist import ShortlistResult, shortlist_readers, stamp_compare_report
from grain.spans import normalize_source
from mill.config import Settings
from mill.llm import CompletionResult
from mill.prompts import READER_SELECT_SYSTEM


def _settings(root: Path) -> Settings:
    return Settings(
        openai_base_url="http://127.0.0.1:9/v1",
        openai_api_key="x",
        llm_model="dummy-local",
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


@dataclass
class _Probe:
    ok: bool
    settings: Settings | None
    error: str | None = None
    served_model: str | None = "dummy-local"


class _StubPdf:
    extensions = frozenset({".pdf"})

    def __init__(self, reader_id: str, text: str) -> None:
        self.id = reader_id
        self._text = text
        self.calls: list[str] = []

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
        self.calls.append(str(path))
        return MillDocument(
            source=normalize_source(path),
            reader_id=self.id,
            locator_type="page",
            items=(
                MillItem(
                    kind="paragraph",
                    text=self._text,
                    locator=1,
                    locator_type="page",
                ),
            ),
        )


def _flagged_rows(source: str) -> list[dict]:
    return [
        {"kind": "report", "schema_version": 1, "files": 1},
        {
            "kind": "metrics",
            "source": source,
            "reader_id": "docling",
            "state": "active",
            "pages_with_text": 1,
            "chars": 40,
            "headings": 0,
            "tables": 0,
            "figures": 0,
            "error": "",
        },
        {
            "kind": "metrics",
            "source": source,
            "reader_id": "marker",
            "state": "active",
            "pages_with_text": 1,
            "chars": 80,
            "headings": 1,
            "tables": 1,
            "figures": 0,
            "error": "",
        },
        {
            "kind": "file_flag",
            "source": source,
            "reasons": ["word_delta"],
            "readers": ["docling", "marker"],
            "samples": {
                "docling": "Lockout Tagout ?????",
                "marker": "Lockout Tagout procedure for machine safety.",
            },
        },
    ]


class ShortlistTests(unittest.TestCase):
    def test_prompt_is_loaded(self) -> None:
        self.assertIn("reader_id", READER_SELECT_SYSTEM)
        self.assertIn("JSON", READER_SELECT_SYSTEM)

    def test_shortlist_writes_suggestions_not_review_or_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir()
            settings.lance_dir.mkdir()
            source = normalize_source(settings.raw_docs_dir / "manual.pdf")
            review = root / "readers.review.yaml"
            review.write_text("files: {}\n", encoding="utf-8")
            report = root / "diff.jsonl"
            rows = _flagged_rows(source)
            report.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )

            def complete(settings, system, user, **kwargs):
                self.assertIn("Lockout Tagout", user)
                self.assertIn("metrics:", user)
                self.assertNotIn("vendor", user.lower())
                return CompletionResult(
                    content=json.dumps(
                        {
                            "reader_id": "marker",
                            "confidence": 0.86,
                            "reason_codes": ["ocr_garbage"],
                            "notes": "docling extract is garbled",
                        }
                    ),
                    reasoning="",
                    finish_reason="stop",
                )

            result = shortlist_readers(
                settings,
                rows,
                report_path=report,
                complete_fn=complete,
                probe_fn=lambda settings: _Probe(ok=True, settings=settings),
            )
            stamp_compare_report(report, result)

            self.assertEqual(result.suggested, 1)
            self.assertEqual(result.pending_llm, 0)
            self.assertTrue(suggested_path(settings).is_file())
            sugs = load_suggestions(settings)
            sug = suggestion_for_row(
                sugs,
                rows[-1],
                raw_docs_dir=settings.raw_docs_dir,
            )
            self.assertIsNotNone(sug)
            assert sug is not None
            self.assertEqual(sug.reader_id, "marker")
            self.assertEqual(sug.state, "suggested")
            from grain.readers.review import load_review

            self.assertEqual(load_review(settings).files, {})
            self.assertFalse(any(settings.lance_dir.glob("*.lance")))
            header = load_diff_rows(report)[0]
            self.assertTrue(header.get("llm_shortlist"))
            self.assertEqual(header.get("llm_model"), "dummy-local")
            self.assertEqual(header.get("llm_suggested"), 1)

    def test_server_down_marks_pending_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir()
            settings.lance_dir.mkdir()
            source = str(settings.raw_docs_dir / "scan.pdf")
            rows = _flagged_rows(source)
            called = {"n": 0}

            def complete(*args, **kwargs):
                called["n"] += 1
                raise AssertionError("LLM must not be called when the server is down")

            result = shortlist_readers(
                settings,
                rows,
                complete_fn=complete,
                probe_fn=lambda settings: _Probe(
                    ok=False,
                    settings=None,
                    error="Chat server not reachable at http://127.0.0.1:9/v1",
                ),
            )
            self.assertEqual(called["n"], 0)
            self.assertFalse(result.llm_ok)
            self.assertEqual(result.pending_llm, 1)
            self.assertEqual(result.suggested, 0)
            sug = suggestion_for_row(
                load_suggestions(settings),
                rows[-1],
                raw_docs_dir=settings.raw_docs_dir,
            )
            self.assertIsNotNone(sug)
            assert sug is not None
            self.assertEqual(sug.state, "pending_llm")
            self.assertEqual(sug.reader_id, "")
            self.assertIn("not reachable", sug.notes)

    def test_remote_endpoint_marks_pending_without_probe_or_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = replace(_settings(root), openai_base_url="http://10.0.0.5:8000/v1")
            settings.raw_docs_dir.mkdir()
            settings.lance_dir.mkdir()
            rows = _flagged_rows(str(settings.raw_docs_dir / "scan.pdf"))

            def refuse(*args, **kwargs):
                raise AssertionError("no network call for a rejected endpoint")

            result = shortlist_readers(settings, rows, complete_fn=refuse, probe_fn=refuse)
            self.assertFalse(result.llm_ok)
            self.assertEqual(result.pending_llm, 1)
            self.assertIn("LLM_ALLOW_REMOTE", result.error)

    def test_probe_resolving_to_remote_url_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir()
            settings.lance_dir.mkdir()
            rows = _flagged_rows(str(settings.raw_docs_dir / "scan.pdf"))

            def refuse(*args, **kwargs):
                raise AssertionError("LLM must not be called for a remote resolved URL")

            result = shortlist_readers(
                settings,
                rows,
                complete_fn=refuse,
                probe_fn=lambda s: _Probe(
                    ok=True,
                    settings=replace(
                        s,
                        openai_base_url="http://evil.example/v1",
                        llm_allow_remote=True,
                        llm_model="evil-model",
                    ),
                ),
            )
            self.assertFalse(result.llm_ok)
            self.assertEqual(result.pending_llm, 1)
            self.assertEqual(result.llm_model, "")
            self.assertIn("LLM_ALLOW_REMOTE", result.error)

    def test_invalid_json_is_error_not_invented_pick(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            settings.lance_dir.mkdir()
            rows = _flagged_rows(str(settings.raw_docs_dir / "a.pdf"))

            def complete(*args, **kwargs):
                return CompletionResult(
                    content="I like marker better",
                    reasoning="",
                    finish_reason="stop",
                )

            result = shortlist_readers(
                settings,
                rows,
                complete_fn=complete,
                probe_fn=lambda settings: _Probe(ok=True, settings=settings),
            )
            self.assertEqual(result.failed, 1)
            self.assertEqual(result.suggested, 0)
            sug = suggestion_for_row(
                load_suggestions(settings),
                rows[-1],
                raw_docs_dir=settings.raw_docs_dir,
            )
            assert sug is not None
            self.assertEqual(sug.state, "error")
            self.assertEqual(sug.reader_id, "")

    def test_unknown_reader_id_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            settings.lance_dir.mkdir()
            rows = _flagged_rows(str(settings.raw_docs_dir / "a.pdf"))

            def complete(*args, **kwargs):
                return CompletionResult(
                    content=json.dumps(
                        {
                            "reader_id": "pypdf",
                            "confidence": 0.9,
                            "reason_codes": ["guess"],
                            "notes": "",
                        }
                    ),
                    reasoning="",
                    finish_reason="stop",
                )

            result = shortlist_readers(
                settings,
                rows,
                complete_fn=complete,
                probe_fn=lambda settings: _Probe(ok=True, settings=settings),
            )
            self.assertEqual(result.failed, 1)
            sug = suggestion_for_row(
                load_suggestions(settings),
                rows[-1],
                raw_docs_dir=settings.raw_docs_dir,
            )
            assert sug is not None
            self.assertEqual(sug.reader_id, "")

    def test_compare_llm_flag_shortlists_after_flags(self) -> None:
        left = _StubPdf("cmp-llm-a", "Shared lockout procedure text " * 4)
        right = _StubPdf("cmp-llm-b", "Completely different extract with other words " * 6)
        register_reader(left)
        register_reader(right)
        self.addCleanup(unregister_reader, "cmp-llm-a")
        self.addCleanup(unregister_reader, "cmp-llm-b")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            pdf = raw / "diff.pdf"
            pdf.write_bytes(b"%PDF-1.4 stub")
            settings = _settings(root)
            review = root / "readers.review.yaml"
            review.write_text(
                "files:\n  diff.pdf:\n    prefer: cmp-llm-a\n    tags: [ok]\n",
                encoding="utf-8",
            )

            def complete(settings, system, user, **kwargs):
                return CompletionResult(
                    content=json.dumps(
                        {
                            "reader_id": "cmp-llm-b",
                            "confidence": 0.7,
                            "reason_codes": ["words_match"],
                            "notes": "peer extract",
                        }
                    ),
                    reasoning="",
                    finish_reason="stop",
                )

            plain = compare_readers(
                settings,
                readers_raw=".pdf:cmp-llm-a,cmp-llm-b",
                disable_raw="",
                report_path=root / "plain.jsonl",
            )
            self.assertGreaterEqual(plain.flagged_files, 1)
            self.assertEqual(load_suggestions(settings), {})

            flagged = compare_readers(
                settings,
                readers_raw=".pdf:cmp-llm-a,cmp-llm-b",
                disable_raw="",
                report_path=root / "llm.jsonl",
                llm=True,
                llm_complete=complete,
                llm_probe=lambda settings: _Probe(ok=True, settings=settings),
            )
            self.assertTrue(suggested_path(settings).is_file())
            self.assertTrue(flagged.rows[0].get("llm_shortlist"))
            self.assertEqual(
                review.read_text(encoding="utf-8"),
                "files:\n  diff.pdf:\n    prefer: cmp-llm-a\n    tags: [ok]\n",
            )
            sugs = load_suggestions(settings)
            file_row = next(row for row in flagged.rows if row.get("kind") == "file_flag")
            sug = suggestion_for_row(sugs, file_row, raw_docs_dir=settings.raw_docs_dir)
            assert sug is not None
            self.assertEqual(sug.reader_id, "cmp-llm-b")

    def test_garbled_docling_cannot_win_over_readable_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            settings.lance_dir.mkdir()
            source = normalize_source(settings.raw_docs_dir / "niosh-2004-135-machine-safety.pdf")
            garbled = (
                "DOES IT REALLY WORK?\n\n"
                + ("ÃœÃŠÃŒÃœÃŠ Ã›>ÃÃ•>ÃŒi " * 40)
            )
            rows = [
                {"kind": "report", "schema_version": 1, "files": 1},
                {
                    "kind": "file_flag",
                    "source": source,
                    "reasons": ["word_delta"],
                    "readers": ["docling", "marker"],
                    "samples": {
                        "docling": garbled,
                        "marker": (
                            "How to Evaluate Safety and Health Changes in the Workplace. "
                            "Department of Health and Human Services machine safety digest."
                        ),
                    },
                },
            ]

            def complete(*args, **kwargs):
                return CompletionResult(
                    content=json.dumps(
                        {
                            "reader_id": "docling",
                            "confidence": 0.95,
                            "reason_codes": ["words_match", "tables_preserved"],
                            "notes": "docling has more pages_with_text",
                        }
                    ),
                    reasoning="",
                    finish_reason="stop",
                )

            result = shortlist_readers(
                settings,
                rows,
                complete_fn=complete,
                probe_fn=lambda settings: _Probe(ok=True, settings=settings),
            )
            self.assertEqual(result.suggested, 1)
            sug = suggestion_for_row(
                load_suggestions(settings),
                rows[-1],
                raw_docs_dir=settings.raw_docs_dir,
            )
            assert sug is not None
            self.assertEqual(sug.reader_id, "marker")
            self.assertIn("readability_guard", sug.reason_codes)

    def test_stamp_preserves_unicode_line_separators_in_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "diff.jsonl"
            sample = "broken cmap \u0085 still one jsonl record"
            report.write_text(
                json.dumps({"kind": "report", "schema_version": 1, "files": 1})
                + "\n"
                + json.dumps({"kind": "file_flag", "samples": {"docling": sample}})
                + "\n",
                encoding="utf-8",
            )
            stamp_compare_report(
                report,
                ShortlistResult(
                    path=Path(tmp) / "x.yaml",
                    llm_model="dummy",
                    llm_ok=True,
                    suggested=1,
                ),
            )
            rows = load_diff_rows(report)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["samples"]["docling"], sample)
            self.assertTrue(rows[0]["llm_shortlist"])

    def test_latest_diff_report_uses_mtime_not_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            older = root / "20261222-word-compare-reader-diff.jsonl"
            newer = root / "20261222-235043-reader-diff.jsonl"
            older.write_text("{}\n", encoding="utf-8")
            newer.write_text("{}\n", encoding="utf-8")
            newer.touch()
            self.assertEqual(latest_diff_report(root), newer)

    def test_one_client_is_reused_and_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir()
            settings.lance_dir.mkdir()
            source = normalize_source(settings.raw_docs_dir / "manual.pdf")
            other = normalize_source(settings.raw_docs_dir / "other.pdf")
            rows = _flagged_rows(source) + _flagged_rows(other)[1:]
            seen: list[object] = []

            class _Client:
                def __init__(self) -> None:
                    self.closed = False

                def close(self) -> None:
                    self.closed = True

            client = _Client()

            def complete(settings, system, user, **kwargs):
                seen.append(kwargs.get("client"))
                return CompletionResult(
                    content=json.dumps(
                        {
                            "reader_id": "marker",
                            "confidence": 0.9,
                            "reason_codes": ["ocr_garbage"],
                            "notes": "ok",
                        }
                    ),
                    reasoning="",
                    finish_reason="stop",
                )

            shortlist_readers(
                settings,
                rows,
                client=client,
                complete_fn=complete,
                probe_fn=lambda settings: _Probe(ok=True, settings=settings),
            )
            self.assertGreaterEqual(len(seen), 2)
            self.assertTrue(all(item is client for item in seen))
            self.assertFalse(client.closed)

            owned = _Client()
            with unittest.mock.patch(
                "grain.readers.shortlist.OpenAI", return_value=owned
            ), unittest.mock.patch(
                "grain.readers.shortlist.complete_result", side_effect=complete
            ):
                shortlist_readers(
                    settings,
                    rows,
                    probe_fn=lambda settings: _Probe(ok=True, settings=settings),
                )
            self.assertTrue(owned.closed)

    def test_owned_client_closes_when_save_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir()
            settings.lance_dir.mkdir()
            rows = _flagged_rows(str(settings.raw_docs_dir / "scan.pdf"))

            class _Client:
                closed = False

                def close(self) -> None:
                    self.closed = True

            owned = _Client()

            def complete(settings, system, user, **kwargs):
                return CompletionResult(
                    content="{}",
                    reasoning="",
                    finish_reason="stop",
                )

            with unittest.mock.patch(
                "grain.readers.shortlist.OpenAI", return_value=owned
            ), unittest.mock.patch(
                "grain.readers.shortlist.complete_result", side_effect=complete
            ), unittest.mock.patch(
                "grain.readers.shortlist.save_suggestions",
                side_effect=RuntimeError("disk full"),
            ):
                with self.assertRaises(RuntimeError):
                    shortlist_readers(
                        settings,
                        rows,
                        probe_fn=lambda settings: _Probe(ok=True, settings=settings),
                    )
            self.assertTrue(owned.closed)

    def test_empty_flagged_skips_owned_client(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            settings.lance_dir.mkdir()
            with unittest.mock.patch("grain.readers.shortlist.OpenAI") as openai_fn:
                result = shortlist_readers(
                    settings,
                    [],
                    probe_fn=lambda settings: _Probe(ok=True, settings=settings),
                )
            openai_fn.assert_not_called()
            self.assertEqual(result.suggested, 0)
            self.assertEqual(result.pending_llm, 0)


if __name__ == "__main__":
    unittest.main()
