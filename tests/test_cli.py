"""CLI commands call shared Mill façades (LLM-free by default)."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from app.cli import app
from mill.config import ChatProbe, Settings
from mill.pipeline import QueryError, QueryResult
from mill.runtime import Mill, WarmupReport


def _settings(tmp: Path) -> Settings:
    return Settings(
        openai_base_url="http://127.0.0.1:8888/v1",
        openai_api_key="local",
        llm_model="auto",
        embedding_model="test-embed",
        raw_docs_dir=tmp / "raw",
        lance_dir=tmp / "lance",
        collection_name="test",
        top_k=5,
        min_cosine=0.25,
        chunk_size=800,
        chunk_overlap=120,
        llm_temperature=0.1,
        llm_max_tokens=128,
        llm_thinking_budget=None,
        context_window=2048,
        allow_external_calls=False,
        embedding_refresh=False,
    )


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_doctor_llm_free_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            with (
                patch("app.cli.load_settings", return_value=settings),
                patch("app.cli.probe_chat") as probe_fn,
            ):
                result = self.runner.invoke(app, ["doctor"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("LLM-free", result.stdout)
        self.assertIn("readers:", result.stdout)
        self.assertIn("pypdf:", result.stdout)
        probe_fn.assert_not_called()

    def test_compare_readers_writes_report(self):
        seed = Path("data/raw/osha/osha3075-controlling-electrical-hazards.pdf")
        if not seed.is_file():
            self.skipTest("seed PDF missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            dest = raw / seed.name
            dest.write_bytes(seed.read_bytes())
            settings = replace(_settings(root), reader_timeout_s=1)
            out = root / "cli-diff.jsonl"
            with patch("app.cli.load_settings", return_value=settings):
                result = self.runner.invoke(
                    app,
                    [
                        "compare-readers",
                        "--readers",
                        ".pdf:pypdf",
                        "--timeout",
                        "0",
                        "--out",
                        str(out),
                    ],
                )
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("report:", result.stdout)
            self.assertTrue(out.is_file())
            header = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(header["timeout_s"], 0)

    def test_readers_lists_unavailable_optional_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            with patch("app.cli.load_settings", return_value=settings):
                result = self.runner.invoke(app, ["readers"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("pypdf: active", result.stdout)
        self.assertIn("docling:", result.stdout)
        self.assertIn("mineru:", result.stdout)

    def test_doctor_chat_probe_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            resolved = replace(settings, llm_model="served")
            probe = ChatProbe(
                ok=True,
                base_url=resolved.openai_base_url,
                reachable=True,
                auth_ok=True,
                served_model="served",
                settings=resolved,
            )
            with (
                patch("app.cli.load_settings", return_value=settings),
                patch("app.cli.probe_chat", return_value=probe),
            ):
                result = self.runner.invoke(app, ["doctor", "--chat"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("llm: OK", result.stdout)

    def test_doctor_chat_probe_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            probe = ChatProbe(
                ok=False,
                base_url=settings.openai_base_url,
                reachable=False,
                auth_ok=False,
                served_model=None,
                settings=None,
                error="down",
            )
            with (
                patch("app.cli.load_settings", return_value=settings),
                patch("app.cli.probe_chat", return_value=probe),
            ):
                result = self.runner.invoke(app, ["doctor", "--chat"])
        self.assertEqual(result.exit_code, 1)

    def test_status_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            (root / "raw").mkdir()
            with (
                patch("app.cli.load_settings", return_value=settings),
                patch(
                    "app.cli.corpus_coverage_for",
                    return_value=type(
                        "C",
                        (),
                        {
                            "corpus": [],
                            "ingested": [],
                            "missing": [],
                            "extra": [],
                            "failed": [],
                            "duplicates": [],
                        },
                    )(),
                ),
            ):
                result = self.runner.invoke(app, ["status", "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["corpus"], 0)

    def test_query_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            mill = Mill(settings)
            mill.query = MagicMock(  # type: ignore[method-assign]
                return_value=QueryResult(
                    query="what is loto?",
                    effective_query="what is loto?",
                    span_ids=["deadbeefcafebabe"],
                    spans=[
                        {
                            "id": "deadbeefcafebabe",
                            "source": "osha3120.pdf",
                            "page": 7,
                            "score": 6.5,
                        }
                    ],
                    trace=["search", "filter", "rerank"],
                    run={"id": "test-run"},
                )
            )
            report = WarmupReport(embeddings_ok=True, reranker_ok=True, index_ok=True)
            with patch("app.cli.open_mill", return_value=(mill, report)):
                result = self.runner.invoke(app, ["query", "what is loto?", "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["span_ids"], ["deadbeefcafebabe"])
        self.assertEqual(payload["run_id"], "test-run")
        self.assertEqual(payload["spans"][0]["page"], 7)
        self.assertNotIn("text", payload["spans"][0])

    def test_query_json_error_includes_run_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            mill = Mill(settings)
            mill.query = MagicMock(  # type: ignore[method-assign]
                side_effect=QueryError(
                    "embedder down",
                    run={"id": "error-run", "trace": ["search"], "effective_query": "loto"},
                )
            )
            report = WarmupReport(embeddings_ok=True, reranker_ok=True, index_ok=True)
            with patch("app.cli.open_mill", return_value=(mill, report)):
                result = self.runner.invoke(app, ["query", "what is loto?", "--json"])
        self.assertEqual(result.exit_code, 1, result.output)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["outcome"], "error")
        self.assertEqual(payload["run_id"], "error-run")
        self.assertEqual(payload["error"], "embedder down")
        self.assertEqual(payload["span_ids"], [])

    def test_retrieve_json_uses_mill(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            mill = Mill(settings)
            mill.retrieve = MagicMock(  # type: ignore[method-assign]
                return_value=[
                    {
                        "id": "c1",
                        "text": "LOTO isolates energy.",
                        "metadata": {"source": "osha.pdf", "page": 2},
                        "cosine": 0.9,
                    }
                ]
            )
            report = WarmupReport(embeddings_ok=True, index_ok=True, index_count=1)
            with patch("app.cli.open_mill", return_value=(mill, report)):
                result = self.runner.invoke(
                    app, ["retrieve", "what is loto", "--json", "--k", "3"]
                )
        self.assertEqual(result.exit_code, 0, result.output)
        payload = json.loads(result.stdout)
        self.assertEqual(payload[0]["source"], "osha.pdf")
        self.assertEqual(payload[0]["page"], 2)
        self.assertNotIn("text", payload[0])
        mill.retrieve.assert_called_once_with("what is loto", k=3)

    def test_resolve_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            mill = Mill(settings)
            mill.resolve = MagicMock(  # type: ignore[method-assign]
                return_value=[
                    {
                        "id": "deadbeefcafebabe",
                        "text": "LOTO isolates energy.",
                        "metadata": {"source": "/raw/osha.pdf", "page": 2},
                    }
                ]
            )
            report = WarmupReport(index_ok=True)
            with patch("app.cli.open_mill", return_value=(mill, report)):
                result = self.runner.invoke(
                    app, ["resolve", "deadbeefcafebabe", "--json"]
                )
        self.assertEqual(result.exit_code, 0, result.output)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["spans"][0]["id"], "deadbeefcafebabe")
        self.assertEqual(payload["spans"][0]["text"], "LOTO isolates energy.")
        self.assertEqual(payload["spans"][0]["headings"], [])
        mill.resolve.assert_called_once_with(["deadbeefcafebabe"], expand=False)


if __name__ == "__main__":
    unittest.main()
