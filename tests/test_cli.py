"""CLI commands call shared Mill façades (LLM-free by default)."""

from __future__ import annotations

import json
import os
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
from tests.helpers import synthetic_pdf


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
        self._umask = os.umask(0o022)
        os.umask(self._umask)

    def tearDown(self) -> None:
        os.umask(self._umask)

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
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            synthetic_pdf(raw / "synthetic-electrical.pdf")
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
            from grain.store import init_corpus

            init_corpus(settings)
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

    def test_config_show_json_and_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("TOP_K=7\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                shown = self.runner.invoke(app, ["config", "show", "--json"])
                grouped = self.runner.invoke(
                    app, ["config", "show", "--group", "scoring", "--json"]
                )
        self.assertEqual(shown.exit_code, 0, shown.output)
        rows = json.loads(shown.stdout)
        by_key = {row["key"]: row for row in rows}
        self.assertEqual(by_key["TOP_K"]["value"], "7")
        self.assertTrue(by_key["TOP_K"]["overridden"])
        self.assertFalse(by_key["RAW_DOCS_DIR"]["overridden"])
        self.assertFalse(by_key["LANCE_DIR"]["overridden"])
        self.assertEqual(by_key["OPENAI_API_KEY"]["value"], "local")
        self.assertEqual(grouped.exit_code, 0, grouped.output)
        groups = {row["group"] for row in json.loads(grouped.stdout)}
        self.assertEqual(groups, {"scoring"})

    def test_query_and_retrieve_reject_nonpositive_counts(self):
        query_k = self.runner.invoke(app, ["query", "loto", "--k", "0"])
        query_n = self.runner.invoke(app, ["query", "loto", "--top-n", "0"])
        retrieve_k = self.runner.invoke(app, ["retrieve", "loto", "--k", "0"])
        self.assertNotEqual(query_k.exit_code, 0, query_k.output)
        self.assertNotEqual(query_n.exit_code, 0, query_n.output)
        self.assertNotEqual(retrieve_k.exit_code, 0, retrieve_k.output)

    def test_config_set_valid_invalid_and_rebuild_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("TOP_K=10\nCHUNK_SIZE=800\nCHUNK_OVERLAP=120\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                bad = self.runner.invoke(app, ["config", "set", "TOP_K=0"])
                overlap = self.runner.invoke(
                    app, ["config", "set", "CHUNK_OVERLAP=800"]
                )
                good = self.runner.invoke(
                    app, ["config", "set", "FILTER_MIN_SCORE=0.4", "CHUNK_SIZE=900"]
                )
            self.assertEqual(bad.exit_code, 1, bad.output)
            self.assertEqual(overlap.exit_code, 1, overlap.output)
            self.assertEqual(good.exit_code, 0, good.output)
            self.assertIn("FILTER_MIN_SCORE=0.4", good.stdout)
            self.assertIn("ingest --rebuild", good.stdout)
            text = env_path.read_text(encoding="utf-8")
            self.assertIn("FILTER_MIN_SCORE=0.4", text)
            self.assertIn("CHUNK_SIZE=900", text)
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                nan = self.runner.invoke(app, ["config", "set", "FILTER_MIN_SCORE=nan"])
            self.assertEqual(nan.exit_code, 1, nan.output)

    def test_config_set_updates_duplicate_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("TOP_K=5\nTOP_K=7\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                result = self.runner.invoke(app, ["config", "set", "TOP_K=9"])
                from mill.config import load_settings

                loaded = load_settings(dotenv_path=env_path)
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(loaded.top_k, 9)
            self.assertEqual(env_path.read_text(encoding="utf-8").count("TOP_K="), 1)

    def test_config_set_updates_export_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("TOP_K=5\nexport TOP_K=7\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                result = self.runner.invoke(app, ["config", "set", "TOP_K=9"])
                from mill.config import load_settings

                loaded = load_settings(dotenv_path=env_path)
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(loaded.top_k, 9)
            self.assertNotIn("export TOP_K", env_path.read_text(encoding="utf-8"))

    def test_config_set_and_reset_do_not_export_to_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("TOP_K=5\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                set_result = self.runner.invoke(
                    app, ["config", "set", "TOP_K=9", "OPENAI_API_KEY=file-secret"]
                )
                after_set = dict(os.environ)
                reset_result = self.runner.invoke(app, ["config", "reset", "TOP_K"])
                after_reset = dict(os.environ)
            self.assertEqual(set_result.exit_code, 0, set_result.output)
            self.assertEqual(reset_result.exit_code, 0, reset_result.output)
            self.assertEqual(after_set, {})
            self.assertEqual(after_reset, {})
            self.assertNotIn("file-secret", set_result.output)
            self.assertIn("OPENAI_API_KEY=file-secret", env_path.read_text(encoding="utf-8"))

    def test_config_reset_repairs_malformed_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("TOP_K=not-a-number\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                result = self.runner.invoke(app, ["config", "reset", "TOP_K"])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("TOP_K=10", env_path.read_text(encoding="utf-8"))

    def test_config_set_rejects_overlap_hidden_by_shell_chunk_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("CHUNK_SIZE=500\nCHUNK_OVERLAP=120\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {"CHUNK_SIZE": "2000"}, clear=True),
            ):
                result = self.runner.invoke(app, ["config", "set", "CHUNK_OVERLAP=700"])
            self.assertEqual(result.exit_code, 1, result.output)
            text = env_path.read_text(encoding="utf-8")
            self.assertIn("CHUNK_OVERLAP=120", text)
            self.assertNotIn("CHUNK_OVERLAP=700", text)

    def test_config_reset_restores_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("TOP_K=3\nRAW_DOCS_DIR=/keep/me\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                one = self.runner.invoke(app, ["config", "reset", "TOP_K"])
                all_keys = self.runner.invoke(app, ["config", "reset", "--all"])
            self.assertEqual(one.exit_code, 0, one.output)
            self.assertEqual(all_keys.exit_code, 0, all_keys.output)
            text = env_path.read_text(encoding="utf-8")
            self.assertIn("TOP_K=10", text)
            self.assertIn("RAW_DOCS_DIR=/keep/me", text)
            self.assertNotIn("Rebuild required", all_keys.output)

    def test_config_set_rejects_stage_typos_empty_keys_and_newlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("MILL_LLM_STAGES=rewrite\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                typo = self.runner.invoke(app, ["config", "set", "MILL_LLM_STAGES=rewrit"])
                empty = self.runner.invoke(app, ["config", "set", "EMBEDDING_MODEL="])
                newline = self.runner.invoke(
                    app, ["config", "set", "COLLECTION_NAME=foo\nTOP_K=999"]
                )
            self.assertEqual(typo.exit_code, 1, typo.output)
            self.assertEqual(empty.exit_code, 1, empty.output)
            self.assertEqual(newline.exit_code, 1, newline.output)
            self.assertIn("MILL_LLM_STAGES=rewrite", env_path.read_text(encoding="utf-8"))

    def test_config_repair_one_malformed_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("TOP_K=bad\nFILTER_MIN_SCORE=nan\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                reset = self.runner.invoke(app, ["config", "reset", "TOP_K"])
            self.assertEqual(reset.exit_code, 0, reset.output)
            text = env_path.read_text(encoding="utf-8")
            self.assertIn("TOP_K=10", text)
            self.assertIn("FILTER_MIN_SCORE=nan", text)
            env_path.write_text("TOP_K=bad\nFILTER_MIN_SCORE=nan\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                saved = self.runner.invoke(app, ["config", "set", "TOP_K=10"])
            self.assertEqual(saved.exit_code, 0, saved.output)
            self.assertIn("TOP_K=10", env_path.read_text(encoding="utf-8"))

    def test_config_reset_all_rejects_keys_and_skips_unchanged_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("TOP_K=3\nCHUNK_SIZE=900\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                mixed = self.runner.invoke(app, ["config", "reset", "TOP_K", "--all"])
                rebuilt = self.runner.invoke(app, ["config", "reset", "--all"])
            self.assertEqual(mixed.exit_code, 1, mixed.output)
            self.assertEqual(rebuilt.exit_code, 0, rebuilt.output)
            self.assertIn("Rebuild required for: CHUNK_SIZE", rebuilt.output)
            self.assertNotIn("EMBEDDING_MODEL", rebuilt.output.split("Rebuild required for:")[-1])

    def test_retrieve_rejects_out_of_range_min_cosine(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            mill = Mill(settings)
            mill.retrieve = MagicMock(return_value=[])  # type: ignore[method-assign]
            report = WarmupReport(
                embeddings_ok=True, reranker_ok=True, index_ok=True, index_count=0
            )
            with patch("app.cli.open_mill", return_value=(mill, report)):
                mill.retrieve.side_effect = ValueError("min_cosine must be <= 1.0, got 2.0")
                result = self.runner.invoke(
                    app, ["retrieve", "q", "--min-cosine", "2.0"]
                )
        self.assertEqual(result.exit_code, 1, result.output)
        combined = f"{result.output}\n{result.stderr}"
        self.assertIn("Retrieve error:", combined)
        self.assertNotIn("Traceback", combined)

    def test_config_reset_rejects_invalid_chunk_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("CHUNK_SIZE=2000\nCHUNK_OVERLAP=1000\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                result = self.runner.invoke(app, ["config", "reset", "CHUNK_SIZE"])
            self.assertEqual(result.exit_code, 1, result.output)
            self.assertIn("CHUNK_SIZE=2000", env_path.read_text(encoding="utf-8"))

    def test_query_and_resolve_override_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            mill = Mill(settings)
            mill.query = MagicMock(  # type: ignore[method-assign]
                return_value=QueryResult(
                    query="q",
                    effective_query="q",
                    span_ids=[],
                    spans=[],
                    trace=[],
                    run={"id": "r"},
                )
            )
            mill.resolve = MagicMock(  # type: ignore[method-assign]
                return_value=[
                    {
                        "id": "deadbeefcafebabe",
                        "text": "LOTO isolates energy.",
                        "metadata": {"source": "/raw/osha.pdf", "page": 2},
                    }
                ]
            )
            mill.retrieve = MagicMock(return_value=[])  # type: ignore[method-assign]
            report = WarmupReport(
                embeddings_ok=True, reranker_ok=True, index_ok=True, index_count=0
            )
            with patch("app.cli.open_mill", return_value=(mill, report)):
                query = self.runner.invoke(
                    app,
                    [
                        "query",
                        "q",
                        "--json",
                        "--min-cosine",
                        "0.5",
                        "--filter-min-score",
                        "0.3",
                        "--overlap-weight",
                        "0.2",
                    ],
                )
                retrieve = self.runner.invoke(
                    app, ["retrieve", "q", "--json", "--min-cosine", "0.4"]
                )
                resolve = self.runner.invoke(
                    app,
                    ["resolve", "deadbeefcafebabe", "--json", "--expand-budget", "500"],
                )
        self.assertEqual(query.exit_code, 0, query.output)
        mill.query.assert_called_once()
        kwargs = mill.query.call_args.kwargs
        self.assertEqual(kwargs["min_cosine"], 0.5)
        self.assertEqual(kwargs["filter_min_score"], 0.3)
        self.assertEqual(kwargs["overlap_weight"], 0.2)
        self.assertEqual(retrieve.exit_code, 0, retrieve.output)
        mill.retrieve.assert_called_once_with("q", k=None, min_cosine=0.4)
        self.assertEqual(resolve.exit_code, 0, resolve.output)
        mill.resolve.assert_called_once_with(
            ["deadbeefcafebabe"], expand=True, expand_budget=500
        )

    def test_review_and_needles_import_export_use_state_db(self):
        from grain.needles.review import load_overrides
        from grain.readers.review import load_review
        from grain.store.corpus import init_corpus

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir(parents=True)
            init_corpus(settings)
            review_yaml = root / "review.yaml"
            review_yaml.write_text(
                "files:\n  note.txt:\n    prefer: text\n    tags: [ok]\n    notes: keep\n",
                encoding="utf-8",
            )
            needles_yaml = root / "needles.yaml"
            needles_yaml.write_text(
                "include:\n  - raw: lockout tagout\n    key: loto\n    aliases: [lock-out]\n"
                "exclude:\n  - north boiler\n"
                "aliases:\n  lock-out: loto\n",
                encoding="utf-8",
            )
            review_out = root / "review-out.yaml"
            needles_out = root / "needles-out.yaml"
            with patch("app.cli.load_settings", return_value=settings):
                imported_review = self.runner.invoke(app, ["review", "import", str(review_yaml)])
                imported_needles = self.runner.invoke(
                    app, ["needles", "import", str(needles_yaml)]
                )
                exported_review = self.runner.invoke(app, ["review", "export", str(review_out)])
                exported_needles = self.runner.invoke(
                    app, ["needles", "export", str(needles_out)]
                )
            self.assertEqual(imported_review.exit_code, 0, imported_review.output)
            self.assertEqual(imported_needles.exit_code, 0, imported_needles.output)
            self.assertEqual(exported_review.exit_code, 0, exported_review.output)
            self.assertEqual(exported_needles.exit_code, 0, exported_needles.output)
            stored = load_review(settings)
            self.assertIn("note.txt", stored.files)
            self.assertEqual(stored.files["note.txt"].prefer, "text")
            overrides = load_overrides(settings)
            self.assertEqual(overrides.include[0]["key"], "loto")
            self.assertIn("lock-out", overrides.include[0]["aliases"])
            exported_review_state = load_review(review_out)
            self.assertEqual(exported_review_state.files["note.txt"].prefer, "text")
            exported_overrides = load_overrides(needles_out)
            self.assertEqual(exported_overrides.include[0]["key"], "loto")
            self.assertIn("lock-out", exported_overrides.include[0]["aliases"])
            self.assertEqual(review_out.stat().st_mode & 0o777, 0o600)
            self.assertEqual(needles_out.stat().st_mode & 0o777, 0o600)

    def test_cli_sets_private_umask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            with patch("app.cli.load_settings", return_value=settings):
                result = self.runner.invoke(app, ["readers"])
        self.assertEqual(result.exit_code, 0, result.output)
        current = os.umask(self._umask)
        os.umask(current)
        self.assertEqual(current, 0o077)

    def test_check_perms_reports_without_repair_then_fix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lance = root / "lance"
            lance.mkdir()
            os.chmod(lance, 0o755)
            state = lance / "state.db"
            state.write_bytes(b"db")
            os.chmod(state, 0o644)
            wal = lance / "state.db-wal"
            wal.write_bytes(b"wal")
            os.chmod(wal, 0o644)
            shm = lance / "state.db-shm"
            shm.write_bytes(b"shm")
            os.chmod(shm, 0o644)
            env = root / "synthetic.env"
            env.write_text("TOP_K=5\n", encoding="utf-8")
            os.chmod(env, 0o644)
            settings = replace(_settings(root), lance_dir=lance)
            with (
                patch("app.cli.load_settings", return_value=settings),
                patch("app.cli.default_dotenv_path", return_value=env),
            ):
                reported = self.runner.invoke(app, ["maintenance", "check-perms"])
                self.assertEqual(reported.exit_code, 1, reported.output)
                self.assertIn(str(state), reported.output)
                self.assertEqual(state.stat().st_mode & 0o777, 0o644)
                self.assertEqual(wal.stat().st_mode & 0o777, 0o644)
                self.assertEqual(shm.stat().st_mode & 0o777, 0o644)
                self.assertEqual(env.stat().st_mode & 0o777, 0o644)
                repaired = self.runner.invoke(
                    app, ["maintenance", "check-perms", "--fix"]
                )
            self.assertEqual(repaired.exit_code, 0, repaired.output)
            self.assertEqual(lance.stat().st_mode & 0o777, 0o700)
            self.assertEqual(state.stat().st_mode & 0o777, 0o600)
            self.assertEqual(wal.stat().st_mode & 0o777, 0o600)
            self.assertEqual(shm.stat().st_mode & 0o777, 0o600)
            self.assertEqual(env.stat().st_mode & 0o777, 0o600)

    def test_check_perms_leaves_owner_only_strict_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lance = root / "lance"
            lance.mkdir()
            os.chmod(lance, 0o700)
            strict = lance / "strict.db"
            strict.write_bytes(b"db")
            os.chmod(strict, 0o400)
            env = root / "synthetic.env"
            env.write_text("TOP_K=5\n", encoding="utf-8")
            os.chmod(env, 0o600)
            settings = replace(_settings(root), lance_dir=lance)
            with (
                patch("app.cli.load_settings", return_value=settings),
                patch("app.cli.default_dotenv_path", return_value=env),
            ):
                reported = self.runner.invoke(app, ["maintenance", "check-perms"])
            self.assertEqual(reported.exit_code, 0, reported.output)
            self.assertEqual(strict.stat().st_mode & 0o777, 0o400)

    def test_query_no_log_flag(self):
        from grain.store.corpus import init_corpus
        from mill.runs import audit_db_path, iter_runs

        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), reranker_model=None)
            settings.raw_docs_dir.mkdir()
            init_corpus(settings)
            mill = Mill(settings)
            mill.retrieve = MagicMock(return_value=[])
            report = WarmupReport(embeddings_ok=True, reranker_ok=True, index_ok=True)
            with patch("app.cli.open_mill", return_value=(mill, report)):
                quiet = self.runner.invoke(app, ["query", "lockout", "--json", "--no-log"])
                self.assertEqual(quiet.exit_code, 0, quiet.output)
                self.assertIsNone(json.loads(quiet.stdout)["run_id"])
                self.assertFalse(audit_db_path(settings).exists())
                loud = self.runner.invoke(app, ["query", "lockout", "--json"])
            self.assertEqual(loud.exit_code, 0, loud.output)
            self.assertEqual(
                [run["id"] for run in iter_runs(settings)],
                [json.loads(loud.stdout)["run_id"]],
            )

    def test_maintenance_archive_runs(self):
        from datetime import datetime, timezone

        from grain.store.corpus import init_corpus
        from mill.runs import RunArchiveError, append_run

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            init_corpus(settings)
            with patch("mill.runs._now", return_value=datetime(2020, 1, 1, tzinfo=timezone.utc)):
                append_run({"id": "old", "outcome": "empty"}, settings=settings)
            command = ["maintenance", "archive-runs"]
            with patch("app.cli.load_settings", return_value=replace(settings, run_retention_days=0)):
                off = self.runner.invoke(app, command)
            self.assertEqual(off.exit_code, 0, off.output)
            self.assertIn("off", off.stdout)
            with patch("app.cli.load_settings", return_value=settings):
                with patch("mill.runs.archive_runs", side_effect=RunArchiveError("no room")):
                    failed = self.runner.invoke(app, command)
                done = self.runner.invoke(app, command)
            self.assertEqual(failed.exit_code, 1)
            self.assertIn("no room", failed.output)
            self.assertEqual(done.exit_code, 0, done.output)
            self.assertIn("days archived: 1", done.stdout)
            self.assertIn("runs archived: 1", done.stdout)

    def test_runs_export_and_clear_archive(self):
        from datetime import datetime, timezone

        from grain.store.corpus import init_corpus
        from mill.runs import append_run, archive_runs, iter_runs

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            init_corpus(settings)
            for day in (1, 2):
                with patch("mill.runs._now", return_value=datetime(2020, 1, day, tzinfo=timezone.utc)):
                    append_run({"id": f"r{day}", "outcome": "empty"}, settings=settings)
            archive_runs(settings)
            out = str(Path(tmp) / "runs.zip")
            with patch("app.cli.load_settings", return_value=settings):
                def call(*args):
                    return self.runner.invoke(app, ["runs", *args])

                exported = call("export", "--out", out, "--since", "2020-01-02", "--until", "2020-01-02")
                self.assertEqual(exported.exit_code, 0, exported.output)
                self.assertIn("exported 1 runs over 1 days", exported.stdout)
                self.assertEqual(call("export", "--out", out).exit_code, 1)
                self.assertEqual(call("export", "--out", out + "2", "--since", "soon").exit_code, 1)
                refused = call("clear-archive")
                self.assertEqual(refused.exit_code, 1)
                self.assertIn("--yes", refused.output)
                self.assertEqual(len(list(iter_runs(settings))), 2)
                cleared = call("clear-archive", "--yes", "--through", "2020-01-01")
                self.assertEqual(cleared.exit_code, 0, cleared.output)
                self.assertIn("days cleared: 1", cleared.stdout)
            self.assertEqual([run["id"] for run in iter_runs(settings)], ["r2"])


    def test_watch_status_reports_health_without_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "secret-name.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            settings = _settings(root)
            from grain.store import init_corpus

            init_corpus(settings)
            with patch("app.cli.load_settings", return_value=settings):
                result = self.runner.invoke(app, ["watch", "--status"])
                payload = self.runner.invoke(app, ["watch", "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("watch:", result.stdout)
        self.assertNotIn("secret-name.txt", result.stdout)
        self.assertEqual(payload.exit_code, 0, payload.output)
        self.assertNotIn("secret-name.txt", payload.stdout)

    def test_status_json_includes_watch_without_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "secret-name.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            settings = _settings(root)
            from grain.store import init_corpus

            init_corpus(settings)
            with patch("app.cli.load_settings", return_value=settings):
                result = self.runner.invoke(app, ["status", "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        payload = json.loads(result.stdout)
        self.assertIn("watch", payload)
        self.assertIn("roots", payload)
        self.assertNotIn("secret-name.txt", json.dumps(payload["watch"]))
        self.assertNotIn("secret-name.txt", json.dumps(payload["roots"]))

    def test_watch_once_ingests_settled_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "keep.txt").write_text(
                "Lockout tagout procedure.", encoding="utf-8"
            )
            settings = replace(
                _settings(root),
                watch_poll_interval_s=0.1,
                watch_settle_s=0.0,
                watch_batch_max_wait_s=0.0,
                watch_batch_max_ops=2,
            )
            from grain.store import init_corpus, open_store
            from tests.test_store import _FakeEmbeddings

            init_corpus(settings)
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            report = WarmupReport(embeddings_ok=True)

            def _open(*_args, **_kwargs):
                return mill, report

            with (
                patch("app.cli.load_settings", return_value=settings),
                patch("app.cli.open_mill", side_effect=_open),
            ):
                result = self.runner.invoke(app, ["watch", "--once"])
            self.assertEqual(result.exit_code, 0, result.output)
            store = open_store(settings)
            try:
                row = store.document_row("default:keep.txt")
                self.assertIsNotNone(row)
                self.assertEqual(row["status"], "ok")
            finally:
                store.close()
            mill.close()


if __name__ == "__main__":
    unittest.main()
