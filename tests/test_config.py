"""Settings load stays offline; chat probes are explicit."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from dataclasses import fields

import httpx

from mill.config import (
    CONFIG_SPECS,
    DEFAULT_EXPAND_MAX_CHARS,
    DEFAULT_FILTER_OVERLAP_WEIGHT,
    DEFAULT_OPENAI_BASE_URL,
    DERIVED_SETTINGS_ATTRS,
    ChatProbe,
    EndpointPolicyError,
    Settings,
    apply_query_overrides,
    check_bearer_token_valid,
    check_endpoint_url,
    config_keys_changed,
    endpoint_test_settings,
    env_value,
    find_reachable_openai_base_url,
    llm_http_client,
    load_file_settings,
    load_settings,
    local_http_client,
    ping_openai_base_url,
    spec_is_overridden,
    probe_chat,
    reset_env_values,
    runtime_reload_needed,
    save_env_values,
    spec_for,
    validate_config_updates,
    validate_saved_config_updates,
)
from grain.hygiene import DEFAULT_ROLE_PENALTY_NOISE, DEFAULT_ROLE_PENALTY_TABLE


class ConfigTests(unittest.TestCase):
    def test_load_settings_offline_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "empty.env"
            env_path.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(dotenv_path=env_path)
        self.assertEqual(settings.openai_base_url, DEFAULT_OPENAI_BASE_URL)
        self.assertEqual(settings.openai_api_key, "local")
        self.assertEqual(settings.llm_model, "auto")
        self.assertEqual(settings.collection_name, "corpus")
        self.assertEqual(settings.store_backend, "lance")
        self.assertFalse(settings.allow_external_calls)
        self.assertEqual(settings.ingest_batch_size, 128)
        self.assertEqual(settings.top_k, 10)
        self.assertEqual(settings.filter_min_score, 0.2)
        self.assertEqual(settings.reader_timeout_s, 0)
        self.assertEqual(settings.filter_overlap_weight, DEFAULT_FILTER_OVERLAP_WEIGHT)
        self.assertEqual(settings.role_penalty_table, DEFAULT_ROLE_PENALTY_TABLE)
        self.assertEqual(settings.role_penalty_noise, DEFAULT_ROLE_PENALTY_NOISE)
        self.assertEqual(settings.expand_max_chars, DEFAULT_EXPAND_MAX_CHARS)
        self.assertEqual(settings.rerank_pool_min, 12)
        self.assertEqual(settings.filter_precap_mult, 3)
        self.assertEqual(settings.needle_limit_mult, 3)
        self.assertEqual(settings.needle_limit_min, 25)
        self.assertEqual(settings.needle_fetch_mult, 4)
        self.assertEqual(settings.needle_fetch_min, 50)
        self.assertEqual(settings.ocr_languages, "eng")
        self.assertEqual(settings.ocr_dpi, 200)
        self.assertEqual(settings.docling_artifacts_path, "")
        self.assertEqual(settings.unstructured_strategy, "auto")
        self.assertEqual(settings.unstructured_languages, "eng")
        self.assertEqual(settings.mineru_tier, "standard")
        self.assertEqual(settings.mineru_ocr_mode, "auto")
        self.assertEqual(settings.mineru_image_dir, "")
        self.assertEqual(
            settings.pdf_reader_preference,
            ("docling", "marker", "mineru", "pymupdf4llm", "pypdf", "unstructured"),
        )
        self.assertEqual(settings.pdf_reader_preference[-1], "unstructured")
        self.assertEqual(spec_for("PDF_READER_PREFERENCE").gui_section, "ingest")
        self.assertTrue(spec_for("PDF_READER_PREFERENCE").requires_rebuild)
        self.assertFalse(spec_for("COMPARE_ALL_READERS").requires_rebuild)
        self.assertEqual(
            settings.table_capable_readers,
            ("docling", "marker", "mineru", "pymupdf4llm", "unstructured"),
        )
        self.assertEqual(spec_for("TABLE_CAPABLE_READERS").gui_section, "ingest")
        self.assertEqual(spec_for("OCR_DPI").gui_section, "ingest")
        self.assertTrue(spec_for("OCR_LANGUAGES").requires_rebuild)
        self.assertTrue(spec_for("UNSTRUCTURED_STRATEGY").requires_rebuild)
        self.assertEqual(settings.watch_poll_interval_s, 5.0)
        self.assertEqual(settings.watch_settle_s, 2.0)
        self.assertEqual(settings.watch_batch_max_wait_s, 10.0)
        self.assertEqual(settings.watch_batch_max_ops, 32)
        self.assertEqual(spec_for("WATCH_POLL_INTERVAL_S").gui_section, "paths")
        self.assertEqual(spec_for("WATCH_SETTLE_S").gui_section, "paths")
        self.assertEqual(spec_for("WATCH_BATCH_MAX_WAIT_S").gui_section, "paths")
        self.assertEqual(spec_for("WATCH_BATCH_MAX_OPS").gui_section, "paths")

    def test_config_show_readers_group_defaults(self):
        from typer.testing import CliRunner

        from app.cli import app

        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                grouped = runner.invoke(
                    app, ["config", "show", "--group", "readers", "--json"]
                )
        self.assertEqual(grouped.exit_code, 0, grouped.output)
        by_key = {row["key"]: row for row in json.loads(grouped.stdout)}
        self.assertEqual(by_key["OCR_LANGUAGES"]["value"], "eng")
        self.assertEqual(by_key["OCR_DPI"]["value"], "200")
        self.assertEqual(by_key["UNSTRUCTURED_STRATEGY"]["value"], "auto")
        self.assertEqual(by_key["UNSTRUCTURED_LANGUAGES"]["value"], "eng")
        self.assertEqual(by_key["MINERU_TIER"]["value"], "standard")
        self.assertEqual(by_key["MINERU_OCR_MODE"]["value"], "auto")
        self.assertEqual(by_key["DOCLING_ARTIFACTS_PATH"]["value"], "")
        self.assertEqual(by_key["MINERU_IMAGE_DIR"]["value"], "")

    def test_load_settings_invalid_store_backend_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "bad.env"
            env_path.write_text("STORE_BACKEND=sqlite\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    load_settings(dotenv_path=env_path)

    def test_load_settings_reads_env_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "test.env"
            env_path.write_text(
                "\n".join(
                    [
                        "OPENAI_BASE_URL=http://127.0.0.1:9999/v1",
                        "OPENAI_API_KEY=test-key",
                        "LLM_MODEL=my-model",
                        "TOP_K=3",
                        "FILTER_MIN_SCORE=0.75",
                        "COLLECTION_NAME=unit_test",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                with patch("mill.config.ping_openai_base_url") as ping:
                    settings = load_settings(dotenv_path=env_path)
                    ping.assert_not_called()
        self.assertEqual(settings.openai_base_url, "http://127.0.0.1:9999/v1")
        self.assertEqual(settings.openai_api_key, "test-key")
        self.assertEqual(settings.llm_model, "my-model")
        self.assertEqual(settings.top_k, 3)
        self.assertEqual(settings.filter_min_score, 0.75)
        self.assertEqual(settings.collection_name, "unit_test")

    def test_load_settings_reader_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "readers.env"
            env_path.write_text(
                "\n".join(
                    [
                        "READERS=.pdf:pypdf,docling",
                        "READERS_DISABLE=marker",
                        "READER_TIMEOUT_S=30",
                        "PDF_READER_FALLBACK=none",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(dotenv_path=env_path)
        self.assertEqual(settings.readers, ("pypdf", "docling"))
        self.assertEqual(settings.readers_disable, ("marker",))
        self.assertEqual(settings.reader_timeout_s, 30)
        self.assertEqual(settings.pdf_reader_fallback, "")

    def test_load_settings_reader_ocr_knobs_and_stamp(self):
        from mill.stamp import index_stamp_for

        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "ocr.env"
            env_path.write_text(
                "OCR_LANGUAGES=eng+deu\nOCR_DPI=300\n"
                "UNSTRUCTURED_STRATEGY=fast\nMINERU_TIER=fast\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(dotenv_path=env_path)
            bad = Path(tmp) / "bad-ocr.env"
            bad.write_text("OCR_DPI=0\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError) as raised:
                    load_settings(dotenv_path=bad)
        self.assertEqual(settings.ocr_languages, "eng+deu")
        self.assertEqual(settings.ocr_dpi, 300)
        self.assertEqual(settings.unstructured_strategy, "fast")
        self.assertEqual(settings.mineru_tier, "fast")
        stamp = index_stamp_for(settings)
        self.assertEqual(stamp["ocr_dpi"], 300)
        self.assertEqual(stamp["unstructured_strategy"], "fast")
        self.assertIn("OCR_DPI", str(raised.exception))
        _normalized, rebuild = validate_config_updates(
            settings, {"OCR_DPI": "200"}
        )
        self.assertEqual(rebuild, ["OCR_DPI"])

    def test_probe_chat_unreachable(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "empty.env"
            env_path.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(dotenv_path=env_path)
        settings = replace(
            settings,
            openai_base_url="http://127.0.0.1:1/v1",
            llm_model="auto",
        )
        with patch("mill.config.ping_openai_base_url", return_value=False):
            result = probe_chat(settings, discover=False)
        self.assertIsInstance(result, ChatProbe)
        self.assertFalse(result.ok)
        self.assertFalse(result.reachable)
        self.assertIsNone(result.settings)

    def test_config_specs_cover_settings_fields(self):
        spec_attrs = {spec.attr for spec in CONFIG_SPECS}
        for field in fields(Settings):
            if field.name in DERIVED_SETTINGS_ATTRS:
                continue
            self.assertIn(field.name, spec_attrs, field.name)
        secret = spec_for("OPENAI_API_KEY")
        self.assertTrue(secret.secret)
        self.assertTrue(spec_for("CHUNK_SIZE").requires_rebuild)
        self.assertFalse(spec_for("FILTER_OVERLAP_WEIGHT").requires_rebuild)

    def test_load_settings_reads_new_query_knobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "knobs.env"
            env_path.write_text(
                "\n".join(
                    [
                        "FILTER_OVERLAP_WEIGHT=0.1",
                        "ROLE_PENALTY_TABLE=0.4",
                        "ROLE_PENALTY_NOISE=0.1",
                        "EXPAND_MAX_CHARS=900",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(dotenv_path=env_path)
        self.assertEqual(settings.filter_overlap_weight, 0.1)
        self.assertEqual(settings.role_penalty_table, 0.4)
        self.assertEqual(settings.role_penalty_noise, 0.1)
        self.assertEqual(settings.expand_max_chars, 900)

    def test_validate_config_updates_bounds_and_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "empty.env"
            env_path.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(dotenv_path=env_path)
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"TOP_K": "0"})
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"ROLE_PENALTY_TABLE": "1.5"})
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"CHUNK_OVERLAP": "800"})
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"FILTER_MIN_SCORE": "nan"})
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"RERANKER_MIN_SCORE": "inf"})
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"NOPE": "1"})
        normalized, rebuild = validate_config_updates(
            settings, {"FILTER_OVERLAP_WEIGHT": "0.4", "CHUNK_SIZE": "900"}
        )
        self.assertEqual(normalized["FILTER_OVERLAP_WEIGHT"], "0.4")
        self.assertEqual(normalized["CHUNK_SIZE"], "900")
        self.assertEqual(rebuild, ["CHUNK_SIZE"])
        _ok, no_rebuild = validate_config_updates(
            settings, {"FILTER_MIN_SCORE": "0.3"}
        )
        self.assertEqual(no_rebuild, [])

    def test_watch_settings_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "empty.env"
            env_path.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(dotenv_path=env_path)
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"WATCH_POLL_INTERVAL_S": "0.05"})
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"WATCH_SETTLE_S": "-0.1"})
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"WATCH_BATCH_MAX_WAIT_S": "-1"})
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"WATCH_BATCH_MAX_OPS": "0"})
        normalized, rebuild = validate_config_updates(
            settings,
            {
                "WATCH_POLL_INTERVAL_S": "0.1",
                "WATCH_SETTLE_S": "0",
                "WATCH_BATCH_MAX_WAIT_S": "0",
                "WATCH_BATCH_MAX_OPS": "1",
            },
        )
        self.assertEqual(normalized["WATCH_POLL_INTERVAL_S"], "0.1")
        self.assertEqual(normalized["WATCH_SETTLE_S"], "0.0")
        self.assertEqual(normalized["WATCH_BATCH_MAX_WAIT_S"], "0.0")
        self.assertEqual(normalized["WATCH_BATCH_MAX_OPS"], "1")
        self.assertEqual(rebuild, [])

    def test_reset_env_values_writes_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("TOP_K=3\nFILTER_MIN_SCORE=0.9\nRAW_DOCS_DIR=/tmp/x\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                updates = reset_env_values(["TOP_K"], dotenv_path=env_path)
            self.assertEqual(updates["TOP_K"], spec_for("TOP_K").default)
            text = env_path.read_text(encoding="utf-8")
            self.assertIn("TOP_K=10", text)
            self.assertIn("FILTER_MIN_SCORE=0.9", text)
            self.assertIn("RAW_DOCS_DIR=/tmp/x", text)
            with patch.dict(os.environ, {}, clear=True):
                reset_env_values(all_tuning=True, dotenv_path=env_path)
            text = env_path.read_text(encoding="utf-8")
            self.assertIn("FILTER_MIN_SCORE=0.2", text)
            self.assertIn("RAW_DOCS_DIR=/tmp/x", text)

    def test_reset_rejects_invalid_chunk_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("CHUNK_SIZE=2000\nCHUNK_OVERLAP=1000\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    reset_env_values(["CHUNK_SIZE"], dotenv_path=env_path)
            self.assertIn("CHUNK_SIZE=2000", env_path.read_text(encoding="utf-8"))

    def test_save_env_values_updates_last_duplicate_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("TOP_K=5\nTOP_K=7\n", encoding="utf-8")
            save_env_values({"TOP_K": "9"}, dotenv_path=env_path)
            text = env_path.read_text(encoding="utf-8")
            self.assertEqual(text.strip().splitlines(), ["TOP_K=9"])
            self.assertEqual(env_path.stat().st_mode & 0o777, 0o600)
            linked = Path(tmp) / "linked.env"
            linked.symlink_to(env_path)
            with self.assertRaises(ValueError):
                save_env_values({"TOP_K": "3"}, dotenv_path=linked)
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(dotenv_path=env_path)
            self.assertEqual(settings.top_k, 9)

    def test_save_env_values_updates_export_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("TOP_K=5\nexport TOP_K=7\n", encoding="utf-8")
            save_env_values({"TOP_K": "9"}, dotenv_path=env_path)
            text = env_path.read_text(encoding="utf-8")
            self.assertEqual(text.strip().splitlines(), ["TOP_K=9"])
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(dotenv_path=env_path)
            self.assertEqual(settings.top_k, 9)

    def test_reset_repairs_malformed_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("TOP_K=not-a-number\nFILTER_MIN_SCORE=0.9\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                updates = reset_env_values(["TOP_K"], dotenv_path=env_path)
                settings = load_settings(dotenv_path=env_path)
            self.assertEqual(updates["TOP_K"], "10")
            self.assertEqual(settings.top_k, 10)
            self.assertEqual(settings.filter_min_score, 0.9)

    def test_saved_validation_ignores_shell_chunk_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("CHUNK_SIZE=500\nCHUNK_OVERLAP=120\n", encoding="utf-8")
            with patch.dict(os.environ, {"CHUNK_SIZE": "2000"}, clear=True):
                loaded = load_settings(dotenv_path=env_path)
                self.assertEqual(loaded.chunk_size, 2000)
                with self.assertRaises(ValueError):
                    validate_saved_config_updates(
                        {"CHUNK_OVERLAP": "700"}, dotenv_path=env_path
                    )
                file_settings = load_file_settings(dotenv_path=env_path)
            self.assertEqual(file_settings.chunk_size, 500)
            self.assertEqual(file_settings.chunk_overlap, 120)

    def test_load_set_and_override_share_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("TOP_K=0\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError) as raised:
                    load_settings(dotenv_path=env_path)
                self.assertIn("TOP_K", str(raised.exception))
                settings = load_settings(
                    dotenv_path=env_path, overrides={"TOP_K": "8"}
                )
            self.assertEqual(settings.top_k, 8)
            with self.assertRaises(ValueError):
                validate_config_updates(settings, {"TOP_K": "0"})
            save_env_values({"TOP_K": "8"}, dotenv_path=env_path)
            with patch.dict(os.environ, {}, clear=True):
                loaded = load_settings(dotenv_path=env_path)
            self.assertEqual(loaded.top_k, 8)
            env_path.write_text("MIN_COSINE=2\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError) as cosine:
                    load_settings(dotenv_path=env_path)
            self.assertIn("MIN_COSINE", str(cosine.exception))
            env_path.write_text("INGEST_BATCH_SIZE=0\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    load_settings(dotenv_path=env_path)
            env_path.write_text("CHUNK_SIZE=100\nCHUNK_OVERLAP=120\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError) as chunks:
                    load_settings(dotenv_path=env_path)
            self.assertIn("CHUNK_OVERLAP", str(chunks.exception))
            env_path.write_text(
                "ALLOW_EXTERNAL_CALLS=maybe\nMILL_LLM_STAGES=rewrit\nLANGUAGE_PACKS=zz\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    load_settings(dotenv_path=env_path)
                updates = reset_env_values(["ALLOW_EXTERNAL_CALLS"], dotenv_path=env_path)
            self.assertEqual(updates["ALLOW_EXTERNAL_CALLS"], "false")
            text = env_path.read_text(encoding="utf-8")
            self.assertIn("MILL_LLM_STAGES=rewrit", text)
            self.assertIn("LANGUAGE_PACKS=zz", text)

    def test_load_settings_rejects_nonfinite_floats(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "nan.env"
            env_path.write_text("FILTER_MIN_SCORE=nan\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    load_settings(dotenv_path=env_path)
            env_path.write_text("RERANKER_MIN_SCORE=inf\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    load_settings(dotenv_path=env_path)

    def test_query_override_keeps_fraction_when_base_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "empty.env"
            env_path.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(dotenv_path=env_path)
        settings = replace(settings, min_cosine=0)
        updated = apply_query_overrides(settings, min_cosine=0.65)
        self.assertEqual(updated.min_cosine, 0.65)
        self.assertEqual(settings.min_cosine, 0)
        with self.assertRaises(ValueError):
            apply_query_overrides(settings, retrieve_max_per_source=True)
        with self.assertRaises(ValueError):
            apply_query_overrides(settings, retrieve_max_per_source=1.9)

    def test_auto_model_form_value_is_not_a_runtime_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "empty.env"
            env_path.write_text("LLM_MODEL=auto\nTOP_K=10\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                configured = load_settings(dotenv_path=env_path)
        live = replace(configured, llm_model="served-model")
        normalized = {"LLM_MODEL": "auto", "TOP_K": "8"}
        self.assertTrue(runtime_reload_needed(config_keys_changed(live, normalized)))
        changed = config_keys_changed(configured, normalized)
        self.assertEqual(changed, ["TOP_K"])
        self.assertFalse(runtime_reload_needed(changed))

    def test_save_env_values_quotes_hash_and_rejects_newlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            with patch("mill.config.ROOT", root):
                save_env_values({"RAW_DOCS_DIR": "/tmp/my #docs"}, dotenv_path=env_path)
                with patch.dict(os.environ, {}, clear=True):
                    settings = load_settings(dotenv_path=env_path)
                self.assertEqual(str(settings.raw_docs_dir), "/tmp/my #docs")
                with self.assertRaises(ValueError):
                    save_env_values(
                        {"COLLECTION_NAME": "foo\nTOP_K=999"}, dotenv_path=env_path
                    )

    def test_validate_rejects_stage_typos_and_empty_required_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "empty.env"
            env_path.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(dotenv_path=env_path)
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"MILL_LLM_STAGES": "rewrit"})
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"EMBEDDING_MODEL": ""})
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"COLLECTION_NAME": ""})
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"RAW_DOCS_DIR": ""})
        with self.assertRaises(ValueError):
            validate_config_updates(settings, {"LANCE_DIR": "  "})

    def test_repair_one_key_while_another_is_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("TOP_K=bad\nFILTER_MIN_SCORE=nan\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                updates = reset_env_values(["TOP_K"], dotenv_path=env_path)
            self.assertEqual(updates["TOP_K"], "10")
            text = env_path.read_text(encoding="utf-8")
            self.assertIn("TOP_K=10", text)
            self.assertIn("FILTER_MIN_SCORE=nan", text)
            env_path.write_text("TOP_K=bad\nFILTER_MIN_SCORE=nan\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                normalized, _rebuild = validate_saved_config_updates(
                    {"TOP_K": "10"}, dotenv_path=env_path
                )
            self.assertEqual(normalized["TOP_K"], "10")

    def test_default_paths_are_not_overridden(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                settings = load_settings(dotenv_path=env_path)
                self.assertFalse(spec_is_overridden(settings, spec_for("RAW_DOCS_DIR")))
                self.assertFalse(spec_is_overridden(settings, spec_for("LANCE_DIR")))
                self.assertEqual(
                    config_keys_changed(settings, {"RAW_DOCS_DIR": "data/raw"}),
                    [],
                )

    def test_reset_rejects_keys_with_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("TOP_K=3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                reset_env_values(["TOP_K"], all_tuning=True, dotenv_path=env_path)


class SettingsLoadTests(unittest.TestCase):
    def _env(self, tmp: str, text: str) -> Path:
        path = Path(tmp) / ".env"
        path.write_text(text, encoding="utf-8")
        return path

    def test_load_does_not_export_file_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = self._env(tmp, "OPENAI_API_KEY=file-secret\nTOP_K=3\n")
            with patch.dict(os.environ, {}, clear=True):
                settings = load_settings(dotenv_path=env_path)
                self.assertEqual(dict(os.environ), {})
            self.assertEqual(settings.openai_api_key, "file-secret")
            self.assertEqual(settings.top_k, 3)

    def test_shell_wins_over_file_and_overrides_win_over_shell(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = self._env(tmp, "OPENAI_API_KEY=file-secret\nTOP_K=3\n")
            shell = {"OPENAI_API_KEY": "shell-secret", "TOP_K": "7"}
            with patch.dict(os.environ, shell, clear=True):
                settings = load_settings(dotenv_path=env_path)
                overridden = load_settings(dotenv_path=env_path, overrides={"TOP_K": "9"})
                self.assertEqual(env_value("TOP_K", dotenv_path=env_path), "7")
                self.assertEqual(dict(os.environ), shell)
            self.assertEqual(settings.openai_api_key, "shell-secret")
            self.assertEqual(settings.top_k, 7)
            self.assertEqual(overridden.top_k, 9)

    def test_reload_sees_file_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = self._env(tmp, "TOP_K=3\n")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(load_settings(dotenv_path=env_path).top_k, 3)
                env_path.write_text("TOP_K=5\n", encoding="utf-8")
                self.assertEqual(load_settings(dotenv_path=env_path).top_k, 5)
                self.assertEqual(env_value("TOP_K", dotenv_path=env_path), "5")
                self.assertIsNone(env_value("LLM_MODEL", dotenv_path=env_path))

    def test_allow_remote_defaults_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = self._env(tmp, "")
            with patch.dict(os.environ, {}, clear=True):
                self.assertFalse(load_settings(dotenv_path=env_path).llm_allow_remote)
                env_path.write_text("LLM_ALLOW_REMOTE=true\n", encoding="utf-8")
                self.assertTrue(load_settings(dotenv_path=env_path).llm_allow_remote)


class EndpointPolicyTests(unittest.TestCase):
    LOOPBACK = (
        "http://127.0.0.1:8888/v1",
        "http://127.5.6.7/v1",
        "http://localhost:8000/v1",
        "https://LOCALHOST/v1",
        "http://[::1]:8000/v1",
    )
    REMOTE = (
        "http://192.168.1.5:8000/v1",
        "http://example.com/v1",
        "http://localhost.example.com/v1",
        "http://127.0.0.1.nip.io/v1",
        "http://0.0.0.0:8000/v1",
    )
    NEVER = (
        "",
        "ftp://127.0.0.1/v1",
        "file:///etc/passwd",
        "http://user:pass@127.0.0.1/v1",
        "http://user@example.com/v1",
        "http:///v1",
        "http://127.0.0.1:99999/v1",
        "http://127.0.0.1:8888\n/v1",
        "http://127.0.0.1\t/v1",
        "http://127.0.0.1:8888/v\r1",
        "http://127.0.0.1:8888 /v1",
        "http://127.0.0.1:8888/v1\x00",
    )

    def test_loopback_accepted(self):
        for url in self.LOOPBACK:
            with self.subTest(url=url):
                self.assertEqual(check_endpoint_url(url), url)

    def test_remote_requires_opt_in(self):
        for url in self.REMOTE:
            with self.subTest(url=url):
                with self.assertRaisesRegex(EndpointPolicyError, "LLM_ALLOW_REMOTE"):
                    check_endpoint_url(url)
                self.assertEqual(check_endpoint_url(url, allow_remote=True), url)

    def test_scheme_userinfo_and_bad_urls_always_rejected(self):
        for url in self.NEVER:
            for allow_remote in (False, True):
                with self.subTest(url=url, allow_remote=allow_remote):
                    with self.assertRaises(EndpointPolicyError):
                        check_endpoint_url(url, allow_remote=allow_remote)


def _probe_settings(tmp: str, **overrides) -> Settings:
    env_path = Path(tmp) / ".env"
    env_path.write_text("", encoding="utf-8")
    with patch.dict(os.environ, {}, clear=True):
        base = load_settings(dotenv_path=env_path)
    return replace(base, llm_model="auto", **overrides)


class _FakeServer:
    """In-process transport standing in for a local OpenAI-compatible server."""

    def __init__(self, *, ports: tuple[int, ...] = (8888,), redirect_models: bool = False):
        self.ports = ports
        self.redirect_models = redirect_models
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.port not in self.ports:
            raise httpx.ConnectError("refused", request=request)
        if request.url.path.endswith("/models"):
            if self.redirect_models:
                return httpx.Response(
                    307, headers={"Location": "http://evil.example/v1/models"}
                )
            return httpx.Response(200, json={"data": [{"id": "served-model"}]})
        return httpx.Response(200, json={})

    def patch(self):
        real = local_http_client

        def factory(timeout, *, transport=None):
            return real(timeout, transport=httpx.MockTransport(self.handler))

        return patch("mill.config.local_http_client", side_effect=factory)

    def auth_headers(self) -> list[str | None]:
        return [r.headers.get("Authorization") for r in self.requests]


class ProbeTransportTests(unittest.TestCase):
    def test_remote_url_rejected_before_any_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _probe_settings(tmp, openai_base_url="http://10.0.0.5:8000/v1")
        with patch("mill.config.local_http_client") as client_fn:
            probe = probe_chat(settings, discover=True)
        client_fn.assert_not_called()
        self.assertFalse(probe.ok)
        self.assertIn("LLM_ALLOW_REMOTE", probe.error or "")

    def test_remote_url_allowed_with_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _probe_settings(
                tmp,
                openai_base_url="http://10.0.0.5:8000/v1",
                openai_api_key="secret",
                llm_allow_remote=True,
            )
        server = _FakeServer(ports=(8000,))
        with server.patch():
            probe = probe_chat(settings)
        self.assertTrue(probe.ok, probe.error)
        self.assertEqual({r.url.host for r in server.requests}, {"10.0.0.5"})

    def test_loopback_forms_probe_ok(self):
        for url in ("http://127.0.0.1:8888/v1", "http://localhost:8888/v1", "http://[::1]:8888/v1"):
            with self.subTest(url=url), tempfile.TemporaryDirectory() as tmp:
                settings = _probe_settings(tmp, openai_base_url=url)
                server = _FakeServer()
                with server.patch():
                    probe = probe_chat(settings)
                self.assertTrue(probe.ok, probe.error)
                self.assertEqual(probe.served_model, "served-model")

    def test_configured_url_gets_configured_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _probe_settings(
                tmp, openai_base_url="http://127.0.0.1:8888/v1", openai_api_key="secret"
            )
        server = _FakeServer()
        with server.patch():
            probe = probe_chat(settings)
        self.assertTrue(probe.ok, probe.error)
        self.assertIn("Bearer secret", server.auth_headers())
        assert probe.settings is not None
        self.assertEqual(probe.settings.openai_api_key, "secret")

    def test_redirect_is_not_followed(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _probe_settings(
                tmp, openai_base_url="http://127.0.0.1:8888/v1", openai_api_key="secret"
            )
        server = _FakeServer(redirect_models=True)
        with server.patch():
            probe = probe_chat(settings)
        self.assertFalse(probe.ok)
        self.assertIn("Auth failed", probe.error or "")
        self.assertEqual({r.url.host for r in server.requests}, {"127.0.0.1"})

    def test_proxy_env_is_ignored(self):
        import httpx2

        proxies = {
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "ALL_PROXY": "http://127.0.0.1:9",
        }
        with patch.dict(os.environ, proxies):
            self.assertTrue(httpx.Client()._mounts)
            self.assertTrue(httpx2.Client()._mounts)
            clients = (local_http_client(1.0), llm_http_client())
        for client in clients:
            with self.subTest(client=type(client).__name__):
                self.assertFalse(client.trust_env)
                self.assertFalse(client.follow_redirects)
                self.assertEqual(client._mounts, {})

    def test_ping_uses_policy_client(self):
        server = _FakeServer()
        with server.patch():
            self.assertTrue(ping_openai_base_url("http://127.0.0.1:8888/v1"))
            self.assertFalse(ping_openai_base_url("http://127.0.0.1:1/v1"))
        self.assertEqual([r.url.port for r in server.requests], [8888, 1])

    def test_discovered_url_never_receives_configured_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _probe_settings(
                tmp, openai_base_url="http://127.0.0.1:1/v1", openai_api_key="secret"
            )
        server = _FakeServer(ports=(8000,))
        with server.patch():
            probe = probe_chat(settings, discover=True)
        self.assertTrue(probe.ok, probe.error)
        self.assertEqual(probe.base_url, "http://127.0.0.1:8000/v1")
        assert probe.settings is not None
        self.assertEqual(probe.settings.openai_api_key, "")
        for request in server.requests:
            if request.url.port != 1:
                self.assertIsNone(request.headers.get("Authorization"))

    def test_malformed_url_fails_closed_without_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _probe_settings(tmp, openai_base_url="http://127.0.0.1:8888\n/v1")
        with patch("mill.config.local_http_client") as client_fn:
            probe = probe_chat(settings, discover=True)
        client_fn.assert_not_called()
        self.assertFalse(probe.ok)
        self.assertIn("control characters", probe.error or "")

    def test_discovery_skips_invalid_ports(self):
        server = _FakeServer(ports=(8000,))
        with server.patch():
            found = find_reachable_openai_base_url((99999, -1, 8000))
        self.assertEqual(found, "http://127.0.0.1:8000/v1")
        self.assertEqual([r.url.port for r in server.requests], [8000])

    def test_empty_token_sends_no_header(self):
        server = _FakeServer()
        with server.patch():
            self.assertTrue(check_bearer_token_valid("http://127.0.0.1:8888/v1", ""))
        self.assertEqual(server.auth_headers(), [None])

    def test_test_button_withholds_key_from_unsaved_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = _probe_settings(
                tmp, openai_base_url="http://127.0.0.1:8888/v1", openai_api_key="secret"
            )
        same, withheld = endpoint_test_settings(saved, "http://127.0.0.1:8888/v1/ ", "")
        self.assertFalse(withheld)
        self.assertEqual(same.openai_api_key, "secret")
        self.assertEqual(same.llm_model, "auto")
        other, withheld = endpoint_test_settings(saved, "http://127.0.0.1:8000/v1", "m")
        self.assertTrue(withheld)
        self.assertEqual(other.openai_api_key, "")
        self.assertEqual(other.llm_model, "m")
        server = _FakeServer(ports=(8000,))
        with server.patch():
            probe = probe_chat(other)
        self.assertTrue(probe.ok, probe.error)
        self.assertEqual(set(server.auth_headers()), {None})

    def test_test_button_reports_withheld_only_for_a_saved_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = _probe_settings(
                tmp, openai_base_url="http://127.0.0.1:8888/v1", openai_api_key=""
            )
        _settings, withheld = endpoint_test_settings(saved, "http://127.0.0.1:8000/v1", "")
        self.assertFalse(withheld)

    def test_test_button_uses_form_allow_remote(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = _probe_settings(tmp, openai_api_key="secret")
        url = "http://10.0.0.5:8000/v1"
        kept, _ = endpoint_test_settings(saved, url, "")
        self.assertFalse(kept.llm_allow_remote)
        allowed, withheld = endpoint_test_settings(saved, url, "", allow_remote=True)
        self.assertTrue(allowed.llm_allow_remote)
        self.assertTrue(withheld)
        server = _FakeServer(ports=(8000,))
        with server.patch():
            rejected = probe_chat(kept)
            probe = probe_chat(allowed)
        self.assertFalse(rejected.ok)
        self.assertFalse(rejected.reachable)
        self.assertTrue(probe.ok, probe.error)
        self.assertEqual(set(server.auth_headers()), {None})


if __name__ == "__main__":
    unittest.main()
