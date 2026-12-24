"""Settings load stays offline; chat probes are explicit."""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from dataclasses import fields

from mill.config import (
    CONFIG_SPECS,
    DEFAULT_EXPAND_MAX_CHARS,
    DEFAULT_FILTER_OVERLAP_WEIGHT,
    DEFAULT_OPENAI_BASE_URL,
    DERIVED_SETTINGS_ATTRS,
    ChatProbe,
    Settings,
    apply_query_overrides,
    config_keys_changed,
    load_file_settings,
    load_settings,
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
        self.assertEqual(settings.ingest_batch_size, 128)
        self.assertEqual(settings.top_k, 10)
        self.assertEqual(settings.filter_min_score, 0.2)
        self.assertEqual(settings.reader_timeout_s, 0)
        self.assertEqual(settings.filter_overlap_weight, DEFAULT_FILTER_OVERLAP_WEIGHT)
        self.assertEqual(settings.role_penalty_table, DEFAULT_ROLE_PENALTY_TABLE)
        self.assertEqual(settings.role_penalty_noise, DEFAULT_ROLE_PENALTY_NOISE)
        self.assertEqual(settings.expand_max_chars, DEFAULT_EXPAND_MAX_CHARS)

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


if __name__ == "__main__":
    unittest.main()
