"""Settings load stays offline; chat probes are explicit."""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from mill.config import (
    DEFAULT_OPENAI_BASE_URL,
    ChatProbe,
    load_settings,
    probe_chat,
)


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


if __name__ == "__main__":
    unittest.main()
