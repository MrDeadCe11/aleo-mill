"""Mill runtime: warmup phases and cached resources."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from mill.budget import ContextProfile
from mill.config import ChatProbe, Settings
from mill.runtime import Mill, WarmupReport


def _settings(tmp: Path) -> Settings:
    return Settings(
        openai_base_url="http://127.0.0.1:8888/v1",
        openai_api_key="local",
        llm_model="auto",
        embedding_model="test-embed",
        raw_docs_dir=tmp / "raw",
        chroma_dir=tmp / "chroma",
        collection_name="test",
        top_k=5,
        min_cosine=0.2,
        chunk_size=800,
        chunk_overlap=120,
        llm_temperature=0.1,
        llm_max_tokens=128,
        llm_thinking_budget=32,
        context_window=2048,
        allow_external_calls=False,
        embedding_refresh=False,
    )


class RuntimeTests(unittest.TestCase):
    def test_construct_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
        self.assertFalse(mill.chat_ready)
        self.assertFalse(mill.embeddings_ready)
        self.assertFalse(mill.index_ready)
        self.assertEqual(mill.settings.llm_model, "auto")

    def test_ensure_chat_resolves_auto_and_caches_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            resolved = replace(settings, llm_model="served-model", llm_thinking_budget=64)
            probe = ChatProbe(
                ok=True,
                base_url=resolved.openai_base_url,
                reachable=True,
                auth_ok=True,
                served_model="served-model",
                settings=resolved,
            )
            mill = Mill(settings)
            fake_client = object()
            with (
                patch("mill.runtime.probe_chat", return_value=probe) as probe_fn,
                patch("mill.runtime.OpenAI", return_value=fake_client) as openai_fn,
            ):
                first = mill.ensure_chat()
                second = mill.ensure_chat()
            self.assertIs(first, fake_client)
            self.assertIs(second, fake_client)
            self.assertEqual(openai_fn.call_count, 1)
            self.assertEqual(probe_fn.call_count, 1)
            self.assertEqual(mill.settings.llm_model, "served-model")
            self.assertTrue(mill.chat_ready)
            # reserve = max(max_tokens, thinking) + 64 margin → 128 + 64
            self.assertEqual(
                mill.profile,
                ContextProfile(window=2048, completion_reserve=192),
            )

    def test_ensure_chat_raises_on_failed_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            probe = ChatProbe(
                ok=False,
                base_url=mill.settings.openai_base_url,
                reachable=False,
                auth_ok=False,
                served_model=None,
                settings=None,
                error="down",
            )
            with patch("mill.runtime.probe_chat", return_value=probe):
                with self.assertRaisesRegex(RuntimeError, "down"):
                    mill.ensure_chat()

    def test_embeddings_and_index_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mill = Mill(_settings(root))
            fake_emb = object()
            fake_collection = MagicMock()
            fake_collection.count.return_value = 3
            fake_chroma = MagicMock()
            fake_chroma.get_or_create_collection.return_value = fake_collection

            with (
                patch("mill.runtime.LocalEmbeddings", return_value=fake_emb) as emb_fn,
                patch("mill.runtime.chromadb.PersistentClient", return_value=fake_chroma),
            ):
                self.assertIs(mill.ensure_embeddings(), fake_emb)
                self.assertIs(mill.ensure_embeddings(), fake_emb)
                self.assertEqual(emb_fn.call_count, 1)

                self.assertIs(mill.ensure_index(), fake_collection)
                self.assertIs(mill.ensure_index(), fake_collection)
                fake_chroma.get_or_create_collection.assert_called_once()

            mill.reset_index_handle()
            with patch("mill.runtime.chromadb.PersistentClient", return_value=fake_chroma):
                mill.ensure_index()
            self.assertEqual(fake_chroma.get_or_create_collection.call_count, 2)

    def test_retrieve_reuses_warmed_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            fake_emb = MagicMock()
            fake_emb.embed_query.return_value = [0.1, 0.2]
            fake_collection = MagicMock()
            fake_collection.metadata = {"hnsw:space": "cosine"}
            fake_collection.query.return_value = {
                "documents": [["passage"]],
                "metadatas": [[{"source": "a.pdf", "page": 1}]],
                "distances": [[0.1]],
                "ids": [["id1"]],
            }
            fake_collection.get.return_value = {
                "ids": [],
                "documents": [],
                "metadatas": [],
            }
            mill._embeddings = fake_emb
            mill._collection = fake_collection

            with patch("grain.embeddings.LocalEmbeddings") as emb_ctor:
                hits = mill.retrieve("lockout tagout", k=3)

            emb_ctor.assert_not_called()
            fake_collection.query.assert_called_once()
            self.assertEqual(fake_collection.query.call_args.kwargs["n_results"], 3)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["id"], "id1")

    def test_warmup_partial_on_chat_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            notes: list[str] = []
            probe = ChatProbe(
                ok=False,
                base_url=mill.settings.openai_base_url,
                reachable=False,
                auth_ok=False,
                served_model=None,
                settings=None,
                error="offline",
            )
            fake_emb = object()
            fake_collection = MagicMock()
            fake_collection.count.return_value = 0
            fake_chroma = MagicMock()
            fake_chroma.get_or_create_collection.return_value = fake_collection

            with (
                patch("mill.runtime.probe_chat", return_value=probe),
                patch("mill.runtime.LocalEmbeddings", return_value=fake_emb),
                patch("mill.runtime.LocalReranker", return_value=object()),
                patch("mill.runtime.chromadb.PersistentClient", return_value=fake_chroma),
            ):
                report = mill.warmup(chat=True, on_status=notes.append)

            self.assertIsInstance(report, WarmupReport)
            self.assertFalse(report.ok)
            self.assertFalse(report.chat_ok)
            self.assertTrue(report.embeddings_ok)
            self.assertTrue(report.reranker_ok)
            self.assertTrue(report.index_ok)
            self.assertEqual(report.index_count, 0)
            self.assertTrue(any("chat:" in e for e in report.errors))
            self.assertTrue(any("Checking chat" in n for n in notes))

    def test_default_warmup_requires_no_chat_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            fake_collection = MagicMock()
            fake_collection.count.return_value = 5
            fake_chroma = MagicMock()
            fake_chroma.get_or_create_collection.return_value = fake_collection
            with (
                patch("mill.runtime.probe_chat") as probe_fn,
                patch("mill.runtime.LocalEmbeddings", return_value=object()),
                patch("mill.runtime.LocalReranker", return_value=object()),
                patch("mill.runtime.chromadb.PersistentClient", return_value=fake_chroma),
            ):
                report = mill.warmup()
            probe_fn.assert_not_called()
            self.assertTrue(report.ok)
            self.assertFalse(report.chat_requested)
            self.assertTrue(report.embeddings_ok)
            self.assertTrue(report.reranker_ok)
            self.assertTrue(report.index_ok)
            self.assertEqual(report.index_count, 5)


if __name__ == "__main__":
    unittest.main()
