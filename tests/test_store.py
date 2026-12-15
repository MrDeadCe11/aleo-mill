"""LanceStore and SpanStore end-to-end tests."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from grain.ingest import Ingestor, corpus_coverage_for
from grain.store import LanceStore, open_store
from mill.config import Settings
from mill.runtime import Mill


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class _FakeEmbeddings:
    """Deterministic 4-dim toy embedder for real LanceStore roundtrip tests."""

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        return _unit(
            [
                1.0 + low.count("lockout") + low.count("energy"),
                1.0 + low.count("1910.147") + low.count("osha"),
                1.0 + low.count("torque") + low.count("bearing"),
                1.0 + (len(low) % 7) * 0.1,
            ]
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _settings(root: Path, *, backend: str = "lance") -> Settings:
    return Settings(
        openai_base_url="http://127.0.0.1:9/v1",
        openai_api_key="local",
        llm_model="test",
        embedding_model="fake-embed",
        raw_docs_dir=root / "raw",
        lance_dir=root / "lance",
        store_backend=backend,
        collection_name="corpus",
        top_k=5,
        min_cosine=0.0,
        chunk_size=400,
        chunk_overlap=50,
        llm_temperature=0.0,
        llm_max_tokens=128,
        llm_thinking_budget=None,
        context_window=2048,
        allow_external_calls=False,
        embedding_refresh=False,
    )


class LanceStoreTests(unittest.TestCase):
    def test_empty_store_operations_are_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LanceStore(Path(tmp) / "lance", "corpus")
            self.assertEqual(store.backend, "lance")
            self.assertEqual(store.count(), 0)
            self.assertEqual(store.existing_ids(["a", "b"]), set())
            self.assertEqual(store.ids_for_source("/nope.txt"), [])
            self.assertEqual(store.list_sources(), set())
            self.assertEqual(store.vector_search([1.0, 0.0], k=3, min_cosine=0.0), [])
            self.assertEqual(store.lexical_search("lockout", k=3), [])
            self.assertEqual(store.exact_search("1910.147", limit=5), [])
            self.assertEqual(store.resolve(["a"]), [])
            store.delete_ids(["a"])
            store.delete_source("/nope.txt")
            store.finalize_ingest()

    def test_upsert_search_exact_resolve_delete_and_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LanceStore(Path(tmp) / "lance", "corpus")
            chunks = [
                {
                    "id": "s1",
                    "chunk": "OSHA 29 CFR 1910.147 governs lockout tagout energy isolation.",
                    "path": "/docs/o'reilly/loto.txt",
                    "page_number": 1,
                    "ordinal": 0,
                },
                {
                    "id": "s2",
                    "chunk": "Spindle bearing torque spec is 45 N-m (100% check).",
                    "path": "/docs/maint.txt",
                    "page_number": 2,
                    "ordinal": 0,
                },
            ]
            vecs = [
                _unit([1.0, 0.0, 0.0, 0.0]),
                _unit([0.0, 1.0, 0.0, 0.0]),
            ]
            self.assertEqual(store.upsert(chunks, vecs), 2)
            store.finalize_ingest()

            self.assertEqual(store.count(), 2)
            self.assertEqual(store.existing_ids(["s1", "missing"]), {"s1"})
            self.assertEqual(
                store.list_sources(),
                {Path("/docs/o'reilly/loto.txt"), Path("/docs/maint.txt")},
            )
            self.assertEqual(store.ids_for_source("/docs/o'reilly/loto.txt"), ["s1"])

            # Upsert updates an existing id cleanly via merge_insert (no duplicate rows).
            store.upsert(
                [
                    {
                        "id": "s1",
                        "chunk": "OSHA 29 CFR 1910.147 governs lockout tagout energy isolation (rev 2).",
                        "path": "/docs/o'reilly/loto.txt",
                        "page_number": 1,
                        "ordinal": 0,
                    }
                ],
                [_unit([1.0, 0.0, 0.0, 0.0])],
            )
            store.finalize_ingest()
            self.assertEqual(store.count(), 2)

            # Vector search respects cosine order and min_cosine.
            vhits = store.vector_search(_unit([1.0, 0.0, 0.0, 0.0]), k=2, min_cosine=0.5)
            self.assertEqual([h["id"] for h in vhits], ["s1"])
            self.assertAlmostEqual(vhits[0]["cosine"], 1.0, places=4)

            # Native Lance FTS lexical search finds matching span.
            lhits = store.lexical_search("lockout tagout", k=2)
            self.assertTrue(lhits)
            self.assertEqual(lhits[0]["id"], "s1")

            # Exact literal search handles punctuation and '%' without LIKE wildcard issues.
            ehits = store.exact_search("1910.147", limit=5)
            self.assertEqual([h["id"] for h in ehits], ["s1"])
            pct_hits = store.exact_search("100%", limit=5)
            self.assertEqual([h["id"] for h in pct_hits], ["s2"])

            # Resolve preserves order and skips missing.
            resolved = store.resolve(["s2", "missing", "s1"])
            self.assertEqual([h["id"] for h in resolved], ["s2", "s1"])
            self.assertIn("rev 2", resolved[1]["text"])

            # Delete by id and by source (including SQL quote in path).
            store.delete_ids(["s2"])
            self.assertEqual(store.count(), 1)
            store.delete_source("/docs/o'reilly/loto.txt")
            self.assertEqual(store.count(), 0)

            # Rebuild drops table cleanly.
            store.upsert(chunks, vecs)
            self.assertEqual(store.count(), 2)
            store.rebuild()
            self.assertEqual(store.count(), 0)

    def test_ingestor_and_mill_roundtrip_on_lancestore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, backend="lance")
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "safety.txt"
            doc.write_text(
                "OSHA 29 CFR 1910.147 requires lockout tagout before servicing energy sources.",
                encoding="utf-8",
            )

            emb = _FakeEmbeddings()
            store = open_store(settings)
            self.assertIsInstance(store, LanceStore)

            ingestor = Ingestor(settings, embeddings=emb, store=store)
            written = ingestor.run()
            self.assertGreaterEqual(written, 1)

            cov = corpus_coverage_for(settings, store=store)
            self.assertEqual(len(cov.missing), 0)
            self.assertEqual(len(cov.ingested), 1)

            # Second incremental ingest skips already-embedded spans.
            written_again = ingestor.run()
            self.assertEqual(written_again, 0)

            # Mill retrieves and resolves from the same LanceStore.
            mill = Mill(settings)
            mill._embeddings = emb
            hits = mill.retrieve("1910.147 lockout", k=3)
            self.assertTrue(hits)
            resolved = mill.resolve([hits[0]["id"]])
            self.assertEqual(len(resolved), 1)
            self.assertIn("1910.147", resolved[0]["text"])


if __name__ == "__main__":
    unittest.main()
