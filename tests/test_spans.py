"""Durable span ids, dedup, and resolve."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from grain.spans import durable_ids_for, normalize_source, span_id, to_span, to_span_ref
from mill.config import Settings
from mill.evidence import EvidenceStore, Span
from mill.runtime import Mill


class SpanIdTests(unittest.TestCase):
    def test_stable_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.pdf"
            path.write_bytes(b"%PDF")
            a = span_id("default:doc.pdf", 8, 0, "universal precautions")
            b = span_id("default:doc.pdf", 8, 0, "universal precautions")
            self.assertEqual(a, b)
            self.assertEqual(len(a), 16)

    def test_page_disambiguates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.pdf"
            path.write_bytes(b"%PDF")
            a = span_id("default:doc.pdf", 8, 0, "same text")
            b = span_id("default:doc.pdf", 17, 0, "same text")
            self.assertNotEqual(a, b)

    def test_ordinal_disambiguates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.pdf"
            path.write_bytes(b"%PDF")
            a = span_id("default:doc.pdf", 8, 0, "same text")
            b = span_id("default:doc.pdf", 8, 1, "same text")
            self.assertNotEqual(a, b)

    def test_text_change_new_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.pdf"
            path.write_bytes(b"%PDF")
            a = span_id("default:doc.pdf", 8, 0, "old")
            b = span_id("default:doc.pdf", 8, 0, "new")
            self.assertNotEqual(a, b)

    def test_span_id_uses_source_key_not_host_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a" / "doc.pdf"
            second = Path(tmp) / "b" / "doc.pdf"
            first.parent.mkdir()
            second.parent.mkdir()
            first.write_bytes(b"%PDF")
            second.write_bytes(b"%PDF")
            key = "default:docs/doc.pdf"
            self.assertEqual(
                span_id(key, 1, 0, "body"),
                span_id(key, 1, 0, "body"),
            )
            self.assertNotEqual(
                span_id(key, 1, 0, "body"),
                span_id(str(first.resolve()), 1, 0, "body"),
            )
            self.assertEqual(
                span_id(key, 1, 0, "body"),
                span_id("default:docs/doc.pdf", 1, 0, "body"),
            )

    def test_normalize_source_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.pdf"
            path.write_bytes(b"x")
            self.assertTrue(Path(normalize_source(path)).is_absolute())


class SpanRefTests(unittest.TestCase):
    def test_ref_omits_text_by_default(self):
        ref = to_span_ref(
            {
                "id": "abc123",
                "text": "secret body",
                "metadata": {"source": "/data/raw/osha.pdf", "page": 4},
                "cosine": 0.9,
            }
        )
        self.assertEqual(ref["id"], "abc123")
        self.assertEqual(ref["source"], "osha.pdf")
        self.assertEqual(ref["path"], "/data/raw/osha.pdf")
        self.assertEqual(ref["page"], 4)
        self.assertNotIn("text", ref)
        self.assertNotIn("headings", ref)

    def test_ref_include_text(self):
        ref = to_span_ref(
            {
                "id": "abc123",
                "text": "body",
                "metadata": {"source": "osha.pdf", "page": 1},
            },
            include_text=True,
        )
        self.assertEqual(ref["text"], "body")


class DurableExportTests(unittest.TestCase):
    def test_maps_e_to_chunk_id(self):
        store = EvidenceStore()
        store.chunks["hashdeadbeef001"] = {
            "id": "hashdeadbeef001",
            "text": "quote",
            "metadata": {"source": "a.pdf", "page": 1},
        }
        store.spans["E1"] = Span(chunk_id="hashdeadbeef001", start=0, end=5)
        store.spans["E2"] = Span(chunk_id="hashdeadbeef001", start=0, end=5)
        ids = durable_ids_for(store, ["E1", "E2", "E99"])
        self.assertEqual(ids, ["hashdeadbeef001"])


class ResolveTests(unittest.TestCase):
    def test_resolve_preserves_order_and_skips_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(
                openai_base_url="http://127.0.0.1:9/v1",
                openai_api_key="local",
                llm_model="test",
                embedding_model="test",
                raw_docs_dir=Path(tmp) / "raw",
                lance_dir=Path(tmp) / "lance",
                collection_name="test",
                top_k=5,
                min_cosine=0.2,
                chunk_size=800,
                chunk_overlap=120,
                llm_temperature=0.1,
                llm_max_tokens=128,
                llm_thinking_budget=None,
                context_window=2048,
                allow_external_calls=False,
                embedding_refresh=False,
            )
            from grain.store import open_store_for_write

            settings.raw_docs_dir.mkdir(parents=True)
            source = str((settings.raw_docs_dir / "x.pdf").resolve())
            store = open_store_for_write(settings)
            import json
            from grain.store.corpus import corpus_stamp

            store.write_stamp(json.dumps(corpus_stamp(settings), sort_keys=True))
            store.upsert(
                [
                    {"id": "b", "chunk": "text-b", "path": source, "page_number": 2, "ordinal": 0},
                    {"id": "a", "chunk": "text-a", "path": source, "page_number": 1, "ordinal": 0},
                ],
                [[1.0, 0.0], [0.0, 1.0]],
            )
            mill = Mill(settings)
            mill._store = store
            hits = mill.resolve(["a", "missing", "b"])
            self.assertEqual([h["id"] for h in hits], ["a", "b"])
            self.assertEqual(hits[0]["text"], "text-a")
            self.assertIsNone(mill.resolve_one("missing"))


class IngestDedupTests(unittest.TestCase):
    def test_upsert_skips_existing_ids(self):
        from grain.ingest import Ingestor

        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(
                openai_base_url="http://127.0.0.1:9/v1",
                openai_api_key="local",
                llm_model="test",
                embedding_model="test",
                raw_docs_dir=Path(tmp) / "raw",
                lance_dir=Path(tmp) / "lance",
                collection_name="test",
                top_k=5,
                min_cosine=0.2,
                chunk_size=800,
                chunk_overlap=120,
                llm_temperature=0.1,
                llm_max_tokens=128,
                llm_thinking_budget=None,
                context_window=2048,
                allow_external_calls=False,
                embedding_refresh=False,
            )
            emb = MagicMock()
            emb.embed_documents.return_value = [[0.1, 0.2]]
            store = MagicMock()
            store.refresh_span_metadata.return_value = {"already"}
            store.upsert.return_value = 1
            ingestor = Ingestor(settings, embeddings=emb, store=store)

            path = str(Path(tmp) / "doc.pdf")
            written = ingestor.upsert(
                [
                    {
                        "id": "already",
                        "path": path,
                        "page_number": 1,
                        "ordinal": 0,
                        "chunk": "same",
                    },
                    {
                        "id": "fresh01",
                        "path": path,
                        "page_number": 1,
                        "ordinal": 1,
                        "chunk": "new",
                    },
                ]
            )
            self.assertEqual(written, 1)
            emb.embed_documents.assert_called_once_with(["new"])
            store.upsert.assert_called_once()
            chunks_arg, vectors_arg = store.upsert.call_args.args
            self.assertEqual([r["id"] for r in chunks_arg], ["fresh01"])
            self.assertEqual(vectors_arg, [[0.1, 0.2]])


if __name__ == "__main__":
    unittest.main()
