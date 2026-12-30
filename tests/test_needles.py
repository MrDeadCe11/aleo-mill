"""Needle extraction, store lookup, and retrieve wiring."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from grain.ingest import Ingestor
from grain.needles import (
    extract_needles,
    keys_from_query,
    normalize_needle,
    phrase_in_text,
    register_extractor,
)
from grain.needles import NeedleOverrides, keys_from_query_with_overrides
from grain.retrieve import retrieve
from grain.store import open_store_for_write
from mill.config import Settings


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class _FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_unit([1.0, 0.0, 0.0, 0.0]) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return _unit([1.0, 0.0, 0.0, 0.0])


def _settings(root: Path) -> Settings:
    return Settings(
        openai_base_url="http://127.0.0.1:9/v1",
        openai_api_key="local",
        llm_model="test",
        embedding_model="fake-embed",
        raw_docs_dir=root / "raw",
        lance_dir=root / "lance",
        store_backend="lance",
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
        retrieve_max_per_source=0,
        language_packs=("en",),
        context_packs=("base", "industrial"),
    )


class NeedleExtractTests(unittest.TestCase):
    def test_normalize_and_structural_shapes(self):
        self.assertEqual(normalize_needle("  LOTO  "), "loto")
        text = (
            "Follow SOP-412 and OSHA 1910.147. CAS 50-00-0. "
            "Tag P-104B / VFD-09. Remember LOTO and SDS."
        )
        needles = extract_needles(text, span_id="s1", source="/a.pdf")
        kinds = {n.raw: n.kind for n in needles}
        keys = {n.key for n in needles}
        self.assertEqual(kinds.get("SOP-412"), "code")
        self.assertEqual(kinds.get("1910.147"), "code")
        self.assertEqual(kinds.get("50-00-0"), "entity_num")
        self.assertEqual(kinds.get("P-104B"), "code")
        self.assertEqual(kinds.get("VFD-09"), "code")
        self.assertEqual(kinds.get("LOTO"), "acronym")
        self.assertEqual(kinds.get("SDS"), "acronym")
        self.assertIn("sop-412", keys)
        self.assertIn("1910.147", keys)
        self.assertEqual(keys_from_query("what is 1910.147 LOTO?"), ["1910.147", "loto"])

    def test_phrase_in_text_uses_word_boundaries(self):
        self.assertTrue(phrase_in_text("bay 4", "Work at Bay 4 today."))
        self.assertFalse(phrase_in_text("bay 4", "Shutdown at Bay 40 today."))
        self.assertFalse(phrase_in_text("pm", "equipment list"))
        self.assertTrue(phrase_in_text("pm", "Schedule PM next week."))
        keys = keys_from_query_with_overrides(
            "Bay 40 shutdown",
            phrases=["bay 4"],
            overrides=NeedleOverrides(),
        )
        self.assertNotIn("bay 4", keys)
        keys = keys_from_query_with_overrides(
            "equipment list",
            phrases=[],
            overrides=NeedleOverrides(
                include=[],
                exclude=set(),
                aliases={"pm": "pm"},
            ),
        )
        self.assertNotIn("pm", keys)

    def test_register_extractor_plugin(self):
        def shelfmarks(text: str):
            if "Vat. gr." in text:
                return [("Vat. gr. 2228", "shelfmark", "vat. gr. 2228")]
            return []

        register_extractor(shelfmarks)
        try:
            needles = extract_needles("See Vat. gr. 2228 for the reading.")
            self.assertTrue(any(n.kind == "shelfmark" for n in needles))
            self.assertIn("vat. gr. 2228", {n.key for n in needles})
        finally:
            from grain.needles import extract as extract_mod

            extract_mod._EXTRACTORS.remove(shelfmarks)


class NeedleStoreTests(unittest.TestCase):
    def test_upsert_search_delete_and_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            source = str((settings.raw_docs_dir / "loto.txt").resolve())
            store = open_store_for_write(settings)
            import json
            from grain.store.corpus import corpus_stamp

            store.write_stamp(json.dumps(corpus_stamp(settings), sort_keys=True))
            self.assertEqual(store.needle_search(["1910.147"], limit=5), [])

            chunks = [
                {
                    "id": "span1",
                    "chunk": "OSHA 1910.147 governs LOTO energy isolation.",
                    "path": source,
                    "page_number": 1,
                    "ordinal": 0,
                    "role": "body",
                }
            ]
            store.upsert(chunks, [_unit([1.0, 0.0, 0.0, 0.0])])
            from grain.needles import needles_for_chunks

            written = store.upsert_needles(needles_for_chunks(chunks))
            self.assertGreaterEqual(written, 2)

            hits = store.needle_search(["1910.147", "loto"], limit=10)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["id"], "span1")
            self.assertIsNone(hits[0]["distance"])

            store.delete_needles_for_source(source)
            self.assertEqual(store.needle_search(["1910.147"], limit=5), [])

            store.upsert_needles(needles_for_chunks(chunks))
            store.delete_ids(["span1"])
            self.assertEqual(store.needle_search(["loto"], limit=5), [])

            store.upsert(chunks, [_unit([1.0, 0.0, 0.0, 0.0])])
            store.upsert_needles(needles_for_chunks(chunks))
            store.rebuild()
            self.assertEqual(store.needle_search(["loto"], limit=5), [])

    def test_ingest_and_retrieve_use_needles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "osha.txt"
            doc.write_text(
                "OSHA regulation 1910.147 requires LOTO before servicing.",
                encoding="utf-8",
            )
            store = open_store_for_write(settings)
            emb = _FakeEmbeddings()
            written = Ingestor(settings, embeddings=emb, store=store).run()
            self.assertGreaterEqual(written, 1)

            # Needle path alone should find the span even with a weak embedder query.
            hits = retrieve(settings, "1910.147", embeddings=emb, store=store)
            self.assertTrue(hits)
            self.assertTrue(any("1910.147" in (h.get("text") or "") for h in hits))


if __name__ == "__main__":
    unittest.main()
