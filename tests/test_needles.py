"""Needle extraction, store lookup, and retrieve wiring."""

from __future__ import annotations

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from grain.ingest import Ingestor
from grain.needles import (
    extract_needles,
    keys_from_query,
    normalize_needle,
    phrase_in_text,
    register_extractor,
)
from grain.needles import NeedleOverrides, canonical_needle_key, keys_from_query_with_overrides
from grain.needles.review import (
    DiscoveredCandidate,
    NeedlePolicy,
    _accepted_layer2_keys,
    needles_for_span,
)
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

    def test_canonical_key_drops_excluded_alias_and_target(self):
        self.assertEqual(
            canonical_needle_key("lock-out", aliases={"lock-out": "loto"}),
            "loto",
        )
        self.assertIsNone(canonical_needle_key("LOTO", exclude={"loto"}))
        self.assertIsNone(
            canonical_needle_key(
                "lock-out", exclude={"lock-out"}, aliases={"lock-out": "loto"}
            )
        )
        self.assertIsNone(
            canonical_needle_key(
                "lock-out", exclude={"loto"}, aliases={"lock-out": "loto"}
            )
        )

    def test_excluded_layer1_key_stays_out_of_query_and_index(self):
        overrides = NeedleOverrides(exclude={"loto"})
        keys = keys_from_query_with_overrides(
            "Follow LOTO 1910.147",
            overrides=overrides,
        )
        self.assertIn("1910.147", keys)
        self.assertNotIn("loto", keys)
        indexed = needles_for_span(
            "Follow LOTO before service.",
            span_id="s1",
            source="a.txt",
            policy=NeedlePolicy(overrides=overrides, layer2={}, include_keys={}),
        )
        self.assertFalse(any(n.key == "loto" for n in indexed))

    def test_excluded_alias_does_not_emit_canonical(self):
        overrides = NeedleOverrides(
            exclude={"lock-out"},
            aliases={"lock-out": "loto"},
            include=[
                {
                    "raw": "lock-out",
                    "key": "loto",
                    "kind": "custom",
                    "aliases": ["lock-out"],
                }
            ],
        )
        keys = keys_from_query_with_overrides(
            "Follow lock-out 1910.147",
            overrides=overrides,
        )
        self.assertIn("1910.147", keys)
        self.assertNotIn("loto", keys)
        self.assertNotIn("lock-out", keys)
        indexed = needles_for_span(
            "Follow lock-out before service.",
            span_id="s1",
            source="a.txt",
            policy=NeedlePolicy(
                overrides=overrides,
                layer2={},
                include_keys={"loto": overrides.include[0]},
            ),
        )
        self.assertFalse(any(n.key in {"loto", "lock-out"} for n in indexed))
        self.assertNotIn("lock-out", NeedlePolicy(
            overrides=overrides, layer2={}, include_keys={"loto": overrides.include[0]}
        ).phrase_keys)

    def test_excluded_canonical_drops_alias_from_query_index_and_policy(self):
        overrides = NeedleOverrides(
            exclude={"loto"},
            aliases={"lock-out": "loto", "lockout": "loto"},
        )
        keys = keys_from_query_with_overrides(
            "Follow lock-out lockout 1910.147",
            overrides=overrides,
        )
        self.assertIn("1910.147", keys)
        self.assertNotIn("loto", keys)
        self.assertNotIn("lock-out", keys)
        indexed = needles_for_span(
            "Follow lock-out before service.",
            span_id="s1",
            source="a.txt",
            policy=NeedlePolicy(overrides=overrides, layer2={}, include_keys={}),
        )
        self.assertFalse(any(n.key in {"loto", "lock-out"} for n in indexed))
        accepted = _accepted_layer2_keys(
            [
                DiscoveredCandidate(
                    key="lock-out",
                    kind="custom",
                    df=2,
                    count=2,
                    samples=("lock-out",),
                    layer=2,
                )
            ],
            overrides,
        )
        self.assertEqual(accepted, {})
        policy = NeedlePolicy(
            overrides=overrides,
            layer2={},
            include_keys={},
        )
        self.assertNotIn("loto", policy.phrase_keys)
        self.assertNotIn("lock-out", policy.phrase_keys)

    def test_include_raw_and_alias_map_to_key_without_alias_table(self):
        overrides = NeedleOverrides(
            include=[
                {
                    "raw": "lockout tagout",
                    "key": "loto",
                    "kind": "custom",
                    "aliases": ["lock-out"],
                }
            ],
        )
        keys = keys_from_query_with_overrides(
            "Follow lockout tagout and lock-out",
            overrides=overrides,
        )
        self.assertIn("loto", keys)
        indexed = needles_for_span(
            "Perform lockout tagout before service.",
            span_id="s1",
            source="a.txt",
            policy=NeedlePolicy(
                overrides=overrides,
                layer2={},
                include_keys={"loto": overrides.include[0]},
            ),
        )
        self.assertTrue(any(n.key == "loto" for n in indexed))

        excluded = NeedleOverrides(
            exclude={"lock-out"},
            include=overrides.include,
        )
        keys = keys_from_query_with_overrides(
            "Follow lock-out",
            overrides=excluded,
        )
        self.assertNotIn("loto", keys)

    def test_blank_discover_sample_does_not_drop_candidate(self):
        accepted = _accepted_layer2_keys(
            [
                DiscoveredCandidate(
                    key="bay 4",
                    kind="custom",
                    df=2,
                    count=2,
                    samples=("", "Bay 4"),
                    layer=2,
                )
            ],
            NeedleOverrides(),
        )
        self.assertEqual(accepted, {"bay 4": "custom"})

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

    def test_retrieve_keeps_bm25_when_cosine_overlaps(self):
        class _Store:
            def vector_search(self, qvec, k, min_cosine):
                return [{
                    "id": "span1",
                    "text": "OSHA 1910.147 lockout",
                    "cosine": 0.9,
                    "distance": 0.1,
                    "metadata": {"source": "osha.txt", "page": 1},
                }]

            def lexical_search(self, query, k):
                return [{
                    "id": "span1",
                    "text": "OSHA 1910.147 lockout",
                    "bm25": 4.5,
                    "distance": None,
                    "metadata": {"source": "osha.txt", "page": 1},
                }]

            def needle_search(self, keys, limit=50, truncated=None):
                return []

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            hits = retrieve(
                settings,
                "lockout",
                embeddings=_FakeEmbeddings(),
                store=_Store(),
                needle_phrases=[],
                needle_overrides=NeedleOverrides(exclude=set(), aliases={}),
            )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["cosine"], 0.9)
        self.assertEqual(hits[0]["bm25"], 4.5)

    def test_retrieve_rejects_nonpositive_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            with self.assertRaises(ValueError):
                retrieve(settings, "lockout", k=0, embeddings=_FakeEmbeddings(), store=object())

    def test_retrieve_does_not_mark_exact_k_as_truncated(self):
        class _Store:
            def vector_search(self, qvec, k, min_cosine):
                return [{
                    "id": "span1",
                    "text": "lockout",
                    "cosine": 0.9,
                    "distance": 0.1,
                    "metadata": {"source": "osha.txt", "page": 1},
                }][:k]

            def lexical_search(self, query, k):
                return []

            def needle_search(self, keys, limit=50):
                return []

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            truncated: list[str] = []
            hits = retrieve(
                settings,
                "lockout",
                k=1,
                embeddings=_FakeEmbeddings(),
                store=_Store(),
                needle_phrases=[],
                needle_overrides=NeedleOverrides(exclude=set(), aliases={}),
                truncated=truncated,
            )
        self.assertEqual(len(hits), 1)
        self.assertEqual(truncated, [])

    def test_needle_limit_and_budget_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(
                _settings(Path(tmp)),
                needle_limit_mult=1,
                needle_limit_min=1,
            )
            settings.raw_docs_dir.mkdir(parents=True)
            store = open_store_for_write(settings)
            import json
            from grain.store.corpus import corpus_stamp

            store.write_stamp(json.dumps(corpus_stamp(settings), sort_keys=True))
            chunks = []
            for i in range(3):
                source = str((settings.raw_docs_dir / f"n{i}.txt").resolve())
                (settings.raw_docs_dir / f"n{i}.txt").write_text(
                    f"Needle LOTO item {i}.", encoding="utf-8"
                )
                chunks.append({
                    "id": f"span{i}",
                    "chunk": f"Needle LOTO item {i}.",
                    "path": source,
                    "page_number": 1,
                    "ordinal": 0,
                    "role": "body",
                })
            store.upsert(chunks, [_unit([1.0, 0.0, 0.0, 0.0]) for _ in chunks])
            from grain.needles import needles_for_chunks

            store.upsert_needles(needles_for_chunks(chunks))
            truncated: list[str] = []
            hits = retrieve(
                replace(settings, top_k=2),
                "LOTO",
                k=2,
                embeddings=_FakeEmbeddings(),
                store=store,
                needle_phrases=[],
                needle_overrides=NeedleOverrides(exclude=set(), aliases={}),
                truncated=truncated,
            )
            needle_hits = [hit for hit in hits if hit.get("needle")]
            self.assertEqual(len(needle_hits), 2)
            self.assertIn("needle_limit", truncated)
            store.close()

        with tempfile.TemporaryDirectory() as tmp:
            fetch_settings = replace(
                _settings(Path(tmp)),
                needle_fetch_mult=1,
                needle_fetch_min=1,
            )
            fetch_settings.raw_docs_dir.mkdir(parents=True)
            store = open_store_for_write(fetch_settings)
            import json
            from grain.store.corpus import corpus_stamp

            store.write_stamp(json.dumps(corpus_stamp(fetch_settings), sort_keys=True))
            source = str((fetch_settings.raw_docs_dir / "dup.txt").resolve())
            dups = [
                {
                    "id": "dupspan0",
                    "chunk": "Needle LOTO first.",
                    "path": source,
                    "page_number": 1,
                    "ordinal": 0,
                    "role": "body",
                },
                {
                    "id": "dupspan1",
                    "chunk": "Needle LOTO second.",
                    "path": source,
                    "page_number": 1,
                    "ordinal": 1,
                    "role": "body",
                },
            ]
            store.upsert(dups, [_unit([1.0, 0.0, 0.0, 0.0]) for _ in dups])
            from grain.needles.model import Needle

            store.upsert_needles([
                Needle(key="loto", raw="LOTO", kind="acronym", span_id="dupspan0", source=source),
                Needle(key="loto", raw="LOTO", kind="acronym", span_id="dupspan0", source=source, is_alt=True),
                Needle(key="loto", raw="LOTO", kind="acronym", span_id="dupspan1", source=source),
                Needle(key="loto", raw="LOTO", kind="acronym", span_id="dupspan1", source=source, is_alt=True),
            ])
            fetch_truncated: list[str] = []
            fetched = store.needle_search(["loto"], limit=3, truncated=fetch_truncated)
            self.assertEqual(len(fetched), 2)
            self.assertIn("needle_fetch", fetch_truncated)
            store.close()


if __name__ == "__main__":
    unittest.main()
