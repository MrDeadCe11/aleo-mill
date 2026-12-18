"""Language + context pack registry, tandem merge, and wiring."""

from __future__ import annotations

import unittest
from pathlib import Path

from grain.hygiene import infer_role, tokenize
from grain.needles import extract_needles
from grain.packs import (
    ActiveHygiene,
    ContextPack,
    LanguagePack,
    activate,
    active,
    available_contexts,
    available_languages,
    parse_context_packs,
    parse_language_packs,
    register_context,
    register_language,
)
from grain.packs.language import EN


def _reset() -> None:
    activate(("en",), ("base",))


class PackTests(unittest.TestCase):
    def tearDown(self) -> None:
        _reset()

    def test_defaults_and_parse(self):
        self.assertIn("en", available_languages())
        self.assertIn("base", available_contexts())
        self.assertIn("industrial", available_contexts())
        self.assertIn("research", available_contexts())
        self.assertEqual(parse_language_packs(None), ("en",))
        self.assertEqual(parse_language_packs("en, el"), ("en", "el"))
        self.assertEqual(parse_context_packs(None), ("base",))
        self.assertEqual(parse_context_packs("none"), ())
        self.assertEqual(
            parse_context_packs("base,industrial"), ("base", "industrial")
        )
        act = activate(("en",), ("base",))
        self.assertEqual(act.language_ids, ("en",))
        self.assertEqual(act.context_ids, ("base",))
        self.assertIn("the", act.stopwords)
        self.assertIn("document", act.query_stopwords)
        self.assertIn("REV", act.acronym_stop)
        self.assertIn("TBL", act.acronym_stop)

    def test_tokenize_and_roles_use_active_en(self):
        activate(("en",), ())
        self.assertNotIn("the", tokenize("the lockout procedure"))
        self.assertIn("lockout", tokenize("the lockout procedure"))
        # stopwords-iso coverage (was missing from the hand list)
        self.assertNotIn("because", tokenize("because lockout failed"))
        toc = "Table of Contents\nIntro..........1\nSafety.........5\nAppendix......20"
        self.assertEqual(infer_role(toc), "toc")

    def test_iso_stopwords_helper(self):
        from grain.packs.language import iso_stopwords

        en = iso_stopwords("en")
        self.assertIn("the", en)
        self.assertNotIn("10", en)  # pure digits dropped
        self.assertEqual(iso_stopwords("zzz"), frozenset())

    def test_language_tandem_unions_stops(self):
        other = LanguagePack(
            id="testxx",
            stopwords=frozenset({"lockout"}),
            query_stopwords=frozenset({"procedure"}),
            acronym_stop=frozenset({"XYZ"}),
        )
        register_language(other)
        try:
            act = activate(("en", "testxx"), ("base",))
            self.assertEqual(act.language_ids, ("en", "testxx"))
            self.assertIn("the", act.stopwords)
            self.assertIn("lockout", act.stopwords)
            tokens = tokenize("the lockout procedure shutdown")
            self.assertNotIn("lockout", tokens)
            self.assertIn("shutdown", tokens)  # content word; ISO stops "works"
            self.assertIn("XYZ", act.acronym_stop)
        finally:
            from grain.packs import _LANGUAGE

            _LANGUAGE.pop("testxx", None)
            _reset()

    def test_base_layer2_document_headers(self):
        text = "Document #: DOC-100\nRevision: B\nFilename: sop.pdf"
        activate(("en",), ("base",))
        keys = {key for _, _, key in active().layer2_candidates(text)}
        self.assertIn("doc-100", keys)
        self.assertIn("b", keys)
        self.assertIn("sop.pdf", keys)

        activate(("en",), ())
        bare = {key for _, _, key in active().layer2_candidates(text)}
        self.assertNotIn("doc-100", bare)

    def test_context_layer2_industrial(self):
        text = "Equipment ID: UNIT-99A\nWork near Bay 4."
        activate(("en",), ("base", "industrial"))
        keys = {key for _, _, key in active().layer2_candidates(text)}
        self.assertIn("unit-99a", keys)
        self.assertIn("bay 4", keys)

        activate(("en",), ("base",))
        bare = {key for _, _, key in active().layer2_candidates(text)}
        self.assertNotIn("unit-99a", bare)
        self.assertNotIn("bay 4", bare)

    def test_context_research_headers(self):
        activate(("en",), ("base", "research"))
        hits = active().layer2_candidates("DOI: 10.1000/xyz123\nAuthor: Ada Lovelace")
        keys = {key for _, _, key in hits}
        self.assertIn("10.1000/xyz123", keys)
        self.assertIn("ada lovelace", keys)

    def test_tandem_contexts(self):
        ctx = ContextPack(
            id="testctx",
            stopwords=frozenset({"widget"}),
            query_stopwords=frozenset({"frob"}),
        )
        register_context(ctx)
        try:
            act = activate(("en",), ("base", "industrial", "testctx"))
            self.assertEqual(act.context_ids, ("base", "industrial", "testctx"))
            self.assertIn("widget", act.stopwords)
            self.assertIn("jsa", act.query_stopwords)
            self.assertIn("frob", act.query_stopwords)
            self.assertIn("document", act.query_stopwords)
        finally:
            from grain.packs import _CONTEXT

            _CONTEXT.pop("testctx", None)
            _reset()

    def test_unknown_packs_raise(self):
        with self.assertRaises(ValueError):
            activate(("en", "no_such_lang"), ("base",))
        with self.assertRaises(ValueError):
            activate(("en",), ("base", "no_such_ctx"))

    def test_acronym_stop_from_language(self):
        activate(("en",), ("base",))
        needles = extract_needles("Remember THE and LOTO.")
        keys = {n.key for n in needles}
        self.assertNotIn("the", keys)
        self.assertIn("loto", keys)

    def test_active_helper_defaults(self):
        activate(("en",), ("base",))
        self.assertIsInstance(active(), ActiveHygiene)
        self.assertIs(active().packs[0], EN)

    def test_index_stamp_includes_packs(self):
        from mill.config import Settings
        from mill.stamp import index_stamp_for

        settings = Settings(
            openai_base_url="http://127.0.0.1:9/v1",
            openai_api_key="x",
            llm_model="dummy",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            raw_docs_dir=Path("/tmp"),
            collection_name="corpus",
            top_k=5,
            min_cosine=0.1,
            chunk_size=400,
            chunk_overlap=40,
            llm_temperature=0.0,
            llm_max_tokens=64,
            llm_thinking_budget=None,
            context_window=None,
            allow_external_calls=False,
            embedding_refresh=False,
            language_packs=("en",),
            context_packs=("base", "industrial"),
        )
        stamp = index_stamp_for(settings)
        self.assertEqual(stamp["language_packs"], ["en"])
        self.assertEqual(stamp["context_packs"], ["base", "industrial"])


if __name__ == "__main__":
    unittest.main()
