"""Fixture tests for the evidence-first graph. No live model or index."""

from __future__ import annotations

import unittest
from pathlib import Path

from mill.budget import ContextProfile, pack
from mill.config import Settings
from mill.evidence import (
    EvidenceStore,
    Span,
    detect_intent,
    filter_candidates,
    resolve_span,
    search_query,
)
from mill.graph import after_assess, assess_json_schema, parse_decision, run_turn


def _settings() -> Settings:
    return Settings(
        openai_base_url="http://127.0.0.1:9/v1",
        openai_api_key="test",
        llm_model="test-model",
        embedding_model="test-embed",
        raw_docs_dir=Path("."),
        chroma_dir=Path("."),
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


FIXTURES = {
    "cleaning up blood": [
        {
            "id": "blood:8:0",
            "text": "All employees will utilize universal precautions.",
            "metadata": {"source": "osha3186-bloodborne-pathogens.pdf", "page": 8},
            "distance": 0.4,
            "cosine": 0.8,
        },
        {
            "id": "blood:15:0",
            "text": "Employees with occupational exposure to bloodborne pathogens receive training.",
            "metadata": {"source": "osha3186-bloodborne-pathogens.pdf", "page": 15},
            "distance": 0.5,
            "cosine": 0.75,
        },
    ],
    "blood spill contaminated surface cleanup": [
        {
            "id": "blood:10:0",
            "text": "Contaminated work surfaces shall be decontaminated after completion of procedures.",
            "metadata": {"source": "osha3186-bloodborne-pathogens.pdf", "page": 10},
            "distance": 0.3,
            "cosine": 0.85,
        },
    ],
}


class GraphTests(unittest.TestCase):
    def test_resolve_span(self):
        store = EvidenceStore()
        store.add_hits(FIXTURES["cleaning up blood"])
        quote, label = resolve_span(store.spans["E1"], store.chunks)
        self.assertIn("universal precautions", quote)
        self.assertEqual(label, "osha3186-bloodborne-pathogens.pdf p.8")

    def test_resolve_span_rejects_bad_offsets(self):
        chunks = {"c1": {"text": "abc", "metadata": {"source": "a.pdf", "page": 1}}}
        with self.assertRaises(ValueError):
            resolve_span(Span("c1", 0, 99), chunks)

    def test_pack_boundary(self):
        size = {"E1": 4, "E2": 1}
        count = lambda ids: 6 + sum(size[i] for i in ids)
        self.assertEqual(pack(["E1", "E2"], list, count, 14, 4), ["E1"])
        self.assertEqual(pack(["E1", "E2"], list, count, 15, 4), ["E1", "E2"])

    def test_intent_and_search_query(self):
        q = "what should I write in my jsa for cleaning up blood?"
        self.assertEqual(detect_intent(q), "jsa")
        self.assertEqual(search_query(q, "jsa"), "cleaning up blood")
        self.assertEqual(detect_intent("What is a JSA?"), "qa")

    def test_ready_one_search(self):
        calls: list[str] = []

        def retrieve_fn(_settings, query):
            calls.append(query)
            return list(FIXTURES.get(query, FIXTURES["cleaning up blood"]))

        def assess_fn(_system, user):
            self.assertIn("[E1]", user)
            return (
                '{"decision":"ready","kept":["E1"],"gap":"","next_query":"","clarification":""}',
                "stop",
            )

        result = run_turn(
            _settings(),
            "what should I write in my jsa for cleaning up blood?",
            retrieve_fn=retrieve_fn,
            assess_fn=assess_fn,
            profile=ContextProfile(window=4096, completion_reserve=200),
        )
        self.assertEqual(calls, ["cleaning up blood"])
        self.assertIn("universal precautions", result.answer)
        self.assertIn("osha3186-bloodborne-pathogens.pdf p.8", result.answer)
        self.assertNotIn("tool_call", result.answer)
        self.assertEqual(result.contexts, [])
        self.assertEqual(result.kept_ids, ["blood:8:0"])
        self.assertFalse(any(i.startswith("E") for i in result.kept_ids))
        self.assertEqual(result.run["kept"], ["blood:8:0"])
        self.assertNotIn("E1", result.run["kept"])

    def test_need_evidence_then_ready(self):
        calls: list[str] = []
        pass_n = {"n": 0}

        def retrieve_fn(_settings, query):
            calls.append(query)
            return list(FIXTURES.get(query, []))

        def assess_fn(_system, user):
            pass_n["n"] += 1
            if pass_n["n"] == 1:
                return (
                    '{"decision":"need_evidence","kept":["E1"],'
                    '"gap":"surface cleanup method",'
                    '"next_query":"blood spill contaminated surface cleanup",'
                    '"clarification":""}',
                    "stop",
                )
            self.assertIn("decontaminated", user)
            return (
                '{"decision":"ready","kept":["E3"],"gap":"","next_query":"","clarification":""}',
                "stop",
            )

        result = run_turn(
            _settings(),
            "what should I write in my jsa for cleaning up blood?",
            retrieve_fn=retrieve_fn,
            assess_fn=assess_fn,
            profile=ContextProfile(window=4096, completion_reserve=200),
        )
        self.assertEqual(
            calls,
            ["cleaning up blood", "blood spill contaminated surface cleanup"],
        )
        self.assertIn("universal precautions", result.answer)
        self.assertIn("decontaminated", result.answer)

    def test_duplicate_query_stops(self):
        self.assertEqual(
            after_assess(
                {
                    "decision": "need_evidence",
                    "next_query": "cleaning up blood",
                    "gap": "more",
                    "queries_run": ["cleaning up blood"],
                }
            ),
            "render",
        )

    def test_unknown_id_invalid(self):
        parsed = parse_decision(
            '{"decision":"ready","kept":["E99"],"gap":"","next_query":"","clarification":""}',
            "stop",
            ["E1"],
        )
        self.assertEqual(parsed["decision"], "invalid")
        self.assertEqual(parsed["kept"], [])

    def test_clarify(self):
        def retrieve_fn(_settings, query):
            return list(FIXTURES["cleaning up blood"])

        def assess_fn(_system, _user):
            return (
                '{"decision":"need_user_input","kept":["E1"],"gap":"",'
                '"next_query":"","clarification":"Which machine is this for?"}',
                "stop",
            )

        result = run_turn(
            _settings(),
            "what is the procedure for our packaging line?",
            retrieve_fn=retrieve_fn,
            assess_fn=assess_fn,
            profile=ContextProfile(window=4096, completion_reserve=200),
        )
        self.assertEqual(result.answer, "Which machine is this for?")

    def test_corpus_status_bypasses_graph(self):
        from mill.ask import CORPUS_STATUS

        self.assertTrue(CORPUS_STATUS.search("how much of the corpus is ingested?"))

    def test_filter_fails_closed_below_min_score(self):
        store = EvidenceStore()
        ids = store.add_hits(
            [
                {
                    "id": "weak",
                    "text": "Unrelated boilerplate text with zero term overlap.",
                    "metadata": {"source": "doc.pdf", "page": 1},
                    "cosine": 0.1,
                },
            ]
        )
        kept = filter_candidates(ids, store, "torque specification", min_score=0.2)
        self.assertEqual(kept, [])

    def test_filter_preserves_exact_identifier_hit(self):
        store = EvidenceStore()
        ids = store.add_hits(
            [
                {
                    "id": "exact",
                    "text": "Standard 1910.147 covers control of hazardous energy.",
                    "metadata": {"source": "manual.pdf", "page": 4},
                    "distance": None,
                },
            ]
        )
        kept = filter_candidates(ids, store, "1910.147")
        self.assertEqual(kept, ["E1"])

    def test_assess_rejecting_all_refuses_cleanly(self):
        def retrieve_fn(_settings, _query):
            return list(FIXTURES["cleaning up blood"])

        def assess_fn(_system, user):
            self.assertIn("universal precautions", user)
            return (
                '{"decision":"ready","kept":[],"gap":"","next_query":"","clarification":""}',
                "stop",
            )

        result = run_turn(
            _settings(),
            "what is the torque spec for valve B?",
            retrieve_fn=retrieve_fn,
            assess_fn=assess_fn,
            profile=ContextProfile(window=4096, completion_reserve=200),
        )
        self.assertEqual(result.outcome, "refuse")
        self.assertEqual(result.kept_ids, [])
        self.assertIn("don't know", result.answer.lower())
        self.assertEqual(
            result.run["trace"],
            ["search", "filter", "rerank", "pack", "assess", "render"],
        )

    def test_empty_filter_refuses_without_calling_model(self):
        def retrieve_fn(_settings, _query):
            return [
                {
                    "id": "weak",
                    "text": "Completely unrelated text.",
                    "metadata": {"source": "other.pdf", "page": 1},
                    "cosine": 0.05,
                }
            ]

        def assess_fn(_system, _user):
            raise AssertionError("model should not be called when filter returns empty")

        result = run_turn(
            _settings(),
            "torque spec for valve B",
            retrieve_fn=retrieve_fn,
            assess_fn=assess_fn,
            profile=ContextProfile(window=4096, completion_reserve=200),
        )
        self.assertEqual(result.outcome, "refuse")
        self.assertEqual(result.kept_ids, [])
        self.assertEqual(result.run["trace"], ["search", "filter", "rewrite", "render"])

    def test_assess_json_schema_constrains_offered_ids(self):
        schema = assess_json_schema(["E1", "E2"])
        self.assertEqual(schema["properties"]["kept"]["items"]["enum"], ["E1", "E2"])
        self.assertFalse(schema["additionalProperties"])

    def test_invalid_assess_logs_error_and_preview(self):
        notes: list[str] = []

        def retrieve_fn(_settings, _query):
            return list(FIXTURES["cleaning up blood"])

        def assess_fn(_system, _user):
            return ("not json at all", "stop")

        result = run_turn(
            _settings(),
            "how do I clean up blood?",
            notes.append,
            retrieve_fn=retrieve_fn,
            assess_fn=assess_fn,
            profile=ContextProfile(window=4096, completion_reserve=200),
        )
        self.assertEqual(result.outcome, "refuse")
        entry = result.run["decision_path"][0]
        self.assertEqual(entry["decision"], "invalid")
        self.assertEqual(entry["error"], "invalid_json")
        self.assertEqual(entry["finish_reason"], "stop")
        self.assertEqual(entry["raw_preview"], "not json at all")
        self.assertTrue(any("invalid_json" in n for n in notes))

    def test_reranker_reorders_and_drops_below_threshold(self):
        def retrieve_fn(_settings, _query):
            return list(FIXTURES["cleaning up blood"])

        def rerank_fn(_query, texts):
            # Drop first passage (below -4.0), promote second passage.
            return [-5.0, 3.5]

        def assess_fn(_system, user):
            self.assertNotIn("[E1]", user)
            self.assertIn("[E2]", user)
            return (
                '{"decision":"ready","kept":["E2"],"gap":"","next_query":"","clarification":""}',
                "stop",
            )

        result = run_turn(
            _settings(),
            "cleaning up blood",
            retrieve_fn=retrieve_fn,
            rerank_fn=rerank_fn,
            assess_fn=assess_fn,
            profile=ContextProfile(window=4096, completion_reserve=200),
        )
        self.assertEqual(result.outcome, "ready")
        self.assertEqual(result.kept_ids, ["blood:15:0"])

    def test_reranker_dropping_all_refuses_without_calling_assess(self):
        def retrieve_fn(_settings, _query):
            return list(FIXTURES["cleaning up blood"])

        def rerank_fn(_query, texts):
            return [-8.0 for _ in texts]

        def assess_fn(_system, _user):
            raise AssertionError("assess must not run when reranker drops everything")

        result = run_turn(
            _settings(),
            "torque spec for valve B",
            retrieve_fn=retrieve_fn,
            rerank_fn=rerank_fn,
            assess_fn=assess_fn,
            profile=ContextProfile(window=4096, completion_reserve=200),
        )
        self.assertEqual(result.outcome, "refuse")
        self.assertEqual(result.kept_ids, [])
        self.assertEqual(
            result.run["trace"],
            ["search", "filter", "rerank", "rewrite", "render"],
        )

    def test_zero_hit_rewrite_retries_and_succeeds(self):
        calls: list[str] = []

        def retrieve_fn(_settings, query):
            calls.append(query)
            if "lockout" in query.casefold():
                return [
                    {
                        "id": "loto:7:0",
                        "text": "Lockout/tagout (LOTO) prevents unexpected energization.",
                        "metadata": {"source": "osha3120-lockout-tagout.pdf", "page": 7},
                        "cosine": 0.7,
                    }
                ]
            return []

        def rewrite_fn(_system, _user):
            return ('{"next_query":"lockout tagout hazardous energy"}', "stop")

        def assess_fn(_system, user):
            self.assertIn("unexpected energization", user)
            return (
                '{"decision":"ready","kept":["E1"],"gap":"","next_query":"","clarification":""}',
                "stop",
            )

        result = run_turn(
            _settings(),
            "what is loto?",
            retrieve_fn=retrieve_fn,
            rewrite_fn=rewrite_fn,
            assess_fn=assess_fn,
            profile=ContextProfile(window=4096, completion_reserve=200),
        )
        self.assertEqual(calls, ["what is loto?", "lockout tagout hazardous energy"])
        self.assertEqual(result.outcome, "ready")
        self.assertEqual(result.kept_ids, ["loto:7:0"])
        self.assertIn("rewrite", result.run["trace"])
        self.assertIn("retry", result.run["trace"])

    def test_lexical_bm25_finds_acronym(self):
        from grain.lexical import LexicalIndex

        lex = LexicalIndex(
            ids=["a", "b"],
            documents=[
                "General ladder inspection checklist.",
                "Employees must follow LOTO procedures before servicing.",
            ],
            metadatas=[
                {"source": "ladders.pdf", "page": 1},
                {"source": "energy.pdf", "page": 5},
            ],
        )
        hits = lex.search("what is loto?", k=5)
        self.assertEqual([h["id"] for h in hits], ["b"])
        self.assertIsNone(hits[0]["distance"])

    def test_search_query_strips_conversational_wrapper(self):
        self.assertEqual(
            search_query("what info do we have about blood cleanup?", "qa"),
            "blood cleanup",
        )
        self.assertEqual(
            search_query("do we have anything on lockout/tagout?", "qa"),
            "lockout/tagout",
        )


if __name__ == "__main__":
    unittest.main()
