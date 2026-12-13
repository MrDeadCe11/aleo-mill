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
from mill.graph import after_assess, parse_decision, parse_judge, run_turn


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

    def test_filter_drops_confined_and_cover(self):
        store = EvidenceStore()
        ids = store.add_hits(
            [
                {
                    "id": "good",
                    "text": "All employees will utilize universal precautions for blood exposure.",
                    "metadata": {
                        "source": "osha3186-bloodborne-pathogens.pdf",
                        "page": 8,
                    },
                    "cosine": 0.4,
                },
                {
                    "id": "cover",
                    "text": "U.S. Department of Labor\nElaine L. Chao, Secretary\nOSHA 3186-06N",
                    "metadata": {
                        "source": "osha3186-bloodborne-pathogens.pdf",
                        "page": 3,
                    },
                    "cosine": 0.39,
                },
                {
                    "id": "confined",
                    "text": "On July 16, 1986, a worker entered a septic tank and collapsed.",
                    "metadata": {
                        "source": "niosh-87-113-confined-spaces.pdf",
                        "page": 22,
                    },
                    "cosine": 0.38,
                },
            ]
        )
        kept = filter_candidates(ids, store, "cleaning up blood")
        self.assertIn("E1", kept)
        self.assertNotIn("E2", kept)
        self.assertNotIn("E3", kept)

    def test_parse_judge_keeps_marked_ids(self):
        kept = parse_judge(
            '{"items":[{"id":"E1","keep":true,"role":"control"},'
            '{"id":"E2","keep":false,"role":"irrelevant"},'
            '{"id":"E9","keep":true,"role":"hazard"}]}',
            "stop",
            ["E1", "E2"],
        )
        self.assertEqual(kept, ["E1"])

    def test_judge_then_assess(self):
        def retrieve_fn(_settings, query):
            return list(FIXTURES["cleaning up blood"]) + [
                {
                    "id": "noise",
                    "text": "U.S. Department of Labor\nElaine L. Chao, Secretary",
                    "metadata": {
                        "source": "osha3186-bloodborne-pathogens.pdf",
                        "page": 3,
                    },
                    "cosine": 0.5,
                }
            ]

        def judge_fn(_system, user):
            self.assertIn("[E1]", user)
            return (
                '{"items":[{"id":"E1","keep":true,"role":"control"},'
                '{"id":"E2","keep":true,"role":"background"}]}',
                "stop",
            )

        def assess_fn(_system, user):
            self.assertIn("[E1]", user)
            self.assertNotIn("Department of Labor", user)
            return (
                '{"decision":"ready","kept":["E1"],"gap":"","next_query":"","clarification":""}',
                "stop",
            )

        result = run_turn(
            _settings(),
            "what should I write in my jsa for cleaning up blood?",
            retrieve_fn=retrieve_fn,
            judge_fn=judge_fn,
            assess_fn=assess_fn,
            profile=ContextProfile(window=4096, completion_reserve=200),
        )
        self.assertIn("universal precautions", result.answer)
        self.assertNotIn("Department of Labor", result.answer)

    def test_judge_empty_falls_back_to_pack(self):
        notes: list[str] = []

        def retrieve_fn(_settings, query):
            return list(FIXTURES["cleaning up blood"])

        def judge_fn(_system, _user):
            return ('{"items":[{"id":"E1","keep":false,"role":"irrelevant"}]}', "stop")

        def assess_fn(_system, user):
            self.assertIn("[E1]", user)
            return (
                '{"decision":"ready","kept":["E1"],"gap":"","next_query":"","clarification":""}',
                "stop",
            )

        result = run_turn(
            _settings(),
            "what should I write in my jsa for cleaning up blood?",
            notes.append,
            retrieve_fn=retrieve_fn,
            judge_fn=judge_fn,
            assess_fn=assess_fn,
            profile=ContextProfile(window=4096, completion_reserve=200),
        )
        self.assertTrue(any("using filtered pack" in n for n in notes))
        self.assertIn("universal precautions", result.answer)


if __name__ == "__main__":
    unittest.main()
