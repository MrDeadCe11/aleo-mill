"""Baseline eval scoring (LLM-free SpanRefs)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.replay import load_questions, result_from_query, score_replay, summarize  # noqa: E402
from evals.score import is_refuse_item, score_item  # noqa: E402

QUESTIONS = ROOT / "evals" / "questions.jsonl"


class EvalScoreTests(unittest.TestCase):
    def test_questions_use_mill_refuse_marker(self):
        rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 21)
        grounded = [r for r in rows if r.get("expected_source_substr")]
        refuse = [r for r in rows if is_refuse_item(r)]
        self.assertEqual(len(grounded), 19)
        self.assertEqual(len(refuse), 2)
        for row in refuse:
            self.assertEqual(row.get("expected_outcome"), "empty")
            self.assertNotIn("expected_contains", row)

    def test_grounded_pass_on_any_kept_source(self):
        item = {"id": "loto-1", "expected_source_substr": "osha3120"}
        result = {
            "outcome": "ready",
            "spans": [
                {"source": "osha3170-safeguarding-equipment-amputations.pdf"},
                {"source": "osha3120-lockout-tagout.pdf"},
            ],
        }
        scored = score_item(item, result)
        self.assertTrue(scored["passed"])
        self.assertEqual(scored["kind"], "grounded")

    def test_grounded_fail_wrong_or_empty(self):
        item = {"id": "jha-1", "expected_source_substr": "osha3071"}
        miss = score_item(
            item,
            {"outcome": "ready", "spans": [{"source": "osha3120-lockout-tagout.pdf"}]},
        )
        empty = score_item(item, {"outcome": "empty", "spans": []})
        self.assertFalse(miss["passed"])
        self.assertFalse(empty["passed"])
        self.assertEqual(empty["outcome"], "empty")

    def test_ladder_substr_matches_any_ladder_doc(self):
        item = {"id": "ladder-1", "expected_source_substr": "ladder"}
        scored = score_item(
            item,
            {
                "outcome": "ready",
                "spans": [{"source": "niosh-2016-161-portable-ladder-safety.pdf"}],
            },
        )
        self.assertTrue(scored["passed"])

    def test_refuse_pass_only_when_empty(self):
        item = {"id": "refuse-1", "expected_outcome": "empty"}
        ok = score_item(item, {"outcome": "empty", "spans": []})
        bad = score_item(
            item,
            {"outcome": "ready", "spans": [{"source": "osha3120-lockout-tagout.pdf"}]},
        )
        self.assertTrue(ok["passed"])
        self.assertFalse(bad["passed"])
        self.assertEqual(ok["kind"], "refuse")

    def test_legacy_dont_know_is_refuse(self):
        item = {"id": "refuse-x", "expected_contains": "don't know"}
        self.assertTrue(is_refuse_item(item))
        scored = score_item(item, {"outcome": "empty", "spans": []})
        self.assertTrue(scored["passed"])

    def test_load_and_summarize_replay(self):
        questions = load_questions(QUESTIONS)
        results = []
        for q in questions:
            if is_refuse_item(q):
                results.append({"outcome": "empty", "spans": []})
            else:
                needle = q["expected_source_substr"]
                results.append(
                    {
                        "outcome": "ready",
                        "spans": [{"source": f"data/raw/osha/{needle}-book.pdf"}],
                    }
                )
        scored = score_replay(questions, results)
        summary = summarize(scored)
        self.assertEqual(summary["total"], 21)
        self.assertEqual(summary["passed"], 21)
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["outcomes"].get("ready"), 19)
        self.assertEqual(summary["outcomes"].get("empty"), 2)

    def test_result_from_query_uses_run_outcome(self):
        class Fake:
            spans = [{"source": "osha3120-lockout-tagout.pdf"}]
            effective_query = "loto"
            trace = ["search"]
            run = {
                "id": "abc",
                "outcome": "ready",
                "citations": [{"source": "osha3120-lockout-tagout.pdf", "page": 1}],
            }

        payload = result_from_query(Fake())
        self.assertEqual(payload["outcome"], "ready")
        self.assertEqual(payload["run_id"], "abc")


if __name__ == "__main__":
    unittest.main()
