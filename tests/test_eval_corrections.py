"""Offline rescoring changes labels without changing the saved evidence."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.corrections import apply_corrections, rescore  # noqa: E402
from evals.replay import score_replay, summarize  # noqa: E402


class EvalCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.questions = [
            {"id": "fall", "question": "What fall protections exist?", "expected_source_substr": "wrong"},
            {"id": "local", "question": "Where is our plan?", "expected_outcome": "empty"},
        ]
        evidence = [
            {"outcome": "ready", "citations": [{"source": "guide.pdf", "page": 13}]},
            {"outcome": "empty", "citations": []},
        ]
        rows = score_replay(self.questions, evidence)
        rows[0]["run_id"] = "run-fall"
        self.card = {"items": rows, "summary": summarize(rows), "run_stamp": {"test": 1}}
        self.corrections = [{
            "id": "fall",
            "before": {"expected_source_substr": "wrong"},
            "after": {"expected_source_substr": "guide.pdf"},
            "reason": "Verified guide page 13",
        }]

    def test_rescore_joins_by_id_and_preserves_original(self):
        report = rescore(self.card, self.questions[::-1], self.corrections)
        self.assertEqual(self.card["summary"]["passed"], 1)
        self.assertEqual(self.questions[0]["expected_source_substr"], "wrong")
        self.assertEqual(report["summary"]["passed"], 2)
        self.assertEqual(report["rescore"]["before_summary"], self.card["summary"])
        self.assertEqual(report["rescore"]["gained"], ["fall"])
        self.assertEqual(report["rescore"]["lost"], [])
        self.assertEqual(report["items"][0]["run_id"], "run-fall")
        self.assertEqual(report["run_stamp"], self.card["run_stamp"])
        self.assertEqual([r["sources"] for r in report["items"]],
                         [r["sources"] for r in self.card["items"]])

    def test_rejects_bad_corrections(self):
        correction = self.corrections[0]
        cases = [
            ([correction, correction], "duplicate id"),
            ([{**correction, "id": "typo"}], "unknown question"),
            ([{**correction, "before": {"expected_source_substr": "older"}}], "stale correction"),
            ([{**correction, "after": {"expected_source_substr": " "}}], "one non-empty source"),
            ([{**correction, "reason": ""}], "missing review reason"),
        ]
        for corrections, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                apply_corrections(self.questions, corrections)

    def test_rejects_mismatched_base_or_missing_item(self):
        wrong = [
            self.questions[0],
            {"id": "local", "question": self.questions[1]["question"], "expected_source_substr": "other"},
        ]
        for card, questions, error in [
            (self.card, wrong, "does not reproduce"),
            ({**self.card, "items": self.card["items"][:1]}, self.questions, "same IDs"),
            ({**self.card, "questions": self.questions},
             [{**self.questions[0], "question": "Edited wording"}, self.questions[1]],
             "saved question snapshot"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                rescore(card, questions, self.corrections)

    def test_outcome_label_can_change_without_changing_observed_outcome(self):
        corrections = [{
            "id": "local",
            "before": {"expected_outcome": "empty"},
            "after": {"expected_source_substr": "site-plan.pdf"},
            "reason": "The original corpus contains the site plan",
        }]
        report = rescore(self.card, self.questions, corrections)
        self.assertEqual(report["rescore"]["lost"], ["local"])
        self.assertEqual(report["items"][1]["kind"], "grounded")
        self.assertEqual(report["items"][1]["outcome"], "empty")

    def test_cli_writes_new_card_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            card = path / "card.json"
            changes = path / "changes.json"
            out = path / "rescored.json"
            card.write_text(json.dumps({**self.card, "questions": self.questions}), encoding="utf-8")
            changes.write_text(json.dumps(self.corrections), encoding="utf-8")
            command = [
                sys.executable, "-S", str(ROOT / "scripts/rescore_evals.py"),
                "--scorecard", str(card), "--corrections", str(changes), "--out", str(out),
            ]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertIn("1/2 → 2/2", result.stdout)
            output = out.read_text(encoding="utf-8")
            self.assertEqual(json.loads(output)["summary"]["passed"], 2)
            retry = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(retry.returncode, 1)
            self.assertEqual(out.read_text(encoding="utf-8"), output)


if __name__ == "__main__":
    unittest.main()
