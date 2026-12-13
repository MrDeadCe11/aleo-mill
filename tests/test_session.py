"""Session clarification continuity."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from mill.ask import Answer
from mill.config import Settings
from mill.runtime import Mill
from mill.session import Session


def _settings(tmp: Path) -> Settings:
    return Settings(
        openai_base_url="http://127.0.0.1:8888/v1",
        openai_api_key="local",
        llm_model="test-model",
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
        llm_thinking_budget=None,
        context_window=2048,
        allow_external_calls=False,
        embedding_refresh=False,
    )


class SessionTests(unittest.TestCase):
    def test_clarify_then_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            session = Session(mill)
            calls: list[str] = []

            def fake_ask(question, on_status=None, write_run=True):
                calls.append(question)
                if len(calls) == 1:
                    return Answer(
                        question=question,
                        answer="Which machine is this for?",
                        contexts=[],
                        outcome="clarify",
                        run={
                            "question": question,
                            "kept": ["E1"],
                            "decision_path": [
                                {"decision": "need_user_input", "gap": "machine"}
                            ],
                        },
                    )
                return Answer(
                    question=question,
                    answer="Use LOTO on press #4.",
                    contexts=[],
                    outcome="ready",
                    run={"question": question, "kept": ["E1"], "decision_path": []},
                )

            mill.ask = fake_ask  # type: ignore[method-assign]

            first = session.ask("What is the procedure for our packaging line?")
            self.assertEqual(first.outcome, "clarify")
            self.assertIsNotNone(session.pending)
            self.assertEqual(session.pending.gap, "machine")
            self.assertEqual(session.pending.kept, ["E1"])

            second = session.ask("press #4")
            self.assertEqual(second.outcome, "ready")
            self.assertIsNone(session.pending)
            self.assertIn("Clarification:", calls[1])
            self.assertIn("press #4", calls[1])
            self.assertIn("packaging line", calls[1])
            self.assertEqual(len(session.history), 2)

    def test_empty_question_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Session(Mill(_settings(Path(tmp))))
            with self.assertRaises(ValueError):
                session.ask("   ")


if __name__ == "__main__":
    unittest.main()
