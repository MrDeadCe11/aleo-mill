"""Pure Mill query pipeline: zero-LLM default + opt-in LLM stages."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from mill.config import Settings, parse_llm_stages, save_env_values
from mill.llm import CompletionResult
from mill.runtime import Mill


def _settings(tmp: Path, **overrides) -> Settings:
    base = Settings(
        openai_base_url="http://127.0.0.1:9/v1",
        openai_api_key="local",
        llm_model="test-model",
        embedding_model="test-embed",
        raw_docs_dir=tmp / "raw",
        chroma_dir=tmp / "chroma",
        collection_name="test",
        top_k=5,
        min_cosine=0.25,
        chunk_size=800,
        chunk_overlap=120,
        llm_temperature=0.1,
        llm_max_tokens=128,
        llm_thinking_budget=None,
        context_window=2048,
        allow_external_calls=False,
        embedding_refresh=False,
    )
    return replace(base, **overrides)


class PipelineTests(unittest.TestCase):
    def test_zero_llm_query_returns_ranked_span_refs(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            mill.retrieve = MagicMock(  # type: ignore[method-assign]
                return_value=[
                    {
                        "id": "hash0001",
                        "text": "Unrelated table of codes.",
                        "metadata": {"source": "/raw/other.pdf", "page": 19},
                        "cosine": 0.4,
                    },
                    {
                        "id": "hash0002",
                        "text": "Contaminated surfaces shall be decontaminated.",
                        "metadata": {"source": "/raw/osha3186.pdf", "page": 10},
                        "cosine": 0.35,
                    },
                ]
            )
            fake_rr = MagicMock()
            fake_rr.score.return_value = [-9.0, 2.5]
            mill._reranker = fake_rr

            res = mill.query(
                "what info do we have about blood cleanup?",
                write_run=False,
            )

        self.assertEqual(res.effective_query, "blood cleanup")
        self.assertEqual(res.span_ids, ["hash0002"])
        self.assertEqual(res.spans[0]["source"], "osha3186.pdf")
        self.assertEqual(res.spans[0]["page"], 10)
        self.assertNotIn("text", res.spans[0])
        self.assertEqual(res.trace, ["search", "filter", "rerank"])
        self.assertEqual(res.run["outcome"], "ready")

    def test_opt_in_rewrite_runs_when_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp), llm_stages=("rewrite",)))

            def fake_retrieve(q, k=None):
                if "lockout" in q.lower():
                    return [
                        {
                            "id": "loto0001",
                            "text": "Lockout/tagout isolates hazardous energy.",
                            "metadata": {"source": "/raw/osha3120.pdf", "page": 7},
                            "cosine": 0.7,
                        }
                    ]
                return []

            mill.retrieve = fake_retrieve  # type: ignore[method-assign]
            fake_rr = MagicMock()
            fake_rr.score.return_value = [5.0]
            mill._reranker = fake_rr
            mill._llm = object()
            mill._chat_probed = True

            with patch(
                "mill.pipeline.complete_result",
                return_value=CompletionResult(
                    content='{"next_query":"lockout tagout"}',
                    reasoning="",
                    finish_reason="stop",
                    prompt_tokens=50,
                    completion_tokens=12,
                ),
            ):
                res = mill.query("what is loto?", write_run=False)

        self.assertEqual(res.span_ids, ["loto0001"])
        self.assertEqual(res.effective_query, "lockout tagout")
        self.assertIn("rewrite", res.trace)
        self.assertEqual(res.run["prompt_tokens"], [50])

    def test_parse_llm_stages_and_save_env(self):
        self.assertEqual(parse_llm_stages(""), ())
        self.assertEqual(parse_llm_stages("none"), ())
        self.assertEqual(parse_llm_stages("rewrite, assess, bogus"), ("rewrite", "assess"))
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("# comment\nTOP_K=10\nMIN_COSINE=0.2\n", encoding="utf-8")
            save_env_values({"MIN_COSINE": "0.3", "MILL_LLM_STAGES": "rewrite"}, dotenv_path=env_path)
            text = env_path.read_text(encoding="utf-8")
            self.assertIn("# comment", text)
            self.assertIn("TOP_K=10", text)
            self.assertIn("MIN_COSINE=0.3", text)
            self.assertIn("MILL_LLM_STAGES=rewrite", text)

    def test_lexical_bm25_and_search_query_wrapper(self):
        from grain.lexical import LexicalIndex
        from mill.evidence import EvidenceStore, filter_candidates, search_query

        self.assertEqual(
            search_query("what info do we have about blood cleanup?", "qa"),
            "blood cleanup",
        )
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

        store = EvidenceStore()
        ids = store.add_hits(
            [
                {
                    "id": "weak",
                    "text": "Unrelated boilerplate.",
                    "metadata": {"source": "doc.pdf", "page": 1},
                    "cosine": 0.1,
                }
            ]
        )
        self.assertEqual(filter_candidates(ids, store, "torque spec", min_score=0.2), [])


if __name__ == "__main__":
    unittest.main()
