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
        lance_dir=tmp / "lance",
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
        self.assertNotIn("headings", res.spans[0])
        self.assertEqual(res.trace, ["search", "filter", "rerank"])
        self.assertEqual(res.run["outcome"], "ready")
        attempt = res.run["retrievals"][0]
        self.assertEqual(attempt["candidates"][1],
                         {"id": "hash0002", "source": "osha3186.pdf", "page": 10})
        self.assertEqual(attempt["filter_survivors"], ["hash0001", "hash0002"])
        self.assertEqual(attempt["rerank_scores"], {"hash0001": -9.0, "hash0002": 2.5})
        self.assertEqual(attempt["selected"], ["hash0002"])
        self.assertEqual(res.run["query_settings"]["reranker_min_score"], -4.0)

    def test_opt_in_rewrite_runs_when_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp), llm_stages=("rewrite",)))

            def fake_retrieve(q, k=None, min_cosine=None):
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
        self.assertEqual(res.run["retrievals"][0]["selected"], [])
        self.assertEqual(res.run["retrievals"][1]["selected"], ["loto0001"])
        self.assertEqual(res.run["stamp"]["llm_stages"], ["rewrite"])

    def test_no_reranker_logs_final_selection_and_effective_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp), reranker_model=None, llm_stages=("assess",)))
            mill.retrieve = MagicMock(return_value=[{
                "id": "hit1", "text": "Question evidence", "cosine": 0.8,
                "metadata": {"source": "/raw/manual.pdf", "page": 3},
            }])
            result = mill.query("Question", k=2, top_n=1, llm_stages=(), write_run=False)
        attempt = result.run["retrievals"][0]
        self.assertIsNone(attempt["rerank_scores"])
        self.assertEqual(attempt["selected"], ["hit1"])
        self.assertEqual(result.run["query_settings"]["top_k"], 2)
        self.assertEqual(result.run["query_settings"]["top_n"], 1)
        self.assertEqual(result.run["stamp"]["llm_stages"], [])

    def test_candidate_filter_uses_configured_score_and_logs_it(self):
        hits = [{
            "id": "candidate", "text": "Unrelated boilerplate.", "cosine": 0.4,
            "metadata": {"source": "/raw/manual.pdf", "page": 1},
        }]
        with tempfile.TemporaryDirectory() as tmp:
            for floor, outcome in ((0.2, "ready"), (0.6, "empty")):
                with self.subTest(floor=floor):
                    mill = Mill(_settings(Path(tmp), reranker_model=None, filter_min_score=floor))
                    mill.retrieve = MagicMock(return_value=hits)
                    result = mill.query("Torque spec", write_run=False)
                    self.assertEqual(result.run["outcome"], outcome)
                    self.assertEqual(result.run["query_settings"]["filter_min_score"], floor)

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

    def test_failed_query_writes_error_run(self):
        from mill.pipeline import QueryError

        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp)))
            mill.retrieve = MagicMock(side_effect=RuntimeError("embedder down"))
            written: list[dict] = []
            def _capture(record, *args, **kwargs):
                written.append(record)

            with (
                patch("mill.pipeline.append_run", side_effect=_capture),
                self.assertRaises(QueryError) as raised,
            ):
                mill.query("what is loto?")
            self.assertEqual(str(raised.exception), "embedder down")
            self.assertEqual(len(written), 1)
            run = written[0]
            self.assertEqual(run["outcome"], "error")
            self.assertEqual(run["error"], "embedder down")
            self.assertEqual(run["question"], "what is loto?")
            self.assertEqual(run["id"], raised.exception.run["id"])
            self.assertTrue(run["id"])

            with (
                patch("mill.pipeline.append_run") as append,
                self.assertRaises(QueryError),
            ):
                mill.query("what is loto?", write_run=False)
            append.assert_not_called()

    def test_query_log_writes_bound_corpus_and_stays_isolated(self):
        from dataclasses import replace

        from grain.store.corpus import corpus_runs_dir, init_corpus, resolve_corpus_id
        from mill.runs import audit_db_path, iter_runs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lance = root / "lance"
            left = replace(_settings(root / "left"), lance_dir=lance, collection_name="left")
            right = replace(_settings(root / "right"), lance_dir=lance, collection_name="right")
            for settings in (left, right):
                settings.raw_docs_dir.mkdir(parents=True)
                init_corpus(settings)
            mill = Mill(left)
            mill.retrieve = MagicMock(  # type: ignore[method-assign]
                return_value=[
                    {
                        "id": "hash0001",
                        "text": "Lockout tagout isolates energy.",
                        "metadata": {"source": "/raw/loto.pdf", "page": 1},
                        "cosine": 0.9,
                    }
                ]
            )
            fake_rr = MagicMock()
            fake_rr.score.return_value = [2.5]
            mill._reranker = fake_rr
            result = mill.query("what is loto?", write_run=True)
            left_runs = corpus_runs_dir(lance, resolve_corpus_id(left))
            right_runs = corpus_runs_dir(lance, resolve_corpus_id(right))
            self.assertEqual(audit_db_path(left), left_runs.parent / "audit.db")
            self.assertEqual([run["id"] for run in iter_runs(left)], [result.run["id"]])
            self.assertFalse(audit_db_path(right).exists())
            self.assertEqual(list(iter_runs(right)), [])
            self.assertFalse(left_runs.exists() and any(left_runs.glob("*.jsonl")))
            self.assertFalse(right_runs.exists() and any(right_runs.glob("*.jsonl")))
            self.assertFalse((root / "left" / "data" / "runs").exists())

    def test_search_query_wrapper_and_candidate_filter(self):
        from mill.evidence import EvidenceStore, filter_candidates, search_query

        self.assertEqual(
            search_query("what info do we have about blood cleanup?", "qa"),
            "blood cleanup",
        )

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

    def test_overlap_weight_and_role_penalties_change_filter_ranking(self):
        from mill.evidence import EvidenceStore, filter_candidates, filter_score

        store = EvidenceStore()
        ids = store.add_hits(
            [
                {
                    "id": "body",
                    "text": "Torque spec for the mixer housing.",
                    "metadata": {"source": "manual.pdf", "page": 1, "role": "body"},
                    "cosine": 0.4,
                },
                {
                    "id": "toc",
                    "text": "Torque spec contents listing.",
                    "metadata": {"source": "manual.pdf", "page": 2, "role": "toc"},
                    "cosine": 0.7,
                },
            ]
        )
        default_order = filter_candidates(ids, store, "torque spec", min_score=0.0)
        self.assertEqual(default_order[0], ids[0])
        low_overlap = filter_score(
            ids[0], store, "torque spec", overlap_weight=0.0
        )
        high_overlap = filter_score(
            ids[0], store, "torque spec", overlap_weight=2.0
        )
        self.assertGreater(high_overlap, low_overlap)
        no_noise = filter_candidates(
            ids, store, "torque spec", min_score=0.0, noise_penalty=1.0
        )
        self.assertEqual(no_noise[0], ids[1])

    def test_query_overrides_do_not_mutate_mill_settings(self):
        hits = [{
            "id": "candidate", "text": "Torque spec for the mixer.", "cosine": 0.4,
            "metadata": {"source": "/raw/manual.pdf", "page": 1, "role": "body"},
        }]
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp), reranker_model=None, filter_min_score=0.2))
            mill.retrieve = MagicMock(return_value=hits)
            original = mill.settings
            result = mill.query(
                "Torque spec",
                write_run=False,
                filter_min_score=0.9,
                overlap_weight=0.1,
                role_penalty_table=0.8,
                role_penalty_noise=0.1,
            )
            self.assertIs(mill.settings, original)
            self.assertEqual(result.run["outcome"], "empty")
            self.assertEqual(result.run["query_settings"]["filter_min_score"], 0.9)
            self.assertEqual(result.run["query_settings"]["filter_overlap_weight"], 0.1)
            self.assertEqual(result.run["query_settings"]["role_penalty_table"], 0.8)
            self.assertEqual(result.run["query_settings"]["role_penalty_noise"], 0.1)
            self.assertEqual(original.filter_min_score, 0.2)

    def test_rerank_recall_uses_requested_counts_first(self):
        hits = [{
            "id": "candidate", "text": "Torque spec for the mixer.", "cosine": 0.4,
            "metadata": {"source": "/raw/manual.pdf", "page": 1, "role": "body"},
        }]
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp), top_k=5, reranker_top_n=4))
            mill.retrieve = MagicMock(return_value=hits)
            mill._reranker = MagicMock()
            mill._reranker.score.return_value = [1.0]
            mill.query("Torque spec", top_n=20, write_run=False)
            self.assertEqual(mill.retrieve.call_args.kwargs["k"], 20)

            mill.retrieve.reset_mock()
            mill.query("Torque spec", k=3, write_run=False)
            self.assertEqual(mill.retrieve.call_args.kwargs["k"], 4)

            mill.retrieve.reset_mock()
            mill.query("Torque spec", write_run=False)
            self.assertEqual(mill.retrieve.call_args.kwargs["k"], 5)

    def test_no_reranker_keeps_requested_final_limit(self):
        hits = [
            {
                "id": f"hit{i}",
                "text": f"Torque spec passage {i}.",
                "cosine": 0.8,
                "metadata": {"source": f"/raw/manual{i}.pdf", "page": 1, "role": "body"},
            }
            for i in range(3)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp), reranker_model=None, retrieve_max_per_source=0))
            mill.retrieve = MagicMock(return_value=hits)
            result = mill.query("Torque spec", k=5, top_n=1, write_run=False)
        self.assertEqual(mill.retrieve.call_args.kwargs["k"], 5)
        self.assertEqual(result.span_ids, ["hit0"])
        self.assertIn("top_n", result.run["retrievals"][0]["truncated"])

    def test_no_reranker_large_top_n_raises_retrieve_k(self):
        hits = [{
            "id": "hit0", "text": "Torque spec passage.", "cosine": 0.8,
            "metadata": {"source": "/raw/manual.pdf", "page": 1, "role": "body"},
        }]
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp), reranker_model=None, top_k=5))
            mill.retrieve = MagicMock(return_value=hits)
            mill.query("Torque spec", top_n=20, write_run=False)
        self.assertEqual(mill.retrieve.call_args.kwargs["k"], 20)

    def test_legacy_retrieve_stub_without_truncated_still_queries(self):
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp), reranker_model=None))

            def fake_retrieve(q, k=None, min_cosine=None):
                return [{
                    "id": "hit0", "text": "Torque spec passage.", "cosine": 0.8,
                    "metadata": {"source": "/raw/manual.pdf", "page": 1, "role": "body"},
                }]

            mill.retrieve = fake_retrieve  # type: ignore[method-assign]
            result = mill.query("Torque spec", write_run=False)
        self.assertEqual(result.span_ids, ["hit0"])

    def test_budget_settings_and_truncation_causes(self):
        hits = [
            {
                "id": f"hit{i}",
                "text": f"Torque spec passage {i}.",
                "cosine": 0.9,
                "metadata": {
                    "source": "/raw/same.pdf" if i < 3 else f"/raw/other{i}.pdf",
                    "page": 1,
                    "role": "body",
                },
            }
            for i in range(6)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(
                _settings(
                    Path(tmp),
                    reranker_model=None,
                    retrieve_max_per_source=0,
                    filter_precap_mult=1,
                    top_k=5,
                )
            )
            mill.retrieve = MagicMock(return_value=hits)
            precap = mill.query("Torque spec", top_n=2, write_run=False)
            mill = Mill(
                _settings(
                    Path(tmp),
                    reranker_model=None,
                    retrieve_max_per_source=1,
                    filter_precap_mult=3,
                    top_k=5,
                )
            )
            mill.retrieve = MagicMock(return_value=hits)
            result = mill.query("Torque spec", top_n=2, write_run=False)
        self.assertIn("filter_precap", precap.run["retrievals"][0]["truncated"])
        self.assertEqual(precap.run["query_settings"]["filter_precap_mult"], 1)
        truncated = result.run["retrievals"][0]["truncated"]
        self.assertIn("per_source", truncated)

        ranked = [
            {
                "id": f"keep{i}",
                "text": f"Torque spec ranked {i}.",
                "cosine": 0.9,
                "metadata": {"source": f"/raw/r{i}.pdf", "page": 1, "role": "body"},
            }
            for i in range(5)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(
                _settings(
                    Path(tmp),
                    top_k=2,
                    reranker_top_n=1,
                    retrieve_max_per_source=0,
                    rerank_pool_min=4,
                )
            )
            mill.retrieve = MagicMock(return_value=ranked)
            mill._reranker = MagicMock()
            mill._reranker.score.return_value = [5.0, 4.0, 3.0, 2.0]
            result = mill.query("Torque spec", write_run=False)
        self.assertEqual(mill.retrieve.call_args.kwargs["k"], 2)
        self.assertEqual(result.run["retrievals"][0]["candidate_limit"], 4)
        self.assertIn("candidate_limit", result.run["retrievals"][0]["truncated"])
        self.assertIn("top_n", result.run["retrievals"][0]["truncated"])

        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(
                _settings(Path(tmp), top_k=2, reranker_top_n=1, retrieve_max_per_source=0)
            )
            mill.retrieve = MagicMock(return_value=ranked[:3])
            mill.ensure_reranker = MagicMock(return_value=None)  # type: ignore[method-assign]
            result = mill.query("Torque spec", write_run=False)
        self.assertEqual(result.run["retrievals"][0]["candidate_limit"], 12)
        self.assertIn("top_n", result.run["retrievals"][0]["truncated"])

    def test_filter_score_keeps_cosine_when_bm25_overlaps(self):
        from mill.evidence import EvidenceStore, filter_score

        store = EvidenceStore()
        ids = store.add_hits([{
            "id": "overlap",
            "text": "Torque spec for the mixer.",
            "cosine": 0.4,
            "bm25": 12.0,
            "metadata": {"source": "manual.pdf", "page": 1, "role": "body"},
        }])
        cosine_only = filter_score(ids[0], store, "torque spec", overlap_weight=0.0)
        self.assertAlmostEqual(cosine_only, 0.4)

    def test_query_override_logs_fractional_min_cosine(self):
        hits = [{
            "id": "candidate", "text": "Torque spec for the mixer.", "cosine": 0.4,
            "metadata": {"source": "/raw/manual.pdf", "page": 1, "role": "body"},
        }]
        with tempfile.TemporaryDirectory() as tmp:
            mill = Mill(_settings(Path(tmp), min_cosine=0, reranker_model=None))
            mill.retrieve = MagicMock(return_value=hits)
            result = mill.query("Torque spec", write_run=False, min_cosine=0.65)
            mill.retrieve.assert_called_once()
            self.assertEqual(mill.retrieve.call_args.kwargs["min_cosine"], 0.65)
            self.assertEqual(result.run["query_settings"]["min_cosine"], 0.65)
            self.assertEqual(mill.settings.min_cosine, 0)


class LlmEndpointTests(unittest.TestCase):
    def test_remote_url_rejected_before_client_call(self):
        from mill.config import EndpointPolicyError
        from mill.llm import complete, complete_result

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp), openai_base_url="http://10.0.0.5:8000/v1")
        client = MagicMock()
        for fn in (complete_result, complete):
            with self.subTest(fn=fn.__name__):
                with self.assertRaises(EndpointPolicyError):
                    fn(settings, "system", "user", client=client)
        client.chat.completions.create.assert_not_called()

    def test_reused_client_with_remote_base_url_is_rejected(self):
        import httpx2
        from openai import OpenAI

        from mill.config import EndpointPolicyError, llm_http_client
        from mill.llm import complete_result

        def handler(request):
            raise AssertionError(f"request sent to {request.url}")

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
        client = OpenAI(
            base_url="http://evil.example/v1",
            api_key="local",
            max_retries=0,
            http_client=llm_http_client(transport=httpx2.MockTransport(handler)),
        )
        with self.assertRaises(EndpointPolicyError):
            complete_result(settings, "system", "user", client=client)

    def test_sdk_client_does_not_follow_redirects(self):
        import httpx2
        from openai import APIStatusError, OpenAI

        from mill.config import llm_http_client
        from mill.llm import complete_result

        seen: list[str] = []

        def handler(request):
            seen.append(str(request.url))
            return httpx2.Response(
                307, headers={"Location": "http://evil.example/v1/chat/completions"}
            )

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
        client = OpenAI(
            base_url=settings.openai_base_url,
            api_key="local",
            max_retries=0,
            http_client=llm_http_client(transport=httpx2.MockTransport(handler)),
        )
        with self.assertRaises(APIStatusError):
            complete_result(settings, "system", "user", client=client)
        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0].startswith("http://127.0.0.1:9/v1/"))


if __name__ == "__main__":
    unittest.main()
