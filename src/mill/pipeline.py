"""Pure Mill query pipeline: grain → ranked, viable SpanRefs.

Default path uses zero chat LLM:
  normalize query → hybrid retrieve (vector + BM25 + exact) → filter → cross-encoder rerank → SpanRefs + Run exhaust.

Optional LLM stages (configured via `MILL_LLM_STAGES=rewrite,assess`):
  - `rewrite`: when 0 passages survive, expand acronyms/shorthand and retry once.
  - `assess`: applicability filter/selector over full packed chunks (returns IDs only, never prose chat).
"""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from grain.hygiene import diversify_ids_by_source
from grain.spans import durable_ids_for, source_name, to_span_ref
from mill.budget import count_messages, pack
from mill.evidence import EvidenceStore, filter_candidates, format_offered, search_query
from mill.llm import complete_result
from mill.progress import ProgressFn, StatusFn, notify
from mill.prompts import ASSESS_SYSTEM, REWRITE_SYSTEM
from mill.runs import (
    append_run,
    citations_from_contexts,
    new_run_id,
    redact_error,
    run_logging_enabled,
    stamp_for,
)

if TYPE_CHECKING:
    from mill.config import Settings
    from mill.runtime import Mill

REWRITE_JSON_SCHEMA = {
    "type": "object",
    "properties": {"next_query": {"type": "string"}},
    "required": ["next_query"],
    "additionalProperties": False,
}


def _assess_schema(offered: list[str]) -> dict[str, Any]:
    id_item: dict[str, Any] = {"type": "string"}
    if offered:
        id_item["enum"] = list(offered)
    return {
        "type": "object",
        "properties": {
            "decision": {
                "type": "string",
                "enum": ["ready", "need_evidence", "need_user_input"],
            },
            "kept": {"type": "array", "items": id_item},
            "gap": {"type": "string"},
            "next_query": {"type": "string"},
            "clarification": {"type": "string"},
        },
        "required": ["decision", "kept", "gap", "next_query", "clarification"],
        "additionalProperties": False,
    }


def _extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        val = json.loads(text)
        return val if isinstance(val, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        val = json.loads(match.group(0))
        return val if isinstance(val, dict) else None
    except json.JSONDecodeError:
        return None


def _norm(q: str) -> str:
    return " ".join(q.casefold().split())


@dataclass
class QueryResult:
    """Output of milling a query: ranked viable spans + run exhaust."""

    query: str
    effective_query: str
    spans: list[dict[str, Any]]
    span_ids: list[str]
    trace: list[str] = field(default_factory=list)
    run: dict[str, Any] | None = field(default=None, repr=False)
    logged: bool = True  # False when `run` was not persisted
    corpus_id: str = ""
    stamp: dict[str, Any] | None = None


class QueryError(RuntimeError):
    """Query failed after Mill wrote, or prepared, an error Run."""

    def __init__(self, message: str, run: dict[str, Any] | None = None):
        super().__init__(message)
        self.run = run


def _require_positive_count(name: str, value: int | None) -> None:
    if value is not None and int(value) < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


def _resolved_k(settings, k: int | None) -> int:
    return settings.top_k if k is None else int(k)


def _retrieve_k(settings, *, k: int | None, max_results: int) -> int:
    return max(_resolved_k(settings, k), max_results)


def _candidate_limit(settings, *, k: int | None, max_results: int) -> int:
    retrieve_k = _retrieve_k(settings, k=k, max_results=max_results)
    if settings.reranker_model:
        return max(retrieve_k, settings.rerank_pool_min)
    return max_results


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True
    if name in params:
        return True
    return any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())


def _call_retrieve(mill, query: str, *, k: int, min_cosine: float, truncated: list[str]):
    kwargs: dict[str, Any] = {"k": k, "min_cosine": min_cosine}
    if _accepts_kwarg(mill.retrieve, "truncated"):
        kwargs["truncated"] = truncated
    return mill.retrieve(query, **kwargs)


def _query_settings(settings, *, k: int | None, max_results: int) -> dict[str, Any]:
    return {
        "top_k": _resolved_k(settings, k),
        "min_cosine": settings.min_cosine,
        "filter_min_score": settings.filter_min_score,
        "max_per_source": settings.retrieve_max_per_source,
        "top_n": max_results,
        "reranker_min_score": settings.reranker_min_score,
        "filter_overlap_weight": settings.filter_overlap_weight,
        "role_penalty_table": settings.role_penalty_table,
        "role_penalty_noise": settings.role_penalty_noise,
        "rerank_pool_min": settings.rerank_pool_min,
        "filter_precap_mult": settings.filter_precap_mult,
    }


def run_query(
    mill: Mill,
    query: str,
    *,
    k: int | None = None,
    top_n: int | None = None,
    include_text: bool = False,
    llm_stages: tuple[str, ...] | None = None,
    write_run: bool = True,
    on_status: StatusFn | None = None,
    on_progress: ProgressFn | None = None,
    settings: Settings | None = None,
) -> QueryResult:
    """Retrieve, filter, rerank, and optionally run opt-in LLM stages."""

    settings = mill.settings if settings is None else settings
    stages = settings.llm_stages if llm_stages is None else llm_stages
    use_rewrite = "rewrite" in stages
    use_assess = "assess" in stages
    query_step = {"n": 0, "total": 5 + (6 if use_rewrite else 0) + (1 if use_assess else 0)}

    def status(text: str) -> None:
        query_step["n"] = min(query_step["total"], query_step["n"] + 1)
        notify(
            on_status,
            on_progress,
            current=query_step["n"],
            total=query_step["total"],
            message=text,
            stage="Query",
        )
    _require_positive_count("k", k)
    _require_positive_count("top_n", top_n)
    max_results = top_n if top_n is not None else settings.reranker_top_n
    recall_k = _retrieve_k(settings, k=k, max_results=max_results)
    base_limit = _candidate_limit(settings, k=k, max_results=max_results)

    trace: list[str] = []
    queries_run: list[str] = []
    retrievals: list[dict[str, Any]] = []
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []

    write_run = write_run and run_logging_enabled(mill.settings)
    run_id = new_run_id()
    written = False
    effective = query
    try:
        store = EvidenceStore()
        effective = search_query(query, "qa")

        def _search_filter_rerank(q: str) -> list[str]:
            status(f"Searching: {q}")
            trace.append("search")
            queries_run.append(q)
            truncated: list[str] = []
            hits = _call_retrieve(
                mill, q, k=recall_k, min_cosine=settings.min_cosine, truncated=truncated
            )
            new_ids = store.add_hits(hits)
            hit_ids = durable_ids_for(store, new_ids)
            candidates = []
            for hit in hits:
                meta = hit.get("metadata") or {}
                candidates.append({
                    "id": str(hit["id"]),
                    "source": source_name(meta.get("source") or hit.get("source") or "?"),
                    "page": meta.get("page", hit.get("page")),
                })
            attempt: dict[str, Any] = {
                "query": q,
                "hit_ids": hit_ids,
                "distances": [store.chunks[cid].get("distance") for cid in hit_ids],
                "candidates": candidates,
                "filter_survivors": [],
                "rerank_scores": None,
                "selected": [],
                "truncated": truncated,
            }
            retrievals.append(attempt)
            status(f"Found {len(hits)} passages.")
            if not new_ids:
                return []

            trace.append("filter")
            # Over-fetch before per-source cap so high-scoring needle hits survive.
            pre_cap = max(base_limit * settings.filter_precap_mult, base_limit)
            attempt["filter_limit"] = pre_cap
            attempt["candidate_limit"] = base_limit
            filtered = filter_candidates(
                new_ids,
                store,
                q,
                limit=pre_cap,
                min_score=settings.filter_min_score,
                overlap_weight=settings.filter_overlap_weight,
                table_penalty=settings.role_penalty_table,
                noise_penalty=settings.role_penalty_noise,
                truncated=truncated,
                hygiene=getattr(mill, "hygiene", None),
            )
            status(f"Filtered to {len(filtered)} passages.")
            if not filtered:
                return []

            def _source_for(sid: str) -> str:
                hit = store.chunks[store.spans[sid].chunk_id]
                return str((hit.get("metadata") or {}).get("source") or "")

            diversified = diversify_ids_by_source(
                filtered,
                _source_for,
                max_per_source=settings.retrieve_max_per_source,
            )
            if len(diversified) < len(filtered):
                truncated.append("per_source")
            filtered = diversified[:base_limit]
            if len(diversified) > base_limit:
                truncated.append("candidate_limit" if settings.reranker_model else "top_n")
            attempt["filter_survivors"] = durable_ids_for(store, filtered)
            if not filtered:
                return []

            rr = mill.reranker
            if rr is None:
                kept = filtered[:max_results]
                if len(filtered) > max_results:
                    truncated.append("top_n")
                attempt["selected"] = durable_ids_for(store, kept)
                return kept

            trace.append("rerank")
            status("Reranking passages…")
            texts = [store.chunks[store.spans[sid].chunk_id]["text"] for sid in filtered]
            scores = rr.score(q, texts)
            for sid, sc in zip(filtered, scores):
                store.chunks[store.spans[sid].chunk_id]["rerank_score"] = sc
            attempt["rerank_scores"] = {
                store.spans[sid].chunk_id: float(sc) for sid, sc in zip(filtered, scores)
            }
            ranked = sorted(zip(scores, filtered), key=lambda item: item[0], reverse=True)
            viable = [sid for sc, sid in ranked if sc >= settings.reranker_min_score]
            kept = viable[:max_results]
            if len(viable) > max_results:
                truncated.append("top_n")
            attempt["selected"] = durable_ids_for(store, kept)
            status(f"Reranked to {len(kept)} passages.")
            return kept

        selected = _search_filter_rerank(effective)

        if not selected and use_rewrite:
            trace.append("rewrite")
            status("Rewriting query (LLM)…")
            llm_client = mill.ensure_chat()
            user = (
                f"Question: {query}\n"
                f"Queries already tried: {', '.join(queries_run)}\n\n"
                "Return the JSON rewrite object now."
            )
            res = complete_result(
                mill.settings,
                REWRITE_SYSTEM,
                user,
                client=llm_client,
                json_schema=REWRITE_JSON_SCHEMA,
                schema_name="rewrite_query",
            )
            if res.prompt_tokens is not None:
                prompt_tokens.append(res.prompt_tokens)
            if res.completion_tokens is not None:
                completion_tokens.append(res.completion_tokens)
            raw = _extract_json(res.content) if res.finish_reason != "length" else None
            next_q = str((raw or {}).get("next_query") or "").strip()
            if next_q and _norm(next_q) not in {_norm(v) for v in queries_run}:
                effective = next_q
                selected = _search_filter_rerank(next_q)

        if selected and use_assess:
            trace.append("assess")
            status("Assessing applicability (LLM)…")
            llm_client = mill.ensure_chat()
            ctx = mill.profile
            offered = selected
            if ctx is not None:

                def _make_msgs(ids: list[str]) -> list[dict[str, str]]:
                    block = format_offered(store, ids) if ids else "(no passages)"
                    return [
                        {"role": "system", "content": ASSESS_SYSTEM},
                        {
                            "role": "user",
                            "content": (
                                f"Question: {query}\n"
                                f"Intent: qa\n"
                                f"Current gap: (none)\n\n"
                                f"Offered evidence:\n{block}\n\n"
                                "Return the JSON decision object now."
                            ),
                        },
                    ]

                try:
                    offered = pack(
                        selected, _make_msgs, count_messages, ctx.window, ctx.completion_reserve
                    )
                except ValueError:
                    offered = []
            if offered:
                block = format_offered(store, offered)
                user = (
                    f"Question: {query}\n"
                    f"Intent: qa\n"
                    f"Current gap: (none)\n\n"
                    f"Offered evidence:\n{block}\n\n"
                    "Return the JSON decision object now."
                )
                res = complete_result(
                    mill.settings,
                    ASSESS_SYSTEM,
                    user,
                    client=llm_client,
                    json_schema=_assess_schema(offered),
                    schema_name="assess_decision",
                )
                if res.prompt_tokens is not None:
                    prompt_tokens.append(res.prompt_tokens)
                if res.completion_tokens is not None:
                    completion_tokens.append(res.completion_tokens)
                raw = _extract_json(res.content) if res.finish_reason != "length" else None
                offered_set = set(offered)
                if raw and isinstance(raw.get("kept"), list):
                    selected = [
                        sid
                        for sid in raw["kept"]
                        if isinstance(sid, str) and sid in offered_set
                    ]
                else:
                    selected = []

        selected_hits = [store.chunks[store.spans[sid].chunk_id] for sid in selected]
        span_ids = [hit["id"] for hit in selected_hits]
        spans: list[dict[str, Any]] = []
        for hit in selected_hits:
            ref = to_span_ref(hit, include_text=include_text)
            if "rerank_score" in hit:
                ref["score"] = round(float(hit["rerank_score"]), 4)
            spans.append(ref)

        run: dict[str, Any] = {
            "id": run_id,
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": query,
            "effective_query": effective,
            "trace": trace,
            "queries_run": queries_run,
            "retrievals": retrievals,
            "kept": span_ids,
            "citations": citations_from_contexts(selected_hits),
            "outcome": "ready" if span_ids else "empty",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "retrieval_count": len(queries_run),
            "stamp": {
                **stamp_for(mill.settings),
                "llm_stages": list(stages),
                "llm_model": mill.settings.llm_model if stages else None,
            },
            "query_settings": _query_settings(settings, k=k, max_results=max_results),
            "label": None,
        }
        if write_run:
            append_run(run, settings=mill.settings)
            written = True

        corpus_id = ""
        try:
            corpus_id = str(getattr(mill.store, "corpus_id", "") or "")
        except Exception:
            corpus_id = ""
        return QueryResult(
            query=query,
            effective_query=effective,
            spans=spans,
            span_ids=span_ids,
            trace=trace,
            run=run,
            logged=written,
            corpus_id=corpus_id,
            stamp=dict(run.get("stamp") or {}),
        )
    except Exception as exc:
        error_run: dict[str, Any] = {
            "id": run_id,
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": query,
            "effective_query": effective,
            "trace": list(trace),
            "queries_run": list(queries_run),
            "retrievals": list(retrievals),
            "kept": [],
            "citations": [],
            "outcome": "error",
            "error": redact_error(str(exc) or type(exc).__name__, mill.settings),
            "prompt_tokens": list(prompt_tokens),
            "completion_tokens": list(completion_tokens),
            "retrieval_count": len(queries_run),
            "stamp": {
                **stamp_for(mill.settings),
                "llm_stages": list(stages),
                "llm_model": mill.settings.llm_model if stages else None,
            },
            "query_settings": _query_settings(settings, k=k, max_results=max_results),
            "label": None,
        }
        saved = None
        rejected = False
        try:
            from grain.store.corpus import CorpusError

            rejected = isinstance(exc, CorpusError)
        except Exception:
            rejected = False
        if write_run and not written and not rejected:
            try:
                append_run(error_run, settings=mill.settings)
                saved = error_run
            except Exception:
                saved = None
        raise QueryError(str(exc) or type(exc).__name__, run=saved) from exc
