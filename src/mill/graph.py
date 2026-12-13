"""Evidence-first turn: search → filter → pack → assess → …

Python runs retrieval, ranking, and token-budget packing. A single assessor
call evaluates the full offered passages and returns JSON over evidence IDs.
Quotes come only from resolve_span.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from mill.budget import ContextProfile, context_profile_for, count_messages, pack
from mill.config import Settings
from mill.evidence import (
    EvidenceStore,
    cited_bullet,
    detect_intent,
    filter_candidates,
    format_offered,
    hits_for_ids,
    references_for,
    search_query,
)
from mill.llm import complete_result
from mill.prompts import ASSESS_SYSTEM, REWRITE_SYSTEM
from mill.runs import citations_from_contexts, new_run_id, stamp_for


REWRITE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "next_query": {"type": "string"},
    },
    "required": ["next_query"],
    "additionalProperties": False,
}


def assess_json_schema(offered: list[str]) -> dict:
    """Strict JSON schema constraining decision and kept IDs to offered handles."""
    id_item: dict = {"type": "string"}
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


class Turn(TypedDict, total=False):
    question: str
    intent: Literal["qa", "jsa", "procedure", "review", "weather"]
    query: str
    queries_run: list[str]
    candidates: list[str]
    offered: list[str]
    kept: list[str]
    gap: str
    next_query: str
    decision: Literal["ready", "need_evidence", "need_user_input", "invalid"]
    clarification: str
    answer: str
    trace: list[str]
    retrievals: list[dict]
    decision_path: list[dict]
    prompt_tokens: list[int]
    completion_tokens: list[int]


def norm(q: str) -> str:
    return " ".join(q.casefold().split())


def push_trace(state: Turn, name: str) -> list[str]:
    return list(state.get("trace") or []) + [name]


def derive_outcome(final: Turn) -> str:
    decision = final.get("decision")
    if decision == "need_user_input":
        return "clarify"
    kept = list(final.get("kept") or [])
    if decision in {"need_evidence", "invalid"}:
        return "partial" if kept else "refuse"
    if not kept:
        return "refuse"
    return "ready"


def after_assess(s: Turn) -> str:
    if s.get("decision") == "need_user_input":
        return "clarify"
    q = norm(s.get("next_query") or "")
    tried = s.get("queries_run") or []
    if (
        s.get("decision") == "need_evidence"
        and q
        and (s.get("gap") or "").strip()
        and len(tried) < 2
        and q not in {norm(v) for v in tried}
    ):
        return "retry"
    return "render"


def _extract_json(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    if "<|tool_call" in text or "find_pattern" in text:
        return None
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def parse_decision(text: str, finish_reason: str | None, offered: list[str]) -> dict:
    """Validate assessor output. Unknown IDs and bad shapes become invalid with error."""
    def _invalid(reason: str) -> dict:
        return {
            "decision": "invalid",
            "kept": [],
            "gap": "",
            "next_query": "",
            "clarification": "",
            "error": reason,
        }

    if finish_reason == "length":
        return _invalid("truncated_length")
    if not text.strip():
        return _invalid("empty_content")
    raw = _extract_json(text)
    if raw is None:
        return _invalid("invalid_json")
    decision = raw.get("decision")
    if decision not in {"ready", "need_evidence", "need_user_input"}:
        return _invalid(f"bad_decision:{decision!r}")
    offered_set = set(offered)
    kept_raw = raw.get("kept") or []
    if not isinstance(kept_raw, list):
        return _invalid("kept_not_list")
    bad_ids = [sid for sid in kept_raw if isinstance(sid, str) and sid not in offered_set]
    if bad_ids:
        return _invalid(f"unknown_id:{','.join(bad_ids[:4])}")
    kept = [sid for sid in kept_raw if isinstance(sid, str) and sid in offered_set]
    gap = str(raw.get("gap") or "").strip()
    next_query = str(raw.get("next_query") or "").strip()
    clarification = str(raw.get("clarification") or "").strip()
    if decision == "need_evidence" and (not gap or not next_query):
        return _invalid("missing_gap_or_next_query")
    if decision == "need_user_input" and not clarification:
        return _invalid("missing_clarification")
    return {
        "decision": decision,
        "kept": kept,
        "gap": gap if decision == "need_evidence" else "",
        "next_query": next_query if decision == "need_evidence" else "",
        "clarification": clarification if decision == "need_user_input" else "",
        "error": "",
    }


def merge_kept(earlier: list[str], selected: list[str]) -> list[str]:
    out = list(earlier)
    for sid in selected:
        if sid not in out:
            out.append(sid)
    return out


def render_answer(question: str, intent: str, store: EvidenceStore, kept: list[str], gap: str) -> str:
    if not kept:
        missing = gap.strip() or "enough supporting passages"
        return (
            f"I don't know from the retrieved passages. "
            f"Missing: {missing}."
        )
    refs = references_for(store, kept)
    if intent == "jsa":
        task = search_query(question, "jsa")
        lines = [f"Task: {task}", "Hazards and controls from the passages:"]
        for sid in kept:
            lines.append(cited_bullet(sid, store))
        if gap.strip():
            lines.append(f"Not in the documents: {gap.strip()}")
        return "\n".join(lines) + refs
    lines = [cited_bullet(sid, store) for sid in kept]
    body = "\n".join(lines)
    if gap.strip():
        body += f"\n\nNot in the documents: {gap.strip()}"
    return body + refs


def after_rewrite(s: Turn) -> str:
    q = norm(s.get("next_query") or "")
    tried = s.get("queries_run") or []
    if q and len(tried) < 2 and q not in {norm(v) for v in tried}:
        return "retry"
    return "render"


def build_core(
    search: Callable,
    filter_node: Callable,
    rerank_node: Callable,
    rewrite_node: Callable,
    pack_node: Callable,
    assess: Callable,
    retry: Callable,
    clarify: Callable,
    render: Callable,
):
    g = StateGraph(Turn)
    for name, fn in [
        ("search", search),
        ("filter", filter_node),
        ("rerank", rerank_node),
        ("rewrite", rewrite_node),
        ("pack", pack_node),
        ("assess", assess),
        ("retry", retry),
        ("clarify", clarify),
        ("render", render),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "search")
    g.add_edge("search", "filter")
    g.add_conditional_edges(
        "filter",
        lambda s: (
            "rerank"
            if s.get("candidates")
            else ("rewrite" if len(s.get("queries_run") or []) < 2 else "render")
        ),
        {"rerank": "rerank", "rewrite": "rewrite", "render": "render"},
    )
    g.add_conditional_edges(
        "rerank",
        lambda s: (
            "pack"
            if s.get("candidates")
            else ("rewrite" if len(s.get("queries_run") or []) < 2 else "render")
        ),
        {"pack": "pack", "rewrite": "rewrite", "render": "render"},
    )
    g.add_conditional_edges(
        "rewrite",
        after_rewrite,
        {"retry": "retry", "render": "render"},
    )
    g.add_conditional_edges(
        "pack",
        lambda s: "assess" if s.get("offered") else "render",
        {"assess": "assess", "render": "render"},
    )
    g.add_conditional_edges(
        "assess",
        after_assess,
        {n: n for n in ("retry", "clarify", "render")},
    )
    g.add_edge("retry", "search")
    g.add_edge("clarify", END)
    g.add_edge("render", END)
    return g.compile()


def _assess_user_prompt(
    question_text: str,
    intent: str,
    gap: str,
    store: EvidenceStore,
    ids: list[str],
) -> str:
    offered_block = format_offered(store, ids) if ids else "(no passages)"
    return (
        f"Question: {question_text}\n"
        f"Intent: {intent}\n"
        f"Current gap: {gap or '(none)'}\n\n"
        f"Offered evidence:\n{offered_block}\n\n"
        "Return the JSON decision object now."
    )


def run_turn(
    settings: Settings,
    question: str,
    on_status: Callable[[str], None] | None = None,
    *,
    mill: object | None = None,
    retrieve_fn: Callable[[Settings, str], list[dict]] | None = None,
    rerank_fn: Callable[[str, list[str]], list[float]] | None = None,
    rewrite_fn: Callable[[str, str], tuple[str, str | None]] | None = None,
    assess_fn: Callable[[str, str], tuple[str, str | None]] | None = None,
    profile: ContextProfile | None = None,
    client: object | None = None,
):
    """Run one grounded turn. Test doubles replace retrieve/rerank/rewrite/assess.

    Pass a warmed `mill` (or explicit `client` / `profile`) so embeddings,
    reranker, index, and the OpenAI session are reused across calls.
    """
    from grain.retrieve import retrieve
    from mill.ask import Answer

    runtime = mill
    if runtime is not None:
        settings = runtime.settings  # type: ignore[attr-defined]

    def status(text: str) -> None:
        if on_status is not None:
            on_status(text)

    store = EvidenceStore()
    llm_client = client
    if runtime is not None and llm_client is None:
        llm_client = runtime.llm  # type: ignore[attr-defined]

    if retrieve_fn is not None:
        do_retrieve = retrieve_fn
    elif runtime is not None:

        def do_retrieve(s: Settings, q: str) -> list[dict]:
            return retrieve(
                s,
                q,
                embeddings=runtime.embeddings,  # type: ignore[attr-defined]
                collection=runtime.collection,  # type: ignore[attr-defined]
                lexical=runtime.lexical,  # type: ignore[attr-defined]
            )
    else:
        do_retrieve = retrieve

    if profile is not None:
        ctx = profile
    elif runtime is not None:
        ctx = runtime.profile  # type: ignore[attr-defined]
    else:
        ctx = context_profile_for(settings)

    def search_node(state: Turn) -> dict:
        query = (state.get("query") or state["question"]).strip()
        status("Searching the corpus…")
        hits = do_retrieve(settings, query)
        new_ids = store.add_hits(hits)
        status(f"Found {len(hits)} passages.")
        tried = list(state.get("queries_run") or [])
        if query not in tried:
            tried.append(query)
        candidates = new_ids or list(store.spans.keys())
        retrievals = list(state.get("retrievals") or [])
        retrievals.append(
            {
                "query": query,
                "hit_ids": list(new_ids),
                "distances": [hit.get("distance") for hit in hits],
            }
        )
        return {
            "query": query,
            "queries_run": tried,
            "candidates": candidates,
            "offered": [],
            "gap": state.get("gap") or "",
            "next_query": "",
            "trace": push_trace(state, "search"),
            "retrievals": retrievals,
        }

    reranker_active = rerank_fn is not None or (
        bool(settings.reranker_model) and (runtime is not None or assess_fn is None)
    )

    def filter_node(state: Turn) -> dict:
        query = (state.get("query") or state["question"]).strip()
        raw = list(state.get("candidates") or [])
        limit = max(settings.top_k, 12) if reranker_active else 6
        kept = filter_candidates(raw, store, query, limit=limit)
        status(f"Filtered to {len(kept)} passages.")
        return {
            "candidates": kept,
            "offered": [],
            "trace": push_trace(state, "filter"),
        }

    def rerank_node(state: Turn) -> dict:
        candidates = list(state.get("candidates") or [])
        trace = push_trace(state, "rerank")
        if not candidates or not reranker_active:
            return {"candidates": candidates, "trace": trace}

        query = (state.get("query") or state["question"]).strip()
        texts = [store.chunks[store.spans[sid].chunk_id]["text"] for sid in candidates]
        status("Reranking passages…")
        if rerank_fn is not None:
            scores = rerank_fn(query, texts)
        elif runtime is not None:
            rr = runtime.reranker  # type: ignore[attr-defined]
            if rr is None:
                return {"candidates": candidates, "trace": trace}
            scores = rr.score(query, texts)
        else:
            from grain.rerank import LocalReranker

            scores = LocalReranker(settings).score(query, texts)

        ranked = sorted(
            zip(scores, candidates),
            key=lambda item: item[0],
            reverse=True,
        )
        kept = [
            sid
            for score, sid in ranked
            if score >= settings.reranker_min_score
        ][: settings.reranker_top_n]
        status(f"Reranked to {len(kept)} passages.")
        return {"candidates": kept, "trace": trace}

    rewrite_active = rewrite_fn is not None or (
        runtime is not None or assess_fn is None
    )

    def rewrite_node(state: Turn) -> dict:
        trace = push_trace(state, "rewrite")
        if not rewrite_active:
            return {"next_query": "", "trace": trace}
        tried = list(state.get("queries_run") or [])
        p_tokens = list(state.get("prompt_tokens") or [])
        c_tokens = list(state.get("completion_tokens") or [])
        status("Rewriting query…")
        user = (
            f"Question: {state['question']}\n"
            f"Queries already tried: {', '.join(tried) if tried else '(none)'}\n\n"
            "Return the JSON rewrite object now."
        )
        if rewrite_fn is not None:
            text, finish = rewrite_fn(REWRITE_SYSTEM, user)
            p_tok, c_tok = None, None
        else:
            res = complete_result(
                settings,
                REWRITE_SYSTEM,
                user,
                client=llm_client,
                json_schema=REWRITE_JSON_SCHEMA,
                schema_name="rewrite_query",
            )
            text, finish = res.content, res.finish_reason
            p_tok, c_tok = res.prompt_tokens, res.completion_tokens
        if p_tok is not None:
            p_tokens.append(p_tok)
        if c_tok is not None:
            c_tokens.append(c_tok)
        next_q = ""
        if finish != "length" and text.strip():
            raw = _extract_json(text)
            if raw and isinstance(raw.get("next_query"), str):
                next_q = raw["next_query"].strip()
        if next_q:
            status(f"Retrying with: {next_q}")
        return {
            "next_query": next_q,
            "trace": trace,
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
        }

    def pack_node(state: Turn) -> dict:
        intent = state.get("intent") or "qa"
        question_text = state["question"]
        gap = state.get("gap") or ""
        candidates = list(state.get("candidates") or [])

        def make_messages(ids: list[str]) -> list[dict[str, str]]:
            return [
                {"role": "system", "content": ASSESS_SYSTEM},
                {
                    "role": "user",
                    "content": _assess_user_prompt(
                        question_text, intent, gap, store, ids
                    ),
                },
            ]

        if ctx is None:
            return {"offered": [], "trace": push_trace(state, "pack")}
        try:
            offered = pack(
                candidates,
                make_messages,
                count_messages,
                ctx.window,
                ctx.completion_reserve,
            )
        except ValueError:
            return {"offered": [], "trace": push_trace(state, "pack")}
        return {"offered": offered, "trace": push_trace(state, "pack")}

    def assess_node(state: Turn) -> dict:
        offered = list(state.get("offered") or [])
        trace = push_trace(state, "assess")
        path = list(state.get("decision_path") or [])
        p_tokens = list(state.get("prompt_tokens") or [])
        c_tokens = list(state.get("completion_tokens") or [])
        if not offered:
            decision = {
                "decision": "invalid",
                "kept": list(state.get("kept") or []),
                "gap": state.get("gap") or "",
                "next_query": "",
                "clarification": "",
            }
            path.append(
                {
                    "decision": "invalid",
                    "gap": decision["gap"],
                    "next_query": "",
                    "error": "empty_offered",
                }
            )
            return {**decision, "trace": trace, "decision_path": path}
        status("Assessing evidence…")
        intent = state.get("intent") or "qa"
        gap = state.get("gap") or ""
        user = _assess_user_prompt(state["question"], intent, gap, store, offered)
        if assess_fn is not None:
            text, finish = assess_fn(ASSESS_SYSTEM, user)
            p_tok, c_tok = None, None
        else:
            res = complete_result(
                settings,
                ASSESS_SYSTEM,
                user,
                client=llm_client,
                json_schema=assess_json_schema(offered),
                schema_name="assess_decision",
            )
            text, finish = res.content, res.finish_reason
            p_tok, c_tok = res.prompt_tokens, res.completion_tokens
        if p_tok is not None:
            p_tokens.append(p_tok)
        if c_tok is not None:
            c_tokens.append(c_tok)
        parsed = parse_decision(text, finish, offered)
        kept = merge_kept(list(state.get("kept") or []), list(parsed["kept"]))
        entry: dict = {
            "decision": parsed["decision"],
            "gap": parsed["gap"],
            "next_query": parsed["next_query"],
            "finish_reason": finish,
        }
        if parsed.get("error"):
            entry["error"] = parsed["error"]
            entry["raw_preview"] = text[:240]
            status(f"Assess invalid ({parsed['error']}).")
        path.append(entry)
        return {
            "decision": parsed["decision"],
            "kept": kept,
            "gap": parsed["gap"] or state.get("gap") or "",
            "next_query": parsed["next_query"],
            "clarification": parsed["clarification"],
            "trace": trace,
            "decision_path": path,
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
        }

    def retry_node(state: Turn) -> dict:
        return {
            "query": (state.get("next_query") or "").strip(),
            "candidates": [],
            "offered": [],
            "decision": "ready",
            "next_query": "",
            "trace": push_trace(state, "retry"),
        }

    def clarify_node(state: Turn) -> dict:
        question_text = (state.get("clarification") or "").strip() or (
            "Which machine or location should I look up?"
        )
        return {
            "answer": question_text,
            "trace": push_trace(state, "clarify"),
        }

    def render_node(state: Turn) -> dict:
        status("Writing an answer…")
        intent = state.get("intent") or "qa"
        kept = list(state.get("kept") or [])
        gap = state.get("gap") or ""
        trace = push_trace(state, "render")
        return {
            "answer": render_answer(state["question"], intent, store, kept, gap),
            "trace": trace,
        }

    graph = build_core(
        search_node,
        filter_node,
        rerank_node,
        rewrite_node,
        pack_node,
        assess_node,
        retry_node,
        clarify_node,
        render_node,
    )
    intent = detect_intent(question)
    initial: Turn = {
        "question": question,
        "intent": intent,  # type: ignore[typeddict-item]
        "query": search_query(question, intent),
        "queries_run": [],
        "candidates": [],
        "offered": [],
        "kept": [],
        "gap": "",
        "next_query": "",
        "decision": "ready",
        "clarification": "",
        "answer": "",
        "trace": [],
        "retrievals": [],
        "decision_path": [],
        "prompt_tokens": [],
        "completion_tokens": [],
    }
    final = graph.invoke(initial)
    kept_short = list(final.get("kept") or [])
    offered_short = list(final.get("offered") or [])
    from grain.spans import durable_ids_for

    kept_ids = durable_ids_for(store, kept_short)
    offered_ids = durable_ids_for(store, offered_short)
    kept_hits = hits_for_ids(store, kept_short) if kept_short else []
    outcome = derive_outcome(final)
    run = {
        "id": new_run_id(),
        "ts": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "intent": intent,
        "eval_id": None,
        "trace": list(final.get("trace") or []),
        "queries_run": list(final.get("queries_run") or []),
        "retrievals": list(final.get("retrievals") or []),
        "offered": offered_ids,
        "kept": kept_ids,
        "decision_path": list(final.get("decision_path") or []),
        "answer": (final.get("answer") or "").rstrip(),
        "citations": citations_from_contexts(kept_hits),
        "outcome": outcome,
        "prompt_tokens": list(final.get("prompt_tokens") or []),
        "completion_tokens": list(final.get("completion_tokens") or []),
        "retrieval_count": len(final.get("queries_run") or []),
        "stamp": stamp_for(settings),
        "label": None,
    }
    return Answer(
        question=question,
        answer=run["answer"],
        contexts=[],  # slim by default; resolve kept_ids for full text
        outcome=outcome,
        kept_ids=kept_ids,
        run=run,
    )
