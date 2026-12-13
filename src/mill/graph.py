"""Evidence-first turn: search → filter → pack → judge → assess → …

Python runs retrieval and the procedural filter. The judge and assessor
return JSON over evidence IDs. Quotes come only from resolve_span.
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
    format_preview,
    hits_for_ids,
    references_for,
    search_query,
)
from mill.llm import content_only
from mill.prompts import ASSESS_SYSTEM, JUDGE_SYSTEM
from mill.runs import citations_from_contexts, new_run_id, stamp_for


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


def parse_judge(text: str, finish_reason: str | None, offered: list[str]) -> list[str]:
    """Return offered IDs the judge marked keep=true, in offered order."""
    if finish_reason == "length" or not text.strip():
        return []
    raw = _extract_json(text)
    if raw is None:
        return []
    items = raw.get("items")
    if not isinstance(items, list):
        return []
    offered_set = set(offered)
    keep: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        sid = item.get("id")
        if not isinstance(sid, str) or sid not in offered_set:
            continue
        if item.get("keep") is True:
            keep.add(sid)
    return [sid for sid in offered if sid in keep]


def parse_decision(text: str, finish_reason: str | None, offered: list[str]) -> dict:
    """Validate assessor output. Unknown IDs and bad shapes become invalid."""
    if finish_reason == "length" or not text.strip():
        return {
            "decision": "invalid",
            "kept": [],
            "gap": "",
            "next_query": "",
            "clarification": "",
        }
    raw = _extract_json(text)
    if raw is None:
        return {
            "decision": "invalid",
            "kept": [],
            "gap": "",
            "next_query": "",
            "clarification": "",
        }
    decision = raw.get("decision")
    if decision not in {"ready", "need_evidence", "need_user_input"}:
        decision = "invalid"
    offered_set = set(offered)
    kept_raw = raw.get("kept") or []
    if not isinstance(kept_raw, list):
        kept_raw = []
    kept = [sid for sid in kept_raw if isinstance(sid, str) and sid in offered_set]
    if any(isinstance(sid, str) and sid not in offered_set for sid in kept_raw):
        return {
            "decision": "invalid",
            "kept": [],
            "gap": "",
            "next_query": "",
            "clarification": "",
        }
    gap = str(raw.get("gap") or "").strip()
    next_query = str(raw.get("next_query") or "").strip()
    clarification = str(raw.get("clarification") or "").strip()
    if decision == "need_evidence" and (not gap or not next_query):
        decision = "invalid"
    if decision == "need_user_input" and not clarification:
        decision = "invalid"
    return {
        "decision": decision,
        "kept": kept,
        "gap": gap if decision == "need_evidence" else "",
        "next_query": next_query if decision == "need_evidence" else "",
        "clarification": clarification if decision == "need_user_input" else "",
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


def build_core(
    search: Callable,
    filter_node: Callable,
    pack_node: Callable,
    judge: Callable,
    assess: Callable,
    retry: Callable,
    clarify: Callable,
    render: Callable,
):
    g = StateGraph(Turn)
    for name, fn in [
        ("search", search),
        ("filter", filter_node),
        ("pack", pack_node),
        ("judge", judge),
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
        lambda s: "pack" if s.get("candidates") else "render",
        {"pack": "pack", "render": "render"},
    )
    g.add_conditional_edges(
        "pack",
        lambda s: "judge" if s.get("offered") else "render",
        {"judge": "judge", "render": "render"},
    )
    g.add_conditional_edges(
        "judge",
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


def run_turn(
    settings: Settings,
    question: str,
    on_status: Callable[[str], None] | None = None,
    *,
    mill: object | None = None,
    retrieve_fn: Callable[[Settings, str], list[dict]] | None = None,
    judge_fn: Callable[[str, str], tuple[str, str | None]] | None = None,
    assess_fn: Callable[[str, str], tuple[str, str | None]] | None = None,
    profile: ContextProfile | None = None,
    client: object | None = None,
):
    """Run one grounded turn. Test doubles replace retrieve/judge/assess.

    Pass a warmed `mill` (or explicit `client` / `profile`) so embeddings, index,
    and the OpenAI session are reused across calls.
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

    def filter_node(state: Turn) -> dict:
        query = (state.get("query") or state["question"]).strip()
        raw = list(state.get("candidates") or [])
        kept = filter_candidates(raw, store, query)
        status(f"Filtered to {len(kept)} passages.")
        return {
            "candidates": kept,
            "offered": [],
            "trace": push_trace(state, "filter"),
        }

    def pack_node(state: Turn) -> dict:
        intent = state.get("intent") or "qa"
        question_text = state["question"]
        gap = state.get("gap") or ""
        candidates = list(state.get("candidates") or [])

        def make_messages(ids: list[str]) -> list[dict[str, str]]:
            preview = format_preview(store, ids) if ids else "(no passages)"
            user = (
                f"Question: {question_text}\n"
                f"Intent: {intent}\n"
                f"Current gap: {gap or '(none)'}\n\n"
                f"Offered evidence:\n{preview}\n\n"
                "Return the JSON judge object now."
            )
            return [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user},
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

    def judge_node(state: Turn) -> dict:
        offered = list(state.get("offered") or [])
        trace = push_trace(state, "judge")
        if not offered:
            return {"offered": [], "trace": trace}
        status("Judging passages…")
        intent = state.get("intent") or "qa"
        gap = state.get("gap") or ""
        preview = format_preview(store, offered)
        user = (
            f"Question: {state['question']}\n"
            f"Intent: {intent}\n"
            f"Current gap: {gap or '(none)'}\n\n"
            f"Offered evidence:\n{preview}\n\n"
            "Return the JSON judge object now."
        )
        if judge_fn is not None:
            text, finish = judge_fn(JUDGE_SYSTEM, user)
        elif assess_fn is not None:
            # Unit tests that only stub assess: keep everything filter already allowed.
            return {"offered": offered, "trace": trace}
        else:
            text, finish = content_only(
                settings, JUDGE_SYSTEM, user, client=llm_client
            )
        kept = parse_judge(text, finish, offered)
        if not kept:
            # Over-reject or bad JSON: keep the procedural pack so assess still runs.
            status("Judge kept 0; using filtered pack.")
            return {"offered": offered, "trace": trace}
        status(f"Judge kept {len(kept)} passages.")
        return {"offered": kept, "trace": trace}

    def assess_node(state: Turn) -> dict:
        offered = list(state.get("offered") or [])
        trace = push_trace(state, "assess")
        path = list(state.get("decision_path") or [])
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
                }
            )
            return {**decision, "trace": trace, "decision_path": path}
        status("Selecting evidence…")
        intent = state.get("intent") or "qa"
        gap = state.get("gap") or ""
        offered_block = format_offered(store, offered)
        user = (
            f"Question: {state['question']}\n"
            f"Intent: {intent}\n"
            f"Current gap: {gap or '(none)'}\n\n"
            f"Offered evidence:\n{offered_block}\n\n"
            "Return the JSON decision object now."
        )
        if assess_fn is not None:
            text, finish = assess_fn(ASSESS_SYSTEM, user)
        else:
            text, finish = content_only(
                settings, ASSESS_SYSTEM, user, client=llm_client
            )
        parsed = parse_decision(text, finish, offered)
        kept = merge_kept(list(state.get("kept") or []), list(parsed["kept"]))
        path.append(
            {
                "decision": parsed["decision"],
                "gap": parsed["gap"],
                "next_query": parsed["next_query"],
            }
        )
        return {
            "decision": parsed["decision"],
            "kept": kept,
            "gap": parsed["gap"] or state.get("gap") or "",
            "next_query": parsed["next_query"],
            "clarification": parsed["clarification"],
            "trace": trace,
            "decision_path": path,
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
        if not kept and not state.get("offered") and store.spans:
            # No profile / empty filter: fall back to procedural top hits only.
            query = (state.get("query") or state["question"]).strip()
            kept = filter_candidates(list(store.spans.keys()), store, query, limit=settings.top_k)
            return {
                "answer": render_answer(state["question"], intent, store, kept, gap),
                "kept": kept,
                "trace": trace,
            }
        return {
            "answer": render_answer(state["question"], intent, store, kept, gap),
            "trace": trace,
        }

    graph = build_core(
        search_node,
        filter_node,
        pack_node,
        judge_node,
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
        "prompt_tokens": [],
        "completion_tokens": [],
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
