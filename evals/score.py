"""LLM-free baseline scoring for evals/questions.jsonl.

Mill returns SpanRefs. Grounded items pass when any kept citation
source contains `expected_source_substr`. Refuse items pass when the query
returns no viable spans (`outcome=empty`).
"""

from __future__ import annotations

from typing import Any


def is_refuse_item(item: dict[str, Any]) -> bool:
    """True for out-of-corpus items. Chat-era `don't know` maps to empty."""
    if str(item.get("expected_outcome") or "").strip().lower() == "empty":
        return True
    contains = str(item.get("expected_contains") or "").strip().lower()
    return contains in {"don't know", "do not know", "unknown"}


def _sources(result: dict[str, Any]) -> list[str]:
    spans = result.get("spans") or []
    out: list[str] = []
    for span in spans:
        if isinstance(span, dict):
            src = str(span.get("source") or "")
            if src:
                out.append(src)
    if out:
        return out
    for cite in result.get("citations") or []:
        if isinstance(cite, dict):
            src = str(cite.get("source") or "")
            if src:
                out.append(src)
    return out


def _outcome(result: dict[str, Any], sources: list[str]) -> str:
    raw = str(result.get("outcome") or "").strip().lower()
    if raw in {"ready", "empty", "error"}:
        return raw
    return "ready" if sources else "empty"


def score_item(item: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Score one eval question against a QueryResult / Run-shaped dict."""
    sources = _sources(result)
    outcome = _outcome(result, sources)
    qid = str(item.get("id") or "")

    if outcome == "error":
        return {
            "id": qid,
            "kind": "refuse" if is_refuse_item(item) else "grounded",
            "passed": False,
            "outcome": outcome,
            "sources": sources,
            "reason": str(result.get("error") or "query error"),
        }

    if is_refuse_item(item):
        passed = outcome == "empty" and not sources
        return {
            "id": qid,
            "kind": "refuse",
            "passed": passed,
            "outcome": outcome,
            "sources": sources,
            "reason": "empty" if passed else "returned spans for out-of-corpus question",
        }

    needle = str(item.get("expected_source_substr") or "").strip()
    if not needle:
        return {
            "id": qid,
            "kind": "unscored",
            "passed": False,
            "outcome": outcome,
            "sources": sources,
            "reason": "no expected_source_substr or refuse marker",
        }

    key = needle.casefold()
    hit = any(key in src.casefold() for src in sources)
    return {
        "id": qid,
        "kind": "grounded",
        "passed": hit,
        "outcome": outcome,
        "sources": sources,
        "reason": f"source contains {needle!r}" if hit else f"no kept source contains {needle!r}",
    }
