"""Apply reviewed label corrections and rescore saved eval evidence."""

from __future__ import annotations

from typing import Any

from evals.replay import summarize
from evals.score import score_item

_LABEL_KEYS = {"expected_source_substr", "expected_outcome", "expected_contains"}


def _by_id(rows: Any, name: str) -> dict[str, dict[str, Any]]:
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{name} must be a non-empty list")
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        qid = row.get("id") if isinstance(row, dict) else None
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"{name} row is missing an id")
        if qid in out:
            raise ValueError(f"duplicate id in {name}: {qid}")
        out[qid] = row
    return out


def apply_corrections(
    questions: list[dict[str, Any]], corrections: Any
) -> list[dict[str, Any]]:
    """Replace labels by ID, requiring the old label and a review reason."""
    by_id = _by_id(questions, "questions")
    for qid, correction in _by_id(corrections, "corrections").items():
        if qid not in by_id:
            raise ValueError(f"unknown question: {qid}")
        if set(correction) != {"id", "before", "after", "reason"}:
            raise ValueError(f"{qid}: correction needs id, before, after, and reason")
        reason = correction["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{qid}: missing review reason")
        question = by_id[qid].copy()
        before = {key: question.pop(key) for key in _LABEL_KEYS if key in question}
        if correction["before"] != before:
            raise ValueError(f"{qid}: stale correction (current label: {before!r})")
        after = correction["after"]
        source = after.get("expected_source_substr") if isinstance(after, dict) else None
        if after != {"expected_outcome": "empty"} and not (
            isinstance(source, str)
            and source.strip()
            and set(after) == {"expected_source_substr"}
        ):
            raise ValueError(f"{qid}: use one non-empty source substring or an empty outcome")
        if after == before:
            raise ValueError(f"{qid}: correction leaves the label unchanged")
        by_id[qid] = {**question, **after}
    return list(by_id.values())


def rescore(
    scorecard: dict[str, Any], questions: list[dict[str, Any]], corrections: Any
) -> dict[str, Any]:
    """Score the original outcomes and cited sources under the corrected labels."""
    original = _by_id(scorecard.get("items"), "scorecard items")
    labels = _by_id(questions, "questions")
    if "questions" in scorecard and _by_id(scorecard["questions"], "saved questions") != labels:
        raise ValueError("base questions differ from the saved question snapshot")
    if original.keys() != labels.keys():
        raise ValueError("scorecard and base questions must have the same IDs")
    corrected = {q["id"]: q for q in apply_corrections(questions, corrections)}

    before_rows = []
    after_rows = []
    for qid, row in original.items():
        sources = row.get("sources")
        outcome = row.get("outcome")
        if (
            not isinstance(sources, list)
            or any(not isinstance(s, str) or not s for s in sources)
            or outcome not in ("ready", "empty", "error")
            or not isinstance(row.get("passed"), bool)
        ):
            raise ValueError(f"{qid}: invalid saved scorecard evidence")
        evidence = {
            "outcome": outcome,
            "citations": [{"source": s} for s in sources],
            "error": row.get("reason"),
        }
        before = score_item(labels[qid], evidence)
        if any(before[key] != row.get(key) for key in ("kind", "passed", "reason")):
            raise ValueError(f"{qid}: base label does not reproduce the saved score")
        before_rows.append(before)
        after = score_item(corrected[qid], evidence)
        if "run_id" in row:
            after["run_id"] = row["run_id"]
        after_rows.append(after)
    summary = summarize(after_rows)
    before_summary = summarize(before_rows)
    failed_before = set(before_summary["failed_ids"])
    failed_after = set(summary["failed_ids"])
    return {
        **scorecard,
        "questions": list(corrected.values()),
        "items": after_rows,
        "summary": summary,
        "rescore": {
            "corrections": corrections,
            "before_summary": before_summary,
            "gained": sorted(failed_before - failed_after),
            "lost": sorted(failed_after - failed_before),
        },
    }
