"""Load eval questions and summarize scored replay rows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.score import score_item

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = ROOT / "evals" / "questions.jsonl"


def load_questions(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or DEFAULT_QUESTIONS
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def result_from_query(res: Any) -> dict[str, Any]:
    """Normalize QueryResult / Run into the shape `score_item` expects."""
    if isinstance(res, dict):
        return res
    run = getattr(res, "run", None) or {}
    spans = list(getattr(res, "spans", None) or [])
    return {
        "outcome": run.get("outcome") or ("ready" if spans else "empty"),
        "spans": spans,
        "citations": run.get("citations") or [],
        "run_id": run.get("id"),
        "trace": list(getattr(res, "trace", None) or run.get("trace") or []),
        "effective_query": getattr(res, "effective_query", None) or run.get("effective_query"),
    }


def score_replay(
    questions: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(questions) != len(results):
        raise ValueError(
            f"question/result length mismatch: {len(questions)} vs {len(results)}"
        )
    return [score_item(q, r) for q, r in zip(questions, results, strict=True)]


def summarize(scored: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes: dict[str, int] = {}
    kinds: dict[str, int] = {}
    passed = 0
    failed_ids: list[str] = []
    for row in scored:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
        if row["passed"]:
            passed += 1
        else:
            failed_ids.append(str(row["id"]))
    total = len(scored)
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "failed_ids": failed_ids,
        "outcomes": outcomes,
        "kinds": kinds,
    }
