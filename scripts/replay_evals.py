#!/usr/bin/env python3
"""Replay evals/questions.jsonl through Mill (LLM-free) and write a scorecard.

Usage:
  uv run python scripts/replay_evals.py
  uv run python scripts/replay_evals.py --no-write-runs
  uv run python scripts/replay_evals.py --questions evals/questions.jsonl

Does not rebuild the index. Forces llm_stages=() for the freeze path.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from app.lifecycle import open_mill  # noqa: E402
from evals.corrections import apply_corrections  # noqa: E402
from evals.replay import (  # noqa: E402
    DEFAULT_QUESTIONS,
    load_questions,
    result_from_query,
    score_replay,
    summarize,
)
from grain.store.corpus import corpus_runs_dir, resolve_corpus_id  # noqa: E402
from mill.runs import RUNS_DIR  # noqa: E402
from mill.stamp import index_stamp_for, stamp_for  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS,
        help="JSONL eval file (default: evals/questions.jsonl)",
    )
    parser.add_argument(
        "--no-write-runs",
        action="store_true",
        help="Do not append per-query Run lines under corpora/<id>/runs/",
    )
    parser.add_argument(
        "--scorecard",
        type=Path,
        default=None,
        help="Scorecard JSON path (default: data/runs/YYYYMMDD-baseline-scorecard.json)",
    )
    parser.add_argument(
        "--corrections",
        type=Path,
        help="Apply a JSON correction file; requires a new --scorecard path",
    )
    args = parser.parse_args()

    if args.corrections and (args.scorecard is None or args.scorecard.exists()):
        parser.error("--corrections requires a new --scorecard path")
    try:
        questions = load_questions(args.questions)
        corrections = None
        if args.corrections:
            corrections = json.loads(args.corrections.read_text(encoding="utf-8"))
            questions = apply_corrections(questions, corrections)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not questions:
        print("no questions loaded", file=sys.stderr)
        return 1

    def on_status(msg: str) -> None:
        print(f"  {msg}", file=sys.stderr)

    mill, report = open_mill(
        warmup=True,
        chat=False,
        embeddings=True,
        index=True,
        on_status=on_status,
    )
    if report is not None and not report.ok:
        print("; ".join(report.errors) or "warmup failed", file=sys.stderr)
        return 1

    if mill.settings.llm_stages:
        print(
            f"warning: MILL_LLM_STAGES={mill.settings.llm_stages} — "
            "replay forces llm_stages=() for scoring",
            file=sys.stderr,
        )

    write_run = not args.no_write_runs
    scored_rows: list[dict] = []

    print(f"replaying {len(questions)} questions (write_run={write_run})", file=sys.stderr)
    for item in questions:
        qid = item.get("id", "?")
        question = str(item.get("question") or "")
        try:
            res = mill.query(
                question,
                llm_stages=(),
                write_run=write_run,
                on_status=None,
            )
            payload = result_from_query(res)
        except Exception as exc:  # noqa: BLE001 — record and continue
            run = getattr(exc, "run", None) or {}
            payload = {
                "outcome": "error",
                "spans": [],
                "citations": [],
                "error": str(exc),
                "run_id": run.get("id"),
            }
        row = score_replay([item], [payload])[0]
        if write_run and payload.get("run_id"):
            row["run_id"] = payload["run_id"]
        scored_rows.append(row)
        mark = "PASS" if row["passed"] else "FAIL"
        sources = ", ".join(Path(s).name for s in row["sources"][:3]) or "(none)"
        print(f"{mark}  {qid:16}  {row['outcome']:5}  {sources}")
        if not row["passed"]:
            print(f"       {row['reason']}")

    summary = summarize(scored_rows)
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    scorecard_path = args.scorecard or (RUNS_DIR / f"{day}-baseline-scorecard.json")
    scorecard_path.parent.mkdir(parents=True, exist_ok=True)

    run_stamp = {**stamp_for(mill.settings), "llm_stages": [], "llm_model": None}
    scorecard = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "questions_path": str(args.questions),
        "write_run": write_run,
        "runs_dir": str(
            corpus_runs_dir(mill.settings.lance_dir, resolve_corpus_id(mill.settings))
        ),
        "index_stamp": index_stamp_for(mill.settings),
        "run_stamp": run_stamp,
        "language_packs": list(mill.settings.language_packs),
        "context_packs": list(mill.settings.context_packs),
        "summary": summary,
        "items": scored_rows,
        "questions": questions,
    }
    if corrections is not None:
        scorecard["corrections"] = corrections
    with scorecard_path.open("x" if corrections is not None else "w", encoding="utf-8") as file:
        file.write(json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n")

    print()
    print(
        f"summary: {summary['passed']}/{summary['total']} passed  "
        f"failed={summary['failed_ids'] or '[]'}  "
        f"outcomes={summary['outcomes']}"
    )
    print(f"scorecard: {scorecard_path}")
    return 0 if summary["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
