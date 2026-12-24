#!/usr/bin/env python3
"""Rescore saved citations with reviewed eval label corrections, offline."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.corrections import rescore  # noqa: E402
from evals.replay import DEFAULT_QUESTIONS, load_questions  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorecard", type=Path, required=True, help="Saved input scorecard")
    parser.add_argument("--corrections", type=Path, required=True, help="JSON array of corrections")
    parser.add_argument("--out", type=Path, required=True, help="New scorecard (must not exist)")
    parser.add_argument(
        "--questions", type=Path,
        help="Original question JSONL for legacy cards (default: evals/questions.jsonl)",
    )
    args = parser.parse_args(argv)
    try:
        original = json.loads(args.scorecard.read_text(encoding="utf-8"))
        if not isinstance(original, dict):
            raise ValueError("scorecard must be a JSON object")
        questions_path = args.questions
        if questions_path is None and "questions" not in original:
            questions_path = DEFAULT_QUESTIONS
        questions = load_questions(questions_path) if questions_path else original["questions"]
        corrections = json.loads(args.corrections.read_text(encoding="utf-8"))
        report = rescore(original, questions, corrections)
        details = report["rescore"]
        details.update(
            source_scorecard=str(args.scorecard),
            corrections_path=str(args.corrections),
            base_questions_path=str(questions_path) if questions_path else None,
            ts=datetime.now(timezone.utc).isoformat(),
        )
        text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        with args.out.open("x", encoding="utf-8") as file:
            file.write(text)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"rescore failed: {exc}\n")

    before = details["before_summary"]
    after = report["summary"]
    print(f"{before['passed']}/{before['total']} → {after['passed']}/{after['total']}")
    print(f"gained: {', '.join(details['gained']) or 'none'}")
    print(f"lost: {', '.join(details['lost']) or 'none'}")
    print(f"scorecard: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
