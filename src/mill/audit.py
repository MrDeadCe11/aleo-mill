"""Read-only local audit of Mill exhaust and saved eval scorecards."""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("missing timestamp")
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _number(value: Any) -> bool:
    if type(value) not in (float, int):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _miss_stage(run: dict, expected: str) -> str:
    """Find the furthest recorded stage the expected source reached."""
    attempts = run.get("retrievals")
    if not isinstance(attempts, list) or not attempts or not _strings(run.get("kept")):
        return "unknown"
    expected = expected.casefold()
    reached = 0
    missing_source = False
    for attempt in attempts:
        if not isinstance(attempt, dict):
            return "unknown"
        candidates = attempt.get("candidates")
        filtered = attempt.get("filter_survivors")
        selected = attempt.get("selected")
        scores = attempt.get("rerank_scores")
        if (
            not isinstance(candidates, list)
            or not _strings(filtered)
            or not _strings(selected)
            or "rerank_scores" not in attempt
            or not (scores is None or isinstance(scores, dict))
        ):
            return "unknown"
        target_ids = set()
        for candidate in candidates:
            if not isinstance(candidate, dict) or not isinstance(candidate.get("id"), str):
                return "unknown"
            source = candidate.get("source")
            if not source or source == "?" or not isinstance(source, str):
                missing_source = True
            elif expected in source.casefold():
                target_ids.add(candidate["id"])
        if not target_ids:
            continue
        if target_ids.intersection(run["kept"]):
            return "unknown"  # the log and grade disagree
        reached = max(reached, 1)
        if target_ids.intersection(filtered):
            reached = max(reached, 3 if scores is not None else 2)
        if target_ids.intersection(selected):
            trace = run.get("trace")
            if not _strings(trace) or "assess" not in trace:
                return "unknown"
            reached = max(reached, 4)
    if missing_source:
        return "unknown"
    return ("not_retrieved", "filtered_out", "selection_cutoff", "reranked_out", "assessed_out")[reached]


_RUN_OUTCOMES = frozenset({"ready", "empty", "error", "refuse"})


def _is_compare_report(path: Path) -> bool:
    return path.name.endswith("-reader-diff.jsonl")


def _read_runs(paths: list[Path], issues: list[dict]) -> Iterator[dict]:
    files = set()
    for path in paths:
        if path.is_dir():
            files.update(
                p.resolve()
                for p in path.glob("*.jsonl")
                if p.is_file() and not _is_compare_report(p)
            )
        elif _is_compare_report(path):
            issues.append({
                "file": str(path.resolve()),
                "reason": "compare report is not a run log",
            })
        else:
            files.add(path.resolve())
    for path in sorted(files):
        with path.open("rb") as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line.decode("utf-8"))
                    if (
                        not isinstance(row, dict)
                        or not isinstance(row.get("id"), str)
                        or not row["id"]
                        or row.get("outcome") not in _RUN_OUTCOMES
                    ):
                        raise ValueError("missing run ID or invalid outcome")
                except ValueError as exc:
                    issues.append({"file": str(path), "line": number, "reason": str(exc)})
                    continue
                yield row


def _review_signal(run: dict, weak_margin: float | None) -> str | None:
    if run["outcome"] == "error":
        return "query_error"
    if run["outcome"] == "empty":
        return "empty_result"
    if run["outcome"] == "refuse":
        return "refuse_result"
    attempts = run.get("retrievals")
    if isinstance(attempts, list) and len(attempts) > 1:
        return "retry_needed"
    if weak_margin is not None and isinstance(attempts, list) and attempts:
        settings = run.get("query_settings")
        floor = settings.get("reranker_min_score") if isinstance(settings, dict) else None
        last = attempts[-1]
        scores = last.get("rerank_scores") if isinstance(last, dict) else None
        ids = run.get("kept")
        if _number(floor) and isinstance(scores, dict) and _strings(ids) and ids:
            kept = [scores.get(cid) for cid in ids]
            if all(_number(score) for score in kept) and 0 <= max(kept) - floor <= weak_margin:
                return "weak_rerank"
    return None


def audit_runs(
    paths: list[Path],
    *,
    run_ids: set[str] | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    scorecard: dict | None = None,
    weak_margin: float | None = None,
) -> dict[str, Any]:
    """Return a versioned report; match scorecard items to runs only by ID."""
    run_ids = run_ids or set()
    scoped = bool(run_ids or since is not None or until is not None)
    issues: list[dict] = []
    items = scorecard.get("items") if scorecard is not None else []
    if not isinstance(items, list):
        raise ValueError("scorecard is missing its items list")
    grade_ids = {
        row["run_id"] for row in items
        if isinstance(row, dict) and isinstance(row.get("run_id"), str)
    }
    runs: dict[str, dict] = {}
    signals: dict[str, dict] = {}
    seen_runs: set[str] = set()
    duplicate_ids: set[str] = set()
    for run in _read_runs(paths, issues):
        rid = run["id"]
        if run_ids and rid not in run_ids:
            continue
        if since is not None or until is not None:
            try:
                ts = _utc(run.get("ts"))
            except ValueError:
                issues.append({"run_id": rid, "reason": "invalid timestamp for date filter"})
                continue
            if (since is not None and ts < since) or (until is not None and ts >= until):
                continue
        if rid in seen_runs:
            if rid not in duplicate_ids:
                issues.append({"run_id": rid, "reason": "duplicate run ID; cannot attribute findings"})
                duplicate_ids.add(rid)
                runs.pop(rid, None)
                signals.pop(rid, None)
            continue
        seen_runs.add(rid)
        if rid in grade_ids:
            runs[rid] = run
            continue
        signal = _review_signal(run, weak_margin)
        if signal:
            signals[rid] = {
                "kind": "review_signal",
                "signal": signal,
                "run_id": rid,
                "question": run.get("question"),
                "outcome": run["outcome"],
                "citations": run.get("citations", []),
            }

    findings: list[dict] = []
    linked: set[str] = set()
    graded = 0
    corrections = []
    if scorecard is not None:
        snapshot = scorecard.get("questions", [])
        edits = scorecard.get("rescore") or {}
        if not isinstance(snapshot, list) or not isinstance(edits, dict):
            raise ValueError("invalid scorecard question snapshot or rescore metadata")
        questions = {
            q["id"]: q for q in snapshot
            if isinstance(q, dict) and isinstance(q.get("id"), str)
        }
        corrections = edits.get("corrections") or scorecard.get("corrections") or []
        seen: set[str] = set()
        for item in items:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("id"), str)
                or not isinstance(item.get("passed"), bool)
                or not _strings(item.get("sources"))
            ):
                raise ValueError("invalid scorecard item")
            qid = item["id"]
            if qid in seen:
                raise ValueError(f"duplicate scorecard question ID: {qid}")
            seen.add(qid)
            rid = item.get("run_id")
            if rid is not None and not isinstance(rid, str):
                raise ValueError(f"{qid}: invalid scorecard run ID")
            run = runs.get(rid) if isinstance(rid, str) else None
            if scoped and run is None:
                continue
            if run is not None:
                linked.add(rid)
            graded += 1
            if item["passed"]:
                continue
            question = questions.get(qid, {})
            expected = question.get("expected_source_substr")
            stage = "unknown"
            if item.get("outcome") == "error":
                stage = "query_error"
            elif item.get("kind") == "refuse":
                stage = "refusal"
            elif (
                run is not None
                and run["outcome"] == item.get("outcome")
                and isinstance(expected, str)
                and expected.strip()
            ):
                stage = _miss_stage(run, expected.strip())
            findings.append({
                "kind": "eval_miss",
                "stage": stage,
                "eval_id": qid,
                "run_id": rid,
                "question": (run or {}).get("question") or question.get("question"),
                "outcome": item.get("outcome"),
                "sources": item["sources"],
                "reason": item.get("reason"),
            })

    findings.extend(signals.values())
    return {
        "version": 1,
        "summary": {
            "runs": len(seen_runs),
            "graded": graded,
            "linked": len(linked),
            "findings": dict(Counter(item["kind"] for item in findings)),
        },
        "missing_run_ids": sorted(run_ids - seen_runs),
        "applied_corrections": corrections,
        "findings": findings,
        "issues": issues,
    }


def _title_words(value: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def audit_pdf_titles(root: Path, expected: dict[str, str]) -> list[dict]:
    """Compare explicit title phrases with PDF metadata/cover; findings need review."""
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("--pdf-root must be a directory")
    findings = []
    for name, phrase in sorted(expected.items()):
        if not isinstance(phrase, str) or not _title_words(phrase):
            raise ValueError(f"{name}: expected a non-empty title phrase")
        path = (root / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root) or path.suffix.lower() != ".pdf":
            raise ValueError(f"{name}: expected a relative PDF path inside --pdf-root")
        title = ""
        try:
            with path.open("rb") as file:
                pdf = PdfReader(file)
                title = str((pdf.metadata or {}).get("/Title") or "")
                cover = (pdf.pages[0].extract_text() or "") if pdf.pages else ""
        except (OSError, PyPdfError, ValueError):
            cover = ""
        wanted = f" {_title_words(phrase)} "
        observed = [_title_words(value) for value in (title, cover)]
        if not any(wanted in f" {value} " for value in observed):
            findings.append({
                "kind": "corpus_signal",
                "signal": "possible_title_mismatch" if any(observed) else "title_unverified",
                "source": name,
                "expected_title": phrase,
                "pdf_title": title or None,
            })
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="Run JSONL files or directories")
    parser.add_argument("--run-id", action="append", default=[], help="Select a Mill run ID (repeatable)")
    parser.add_argument("--since", type=_utc, help="Inclusive ISO date/time (UTC when unspecified)")
    parser.add_argument("--until", type=_utc, help="Exclusive ISO date/time (UTC when unspecified)")
    parser.add_argument("--scorecard", type=Path, help="Saved eval scorecard, including offline rescores")
    parser.add_argument("--weak-margin", type=float, help="Flag unlabeled keeps within this margin of the rerank floor")
    parser.add_argument("--pdf-root", type=Path, help="Corpus root for optional PDF title checks")
    parser.add_argument("--expect-titles", type=Path, help="JSON object of relative PDF paths to expected title phrases")
    parser.add_argument("--format", choices=("json", "jsonl"), default="json")
    parser.add_argument("--out", type=Path, help="Write a new report instead of stdout")
    args = parser.parse_args(argv)
    if bool(args.pdf_root) != bool(args.expect_titles):
        parser.error("--pdf-root and --expect-titles must be used together")
    if not args.paths and not args.scorecard and not args.expect_titles:
        parser.error("supply a run file/directory, --scorecard, or PDF title checks")
    if (args.run_id or args.since or args.until) and not args.paths:
        parser.error("run filters require a run file/directory")
    if args.since and args.until and args.since >= args.until:
        parser.error("--until must be after --since")
    if args.weak_margin is not None and (not _number(args.weak_margin) or args.weak_margin < 0):
        parser.error("--weak-margin must be finite and non-negative")
    try:
        card = None
        if args.scorecard:
            card = json.loads(args.scorecard.read_text(encoding="utf-8"))
            if not isinstance(card, dict):
                raise ValueError("scorecard must be a JSON object")
        report = audit_runs(
            args.paths, run_ids=set(args.run_id), since=args.since, until=args.until, scorecard=card,
            weak_margin=args.weak_margin,
        )
        if args.expect_titles:
            expected = json.loads(args.expect_titles.read_text(encoding="utf-8"))
            if not isinstance(expected, dict):
                raise ValueError("expected titles must be a JSON object")
            findings = audit_pdf_titles(args.pdf_root, expected)
            report["summary"]["pdfs_checked"] = len(expected)
            if findings:
                report["summary"]["findings"]["corpus_signal"] = len(findings)
                report["findings"].extend(findings)
        if args.format == "jsonl":
            findings = report.pop("findings")
            issues = report.pop("issues")
            rows = [
                {"record_type": "summary", **report},
                *({"record_type": "finding", **row} for row in findings),
                *({"record_type": "issue", **row} for row in issues),
            ]
            text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        else:
            text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.out:
            with args.out.open("x", encoding="utf-8") as file:
                file.write(text)
        else:
            print(text, end="")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"audit failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
