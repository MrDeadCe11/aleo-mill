"""Read-only local audit of Mill exhaust and saved eval scorecards."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import unicodedata
import zipfile
import zlib
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date, datetime, timezone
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


RUN_SCHEMA_VERSION = 1
AUDIT_DB_NAME = "audit.db"
ARCHIVE_SUFFIX = ".jsonl.gz"
_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ARCHIVE_NAME_RE = re.compile(r"\d{8}\.jsonl\.gz")


class RunArchiveError(ValueError):
    """Run storage or an archive failed a check. Messages hold no host paths."""


class UnsupportedRunVersionError(RunArchiveError):
    """A run record has an unknown `schema_version`. Always fails closed."""


def _store():
    """Load the stdlib-only SQLite helpers without importing LanceDB."""
    loaded = sys.modules.get("grain.store.sqlite") or sys.modules.get("_mill_sqlite")
    if loaded is not None:
        return loaded
    source = Path(__file__).resolve().parents[1] / "grain" / "store" / "sqlite.py"
    spec = importlib.util.spec_from_file_location("_mill_sqlite", source)
    if spec is None or spec.loader is None:
        raise RunArchiveError("audit storage is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["_mill_sqlite"] = module
    return module


def archive_rel_path(day: str) -> str:
    """Archive location for a `YYYY-MM-DD` day, relative to the corpus directory."""
    if not _DAY_RE.fullmatch(day):
        raise RunArchiveError("invalid run day")
    try:
        date.fromisoformat(day)
    except ValueError as exc:
        raise RunArchiveError("invalid run day") from exc
    return f"runs/archive/{day[:7]}/{day.replace('-', '')}{ARCHIVE_SUFFIX}"


def archive_path(corpus_root: Path, day: str, rel_path: str | None = None) -> Path:
    """Resolve a day's archive, refusing unexpected paths and symlinks."""
    expected = archive_rel_path(day)
    if rel_path is not None and rel_path != expected:
        raise RunArchiveError(f"run archive for {day} has an unexpected path")
    path = Path(corpus_root)
    for part in expected.split("/"):
        path = path / part
        if path.is_symlink():
            raise RunArchiveError(f"run archive for {day} is behind a symlink")
    return path


def _archive_lines(path: Path, label: str) -> Iterator[bytes]:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as raw, gzip.GzipFile(fileobj=raw, mode="rb") as stream:
            yield from stream
    except FileNotFoundError as exc:
        raise RunArchiveError(f"run archive for {label} is missing") from exc
    except (OSError, EOFError, zlib.error) as exc:
        raise RunArchiveError(f"run archive for {label} is unreadable") from exc


def archive_digest(path: Path, label: str) -> tuple[int, str]:
    """Return `(row_count, sha256)` of an archive's uncompressed content."""
    digest = hashlib.sha256()
    count = 0
    for line in _archive_lines(path, label):
        digest.update(line)
        count += 1
    return count, digest.hexdigest()


def check_run_version(version: Any) -> None:
    if type(version) is not int or version != RUN_SCHEMA_VERSION:
        raise UnsupportedRunVersionError(f"unsupported run schema version; expected {RUN_SCHEMA_VERSION}")


def _archive_payload(line: bytes, label: str) -> dict:
    try:
        row = json.loads(line.decode("utf-8"))
    except ValueError as exc:
        raise RunArchiveError(f"run archive for {label} has an invalid row") from exc
    if not isinstance(row, dict):
        raise RunArchiveError(f"run archive for {label} has an invalid row")
    check_run_version(row.get("schema_version"))
    return row


def iter_stored_runs(
    db_path: Path,
    *,
    on_error: Callable[[str, str], None] | None = None,
) -> Iterator[dict]:
    """Yield live and archived runs, oldest day first, each day once.

    One read snapshot decides where each day lives, so an archive file whose
    rows are not committed yet is ignored. Archives are verified before any
    of their rows are returned. `on_error(day, reason)` skips a bad archive;
    an unknown schema version always raises.
    """
    store = _store()
    db_path = Path(db_path)
    try:
        con = store.open_audit_db_readonly(db_path)
    except (store.SchemaError, store.sqlite3.Error, OSError) as exc:
        raise RunArchiveError(f"cannot open audit database: {storage_reason(store, exc)}") from exc
    try:
        with store.audit_transaction(con, write=False):
            archives = store.list_run_archives(con)
            live = set(store.live_run_days(con))
            for day in sorted(live | set(archives)):
                if day in archives:
                    rel_path, count, sha = archives[day]
                    try:
                        rows = _verified_rows(archive_path(db_path.parent, day, rel_path), day, count, sha)
                    except UnsupportedRunVersionError:
                        raise
                    except RunArchiveError as exc:
                        if _cleared_since(store, db_path, day):
                            continue
                        if on_error is None:
                            raise
                        on_error(day, str(exc))
                        continue
                    yield from rows
                    continue
                for version, payload in store.iter_run_rows(con, day):
                    check_run_version(version)
                    try:
                        row = json.loads(payload)
                    except ValueError as exc:
                        raise RunArchiveError(f"live runs for {day} have an invalid row") from exc
                    yield row
    except store.sqlite3.Error as exc:
        raise RunArchiveError("cannot read audit database") from exc
    finally:
        con.close()


def _cleared_since(store, db_path: Path, day: str) -> bool:
    """True when a clear removed this day after the reader's snapshot."""
    try:
        con = store.open_audit_db_readonly(db_path)
        try:
            return con.execute(
                "SELECT 1 FROM run_tombstones WHERE day_utc = ? LIMIT 1", (day,)
            ).fetchone() is not None
        finally:
            con.close()
    except (store.SchemaError, store.sqlite3.Error, OSError):
        return False


def storage_reason(store, exc: Exception) -> str:
    if isinstance(exc, store.SchemaError) and "symlink" not in str(exc):
        return str(exc)
    return "unreadable database"


def _verified_rows(path: Path, day: str, count: int, sha: str) -> list[dict]:
    digest = hashlib.sha256()
    lines = []
    for line in _archive_lines(path, day):
        digest.update(line)
        lines.append(line)
    if len(lines) != count or digest.hexdigest() != sha:
        raise RunArchiveError(f"run archive for {day} failed verification")
    return [_archive_payload(line, day) for line in lines]


# --- export bundles ---------------------------------------------------------

EXPORT_SCHEMA_VERSION = 1
EXPORT_KIND = "aleo-mill-runs-export"
EXPORT_MANIFEST = "manifest.json"
EXPORT_SUFFIX = ".zip"
_ZIP_MAGIC = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_MAX_MANIFEST_BYTES = 64 * 1024 * 1024


def export_member(day: str) -> str:
    archive_rel_path(day)
    return f"days/{day.replace('-', '')}.jsonl"


def is_export_name(path: Path) -> bool:
    return path.suffix.lower() == EXPORT_SUFFIX


def _is_bundle(path: Path) -> bool:
    """Match by name too, so a damaged bundle never reads as plain JSONL."""
    if is_export_name(path):
        return True
    try:
        with path.open("rb") as file:
            return file.read(4) in _ZIP_MAGIC
    except OSError:
        return False


def _check_manifest(manifest: Any) -> None:
    if not isinstance(manifest, dict) or manifest.get("kind") != EXPORT_KIND:
        raise RunArchiveError("not a run export bundle")
    version = manifest.get("schema_version")
    if type(version) is not int or version != EXPORT_SCHEMA_VERSION:
        raise UnsupportedRunVersionError(
            f"unsupported export schema version; expected {EXPORT_SCHEMA_VERSION}"
        )
    bad = RunArchiveError("run export manifest is invalid")
    days = manifest.get("days")
    if (
        not isinstance(days, list)
        or not days
        or type(manifest.get("row_count")) is not int
        or manifest["row_count"] < 1
    ):
        raise bad
    since, until = manifest.get("since"), manifest.get("until")
    for bound in (since, until):
        if bound is None:
            continue
        if not isinstance(bound, str):
            raise bad
        try:
            archive_rel_path(bound)
        except RunArchiveError as exc:
            raise bad from exc
    if since is not None and until is not None and since > until:
        raise bad
    previous = ""
    for entry in days:
        if not isinstance(entry, dict) or not isinstance(entry.get("day"), str):
            raise bad
        day = entry["day"]
        if (
            entry.get("file") != export_member(day)
            or day <= previous
            or type(entry.get("row_count")) is not int
            or entry["row_count"] < 1
            or entry.get("source") not in ("live", "archive")
            or (since is not None and day < since)
            or (until is not None and day > until)
        ):
            raise bad
        previous = day


@contextmanager
def _open_bundle(path: Path):
    """Open a bundle and yield `(manifest, day_lines)` after checking its layout."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as raw, zipfile.ZipFile(raw) as bundle:
            info = bundle.getinfo(EXPORT_MANIFEST)
            if info.file_size > _MAX_MANIFEST_BYTES:
                raise RunArchiveError("run export manifest is invalid")
            body = bytearray()
            with bundle.open(info) as stream:
                while chunk := stream.read(min(1 << 20, _MAX_MANIFEST_BYTES + 1 - len(body))):
                    body += chunk
                    if len(body) > _MAX_MANIFEST_BYTES:
                        raise RunArchiveError("run export manifest is invalid")
            manifest = json.loads(body.decode("utf-8"))
            _check_manifest(manifest)
            expected = [EXPORT_MANIFEST, *(entry["file"] for entry in manifest["days"])]
            if sorted(bundle.namelist()) != sorted(expected):
                raise RunArchiveError("run export contents do not match its manifest")

            def day_lines(entry: dict, total=None) -> Iterator[bytes]:
                digest = hashlib.sha256()
                count = 0
                with bundle.open(entry["file"]) as stream:
                    for line in stream:
                        digest.update(line)
                        if total is not None:
                            total.update(line)
                        count += 1
                        yield line
                if count != entry["row_count"] or digest.hexdigest() != entry.get("sha256"):
                    raise RunArchiveError(f"run export for {entry['day']} failed verification")

            yield manifest, day_lines
    except RunArchiveError:
        raise
    except (OSError, KeyError, ValueError, EOFError, RuntimeError,
            zipfile.BadZipFile, zlib.error) as exc:
        raise RunArchiveError("run export bundle is unreadable") from exc


def _verify_bundle(manifest: dict, day_lines) -> None:
    total = hashlib.sha256()
    count = 0
    for entry in manifest["days"]:
        for line in day_lines(entry, total):
            _archive_payload(line, entry["day"])
            count += 1
    if count != manifest["row_count"] or total.hexdigest() != manifest.get("sha256"):
        raise RunArchiveError("run export failed verification")


def verify_export(path: Path) -> dict:
    """Return the manifest of a bundle whose contents match it."""
    with _open_bundle(Path(path)) as (manifest, day_lines):
        _verify_bundle(manifest, day_lines)
    return manifest


def _bundle_rows(path: Path) -> Iterator[dict]:
    with _open_bundle(path) as (manifest, day_lines):
        _verify_bundle(manifest, day_lines)
        for entry in manifest["days"]:
            lines = list(day_lines(entry))
            for line in lines:
                yield _archive_payload(line, entry["day"])


def _audit_db_for(path: Path) -> Path | None:
    """Find the `audit.db` named by a file, corpus directory or its `runs` directory."""
    if path.name == AUDIT_DB_NAME and not path.is_dir():
        return path
    if path.is_dir():
        if (path / AUDIT_DB_NAME).exists():
            return path / AUDIT_DB_NAME
        if path.name == "runs" and (path.parent / AUDIT_DB_NAME).exists():
            return path.parent / AUDIT_DB_NAME
    elif path.name == "runs" and not path.exists() and (path.parent / AUDIT_DB_NAME).exists():
        return path.parent / AUDIT_DB_NAME
    return None


def _valid_run(row: Any) -> dict:
    if (
        not isinstance(row, dict)
        or not isinstance(row.get("id"), str)
        or not row["id"]
        or row.get("outcome") not in _RUN_OUTCOMES
    ):
        raise ValueError("missing run ID or invalid outcome")
    return row


def _read_runs(paths: list[Path], issues: list[dict]) -> Iterator[dict]:
    files = set()
    bundles = set()
    databases = set()
    for path in paths:
        database = _audit_db_for(path)
        if database is not None:
            databases.add(database.parent.resolve() / database.name)
        elif path.is_dir():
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
            if is_export_name(path):
                bundles.add(path.resolve())
    for database in sorted(databases):
        # An archive named beside its database is already covered.
        covered = database.parent / "runs" / "archive"
        files = {
            f for f in files
            if not (f.is_relative_to(covered) and _ARCHIVE_NAME_RE.fullmatch(f.name))
        }

        def report(_day: str, reason: str, _db: Path = database) -> None:
            issues.append({"file": str(_db), "reason": reason})

        for number, row in enumerate(
            iter_stored_runs(database, on_error=report), 1
        ):
            try:
                yield _valid_run(row)
            except ValueError as exc:
                issues.append({"file": str(database), "line": number, "reason": str(exc)})
    for path in sorted(files):
        if path in bundles or _is_bundle(path):
            for row in _bundle_rows(path):
                try:
                    yield _valid_run(row)
                except ValueError as exc:
                    issues.append({"file": str(path), "reason": str(exc)})
            continue
        if path.name.endswith(ARCHIVE_SUFFIX):
            for line in _archive_lines(path, path.name):
                try:
                    yield _valid_run(_archive_payload(line, path.name))
                except RunArchiveError:
                    raise
                except ValueError as exc:
                    issues.append({"file": str(path), "reason": str(exc)})
            continue
        with path.open("rb") as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                try:
                    row = _valid_run(json.loads(line.decode("utf-8")))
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
    parser.add_argument("paths", nargs="*", type=Path, help="audit.db, its corpus directory, an export bundle, or run JSONL files or directories")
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
