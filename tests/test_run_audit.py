"""Offline audits of historical and stage-aware Mill runs."""

import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mill.audit import audit_pdf_titles, audit_runs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _run(rid, attempts=None, **extra):
    return {
        "id": rid, "ts": "2026-12-23T12:00:00Z", "question": "Where is the plan?",
        "outcome": "ready", "kept": ["other"], "trace": [],
        "retrievals": attempts or [], **extra,
    }


def _attempt(*, found=True, filtered=(), selected=(), rerank=True):
    return {
        "candidates": [{"id": "right", "source": "site-plan.pdf", "page": 2}] if found else [],
        "filter_survivors": list(filtered),
        "rerank_scores": {"right": -4.5} if rerank else None,
        "selected": list(selected),
    }


def _item(qid, rid=None, **extra):
    return {
        "id": qid, "run_id": rid, "kind": "grounded", "passed": False,
        "outcome": "ready", "sources": ["other.pdf"], **extra,
    }


class RunAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "runs.jsonl"

    def write_runs(self, rows):
        self.path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))

    def test_exact_join_and_stage_attribution_over_retries(self):
        runs = [
            _run("missing", [_attempt(found=False)]),
            _run("filtered", [_attempt()]),
            _run("selected", [_attempt(filtered=["right"], rerank=False)]),
            _run("reranked", [_attempt(filtered=["right"]), _attempt(found=False)]),
            _run("assessed", [_attempt(filtered=["right"], selected=["right"])], trace=["assess"]),
            _run("old", [{"hit_ids": ["right"], "distances": [0.2]}]),
        ]
        self.write_runs(runs)
        card = {
            "items": [_item(f"eval-{r['id']}", r["id"]) for r in runs],
            "questions": [
                {"id": f"eval-{r['id']}", "expected_source_substr": "site-plan.pdf"}
                for r in runs
            ],
        }
        report = audit_runs([self.path], scorecard=card)
        self.assertEqual(report["summary"]["linked"], 6)
        self.assertEqual(
            [row["stage"] for row in report["findings"]],
            ["not_retrieved", "filtered_out", "selection_cutoff", "reranked_out",
             "assessed_out", "unknown"],
        )

    def test_legacy_scorecard_is_not_joined_on_question_text(self):
        self.write_runs([_run("other-session")])
        card = {"items": [_item("legacy"), _item("refuse", kind="refuse")]}
        report = audit_runs([self.path], scorecard=card)
        self.assertEqual(report["summary"]["linked"], 0)
        self.assertEqual([row["stage"] for row in report["findings"]], ["unknown", "refusal"])
        self.assertEqual(audit_runs([self.path], run_ids={"other-session"}, scorecard=card)["findings"], [])

    def test_duplicate_run_ids_do_not_get_attributed(self):
        self.write_runs([
            _run("same", [_attempt()]),
            _run("same", [_attempt(found=False)]),
        ])
        card = {
            "items": [_item("eval", "same")],
            "questions": [{"id": "eval", "expected_source_substr": "site-plan.pdf"}],
        }
        report = audit_runs([self.path], scorecard=card)
        self.assertEqual(report["summary"]["linked"], 0)
        self.assertEqual(report["findings"][0]["stage"], "unknown")
        self.assertEqual(report["issues"][0]["run_id"], "same")

    def test_bad_rows_do_not_stop_report_and_dates_are_half_open(self):
        self.write_runs([
            _run("empty", outcome="empty", kept=[]),
            _run("tomorrow", ts="2026-12-24T00:00:00Z", outcome="empty"),
            _run("invalid-time", ts="invalid", outcome="empty"),
        ])
        with self.path.open("ab") as file:
            file.write(b'{bad json\n["not an object"]\n\xff\n')
        report = audit_runs(
            [self.path, self.path.parent],
            run_ids={"empty", "tomorrow", "invalid-time", "not-saved"},
            since=datetime(2026, 12, 23, tzinfo=timezone.utc),
            until=datetime(2026, 12, 24, tzinfo=timezone.utc),
        )
        self.assertEqual(report["summary"]["runs"], 1)
        self.assertEqual(report["findings"][0]["signal"], "empty_result")
        self.assertEqual(report["missing_run_ids"], ["invalid-time", "not-saved", "tomorrow"])
        self.assertEqual(len(report["issues"]), 4)

    def test_weak_signal_is_optional_and_not_an_eval_verdict(self):
        self.write_runs([
            _run("weak", [{"rerank_scores": {"other": -3.8}}],
                 query_settings={"reranker_min_score": -4.0}),
            _run("known", outcome="empty", kept=[]),
            _run("old", [{"hit_ids": ["other"]}]),
        ])
        card = {"items": [_item("refuse", "known", kind="refuse", passed=True, outcome="empty", sources=[])]}
        self.assertEqual(audit_runs([self.path], scorecard=card)["findings"], [])
        report = audit_runs([self.path], scorecard=card, weak_margin=0.5)
        self.assertEqual(report["summary"]["graded"], 1)
        self.assertEqual(report["findings"][0]["kind"], "review_signal")
        self.assertEqual(report["findings"][0]["signal"], "weak_rerank")

    def test_title_checks_stay_under_root_and_treat_mismatches_as_signals(self):
        pdf = self.path.with_suffix(".pdf")
        pdf.touch()
        with patch("pypdf.PdfReader") as reader:
            reader.return_value.metadata = {"/Title": "Hand and Power Tools"}
            reader.return_value.pages = []
            report = audit_pdf_titles(pdf.parent, {pdf.name: "Excavations", "missing.pdf": "Title"})
            self.assertEqual(
                [row["signal"] for row in report],
                ["title_unverified", "possible_title_mismatch"],
            )
            self.assertEqual(audit_pdf_titles(pdf.parent, {pdf.name: "Hand and Power Tools"}), [])
            with self.assertRaisesRegex(ValueError, "inside --pdf-root"):
                audit_pdf_titles(pdf.parent, {"../outside.pdf": "Title"})

    def test_directory_scan_skips_compare_reports_and_keeps_refuse(self):
        runs_dir = self.path.parent
        self.write_runs([_run("kept-run", outcome="empty", kept=[])])
        refuse = {
            "id": "legacy-refuse", "ts": "2026-12-13T03:11:25Z",
            "question": "what is loto?", "outcome": "refuse", "kept": [],
        }
        (runs_dir / "legacy.jsonl").write_text(json.dumps(refuse) + "\n", encoding="utf-8")
        compare = runs_dir / "20261223-050624-reader-diff.jsonl"
        compare.write_text(
            json.dumps({"kind": "report", "ts": "2026-12-23T05:06:24Z"}) + "\n",
            encoding="utf-8",
        )
        report = audit_runs([runs_dir])
        self.assertEqual(report["summary"]["runs"], 2)
        self.assertEqual(report["issues"], [])
        self.assertEqual(
            sorted(row["signal"] for row in report["findings"]),
            ["empty_result", "refuse_result"],
        )
        explicit = audit_runs([compare])
        self.assertEqual(explicit["summary"]["runs"], 0)
        self.assertEqual(explicit["issues"][0]["reason"], "compare report is not a run log")

    def test_cli_jsonl_and_exclusive_output(self):
        self.write_runs([_run("keep", outcome="empty"), _run("skip", outcome="empty")])
        out = self.path.with_name("report.jsonl")
        cmd = [
            sys.executable, "-S", str(ROOT / "scripts/audit_runs.py"), str(self.path),
            "--run-id", "keep", "--format", "jsonl", "--out", str(out),
        ]
        before = self.path.read_bytes()
        subprocess.run(cmd, check=True, capture_output=True)
        lines = out.read_text(encoding="utf-8").splitlines()
        summary, finding = map(json.loads, lines)
        self.assertEqual(summary["record_type"], "summary")
        self.assertEqual(finding["run_id"], "keep")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 1)
        self.assertEqual(out.read_text(encoding="utf-8").splitlines(), lines)

    def test_replay_writes_run_links_that_the_auditor_accepts(self):
        from scripts import replay_evals

        questions = self.path.with_name("questions.jsonl")
        questions.write_text(
            json.dumps({"id": "test-eval", "question": "Where is the plan?",
                        "expected_source_substr": "site-plan.pdf"}) + "\n",
            encoding="utf-8",
        )
        self.write_runs([_run("test-run", [_attempt()])])
        payload = {
            "outcome": "ready", "run_id": "test-run", "spans": [{"source": "other.pdf"}],
        }
        settings = SimpleNamespace(
            llm_stages=(), language_packs=(), context_packs=(), lance_dir=self.path.parent
        )
        corpus_id = "00000000-0000-4000-8000-000000000000"
        fake_mill = SimpleNamespace(settings=settings, query=lambda *_args, **_kwargs: payload)
        for write_run in (True, False):
            out = self.path.with_name(f"card-{write_run}.json")
            argv = ["replay_evals", "--questions", str(questions), "--scorecard", str(out)]
            if not write_run:
                argv.append("--no-write-runs")
            with (
                patch.object(sys, "argv", argv),
                patch.object(replay_evals, "open_mill", return_value=(fake_mill, None)),
                patch.object(replay_evals, "index_stamp_for", return_value={}),
                patch.object(replay_evals, "stamp_for", return_value={}),
                patch.object(replay_evals, "resolve_corpus_id", return_value=corpus_id),
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                self.assertEqual(replay_evals.main(), 2)  # one labeled miss
            card = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(
                card["runs_dir"], str(self.path.parent / "corpora" / corpus_id / "runs")
            )
            report = audit_runs([self.path], scorecard=card)
            self.assertEqual(report["summary"]["linked"], int(write_run))
            self.assertEqual(report["findings"][0]["stage"], "filtered_out" if write_run else "unknown")

    def _stored(self):
        from dataclasses import replace
        from datetime import timedelta

        from grain.store.corpus import init_corpus
        from mill.runs import append_run, archive_runs, audit_db_path
        from tests.test_pipeline import _settings

        settings = replace(_settings(self.path.parent), run_retention_days=0)
        settings.raw_docs_dir.mkdir()
        init_corpus(settings)
        start = datetime(2026, 11, 1, 12, tzinfo=timezone.utc)
        for rid, moment in (("old", start), ("new", start + timedelta(days=40))):
            with patch("mill.runs._now", return_value=moment):
                append_run(_run(rid, outcome="empty", ts=moment.isoformat()), settings=settings)
        with patch("mill.runs._now", return_value=start + timedelta(days=40)):
            report = archive_runs(replace(settings, run_retention_days=30))
        self.assertEqual(report.days, ["2026-11-01"])
        return audit_db_path(settings)

    def test_audit_db_unions_live_and_archived_runs_once(self):
        db = self._stored()
        archive = db.parent / "runs/archive/2026-11/20261101.jsonl.gz"
        before = db.read_bytes()
        for paths in ([db], [db.parent], [db.parent / "runs"], [db, db.parent, archive]):
            with self.subTest(paths=[p.name for p in paths]):
                report = audit_runs(paths)
                self.assertEqual(report["issues"], [])
                self.assertEqual([f["run_id"] for f in report["findings"]], ["old", "new"])
        self.assertEqual(audit_runs([archive])["summary"]["runs"], 1)
        scoped = audit_runs([db], since=datetime(2026, 12, 1, tzinfo=timezone.utc))
        self.assertEqual([f["run_id"] for f in scoped["findings"]], ["new"])
        self.assertEqual(db.read_bytes(), before)

    def test_runs_dir_without_archive_resolves_to_audit_db(self):
        from grain.store.corpus import init_corpus
        from mill.runs import append_run, audit_db_path
        from tests.test_pipeline import _settings

        settings = _settings(self.path.parent)
        settings.raw_docs_dir.mkdir()
        init_corpus(settings)
        append_run(_run("only"), settings=settings)
        runs_dir = audit_db_path(settings).parent / "runs"
        self.assertFalse(runs_dir.exists())
        self.assertEqual(audit_runs([runs_dir])["summary"]["runs"], 1)

    def test_cli_reads_audit_db_without_site_packages(self):
        db = self._stored()
        cmd = [sys.executable, "-S", str(ROOT / "scripts/audit_runs.py")]
        done = subprocess.run([*cmd, str(db)], check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(done.stdout)["summary"]["runs"], 2)
        missing = subprocess.run([*cmd, str(self.path.parent / "audit.db")], capture_output=True)
        self.assertEqual(missing.returncode, 1)
        self.assertFalse((self.path.parent / "audit.db").exists())
        wrong = db.parent / "copy" / "audit.db"
        wrong.parent.mkdir()
        wrong.write_bytes(b"not a database" * 100)
        self.assertEqual(subprocess.run([*cmd, str(wrong)], capture_output=True).returncode, 1)


if __name__ == "__main__":
    unittest.main()
