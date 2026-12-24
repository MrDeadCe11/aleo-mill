"""Phase 8: resolve(..., expand=True) pulls enclosing section context."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from app.cli import app
from grain.expand import expand_budget, expand_hit, expand_hits
from grain.ingest import Ingestor
from grain.readers import MillDocument, MillItem, register_reader, unregister_reader
from grain.spans import to_span, to_span_ref
from grain.store import LanceStore
from mill.runtime import Mill, WarmupReport
from tests.test_reader_review import _StubEmbeddings, _temp_settings
from tests.test_store import _FakeEmbeddings, _settings


def _span(
    cid: str,
    text: str,
    headings: list[str],
    *,
    page: int = 1,
    ordinal: int = 0,
    source: str = "/raw/manual.pdf",
) -> dict:
    return {
        "id": cid,
        "text": text,
        "headings": headings,
        "metadata": {
            "source": source,
            "page": page,
            "ordinal": ordinal,
            "role": "body",
            "headings": headings,
        },
    }


class _SectionPdfReader:
    extensions = frozenset({".pdf"})
    id = "expandpdf"

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
        qualifier = (
            "QUALIFIER_LOCKOUT If the mixer is still energized, lock out "
            "the disconnect before opening the guard."
        )
        clause = (
            "CLAUSE_LOCKOUT Isolate every energy source before servicing "
            "the mixer and verify zero energy."
        )
        startup = (
            "STARTUP_ONLY Clear the area and remove locks only after the "
            "work is complete."
        )
        return MillDocument(
            source=str(path.resolve()),
            reader_id=self.id,
            locator_type="page",
            items=(
                MillItem(
                    kind="heading",
                    text="Lockout procedure",
                    headings=("Safety", "Lockout procedure"),
                    locator=1,
                ),
                MillItem(
                    kind="paragraph",
                    text=qualifier,
                    headings=("Safety", "Lockout procedure"),
                    locator=1,
                ),
                MillItem(
                    kind="paragraph",
                    text=clause,
                    headings=("Safety", "Lockout procedure"),
                    locator=1,
                ),
                MillItem(
                    kind="heading",
                    text="Startup",
                    headings=("Safety", "Startup"),
                    locator=1,
                ),
                MillItem(
                    kind="paragraph",
                    text=startup,
                    headings=("Safety", "Startup"),
                    locator=1,
                ),
            ),
        )


class ExpandBudgetTests(unittest.TestCase):
    def test_expand_budget_derived_and_override(self) -> None:
        self.assertEqual(expand_budget(800), 3200)
        self.assertEqual(expand_budget(100), 2400)
        self.assertEqual(expand_budget(800, max_chars=0), 3200)
        self.assertEqual(expand_budget(800, max_chars=500), 500)


class ExpandHitTests(unittest.TestCase):
    def setUp(self) -> None:
        lockout = ["Safety", "Lockout procedure"]
        startup = ["Safety", "Startup"]
        self.rows = [
            _span("prev-head", "Startup leftover", startup, ordinal=0),
            _span("q1", "QUALIFIER_LOCKOUT lock out first.", lockout, ordinal=1),
            _span("c1", "CLAUSE_LOCKOUT isolate energy.", lockout, ordinal=2),
            _span("n1", "NEXT_LOCKOUT apply tags.", lockout, ordinal=3),
            _span("s1", "STARTUP_ONLY remove locks.", startup, ordinal=4),
        ]

    def test_expand_stays_in_section_and_grows_past_hit(self) -> None:
        hit = self.rows[2]
        out = expand_hit(hit, self.rows, budget=400)
        self.assertEqual(out["text"], hit["text"])
        self.assertGreater(len(out["expanded_text"]), len(hit["text"]))
        self.assertIn("QUALIFIER_LOCKOUT", out["expanded_text"])
        self.assertIn("CLAUSE_LOCKOUT", out["expanded_text"])
        self.assertIn("NEXT_LOCKOUT", out["expanded_text"])
        self.assertNotIn("STARTUP_ONLY", out["expanded_text"])
        self.assertEqual(out["expanded_ids"], ["q1", "c1", "n1"])

    def test_expand_prefers_previous_qualifier_under_tight_budget(self) -> None:
        hit = self.rows[2]
        budget = len(self.rows[1]["text"]) + 2 + len(hit["text"])
        out = expand_hit(hit, self.rows, budget=budget)
        self.assertEqual(out["expanded_ids"], ["q1", "c1"])
        self.assertIn("QUALIFIER_LOCKOUT", out["expanded_text"])
        self.assertNotIn("NEXT_LOCKOUT", out["expanded_text"])

    def test_budget_truncates_section(self) -> None:
        hit = self.rows[2]
        out = expand_hit(hit, self.rows, budget=len(hit["text"]))
        self.assertEqual(out["expanded_ids"], ["c1"])
        self.assertEqual(out["expanded_text"], hit["text"])
        self.assertLess(len(out["expanded_ids"]), 3)

    def test_empty_headings_are_noop(self) -> None:
        thin = [
            _span("t1", "Flat page one.", [], ordinal=0),
            _span("t2", "Flat page two.", [], ordinal=1),
        ]
        out = expand_hit(thin[1], thin, budget=400)
        self.assertEqual(out["expanded_text"], thin[1]["text"])
        self.assertEqual(out["expanded_ids"], ["t2"])
        self.assertNotIn("Flat page one.", out["expanded_text"])

    def test_expand_hits_caches_source_lookup(self) -> None:
        class _Store:
            def __init__(self) -> None:
                self.calls = 0

            def spans_for_source(self, source: str) -> list[dict]:
                self.calls += 1
                return list(self_rows)

        self_rows = self.rows
        store = _Store()
        out = expand_hits([self.rows[1], self.rows[2]], store, budget=400)
        self.assertEqual(store.calls, 1)
        self.assertEqual(len(out), 2)
        self.assertIn("CLAUSE_LOCKOUT", out[0]["expanded_text"])

    def test_expand_hits_skips_store_lookup_when_headings_empty(self) -> None:
        class _Store:
            def __init__(self) -> None:
                self.calls = 0

            def spans_for_source(self, source: str) -> list[dict]:
                self.calls += 1
                return []

        store = _Store()
        thin = _span("t1", "Flat page without headings.", [], ordinal=0)
        out = expand_hits([thin], store, budget=400)
        self.assertEqual(store.calls, 0)
        self.assertEqual(out[0]["expanded_text"], thin["text"])
        self.assertEqual(out[0]["expanded_ids"], ["t1"])


class ExpandResolveTests(unittest.TestCase):
    def test_default_resolve_omits_expand_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "note.txt").write_text(
                "OSHA 29 CFR 1910.147 requires lockout tagout before servicing.",
                encoding="utf-8",
            )
            store = LanceStore(settings.lance_dir, settings.collection_name)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            mill = Mill(settings)
            mill._store = store
            span_id = str(list(store.iter_spans())[0]["id"])
            hit = mill.resolve([span_id])[0]
            self.assertNotIn("expanded_text", hit)
            self.assertNotIn("expanded_ids", hit)
            span = to_span(hit)
            self.assertNotIn("expanded_text", span)
            self.assertEqual(
                to_span_ref(hit).keys() <= {"id", "source", "path", "page", "score"},
                True,
            )

    def test_thin_txt_expand_does_not_invent_section(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), chunk_size=40, chunk_overlap=0)
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "note.txt").write_text(
                "First paragraph about lockout tagout.\n\n"
                "Second paragraph about startup after work.",
                encoding="utf-8",
            )
            store = LanceStore(settings.lance_dir, settings.collection_name)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            mill = Mill(settings)
            mill._store = store
            rows = store.spans_for_source(
                str((settings.raw_docs_dir / "note.txt").resolve())
            )
            self.assertGreaterEqual(len(rows), 2)
            hit = mill.resolve([str(rows[0]["id"])], expand=True)[0]
            self.assertEqual(hit["headings"], [])
            self.assertEqual(hit["expanded_text"], hit["text"])
            self.assertEqual(hit["expanded_ids"], [hit["id"]])
            neighbor = next(row["text"] for row in rows if row["id"] != hit["id"])
            self.assertNotIn(neighbor, hit["expanded_text"])

    def test_structured_pdf_expand_stops_at_next_heading(self) -> None:
        register_reader(_SectionPdfReader())
        try:
            with tempfile.TemporaryDirectory() as tmp:
                settings = replace(
                    _temp_settings(Path(tmp)),
                    readers=("expandpdf",),
                    readers_disable=(),
                    pdf_reader_fallback="",
                    chunk_size=90,
                    chunk_overlap=10,
                )
                pdf = settings.raw_docs_dir / "manual.pdf"
                pdf.write_bytes(b"%PDF-1.4\n")
                store = LanceStore(settings.lance_dir, settings.collection_name)
                Ingestor(
                    settings, embeddings=_StubEmbeddings(), store=store
                ).run(rebuild=True)
                rows = store.spans_for_source(str(pdf.resolve()))
                self.assertGreaterEqual(len(rows), 2)
                clause = next(
                    row for row in rows if "CLAUSE_LOCKOUT" in row["text"]
                )
                mill = Mill(settings)
                mill._store = store
                plain = mill.resolve([clause["id"]])[0]
                self.assertNotIn("expanded_text", plain)
                expanded = mill.resolve([clause["id"]], expand=True)[0]
                self.assertEqual(expanded["text"], plain["text"])
                self.assertGreater(
                    len(expanded["expanded_text"]), len(expanded["text"])
                )
                self.assertIn("QUALIFIER_LOCKOUT", expanded["expanded_text"])
                self.assertNotIn("STARTUP_ONLY", expanded["expanded_text"])
                self.assertIn(clause["id"], expanded["expanded_ids"])
                span = to_span(expanded)
                self.assertEqual(span["expanded_text"], expanded["expanded_text"])
                self.assertNotIn("expanded_text", to_span_ref(expanded))
                tight = replace(settings, expand_max_chars=len(clause["text"]))
                mill_tight = Mill(tight)
                mill_tight._store = store
                capped = mill_tight.resolve([clause["id"]], expand=True)[0]
                self.assertEqual(capped["expanded_ids"], [clause["id"]])
                self.assertEqual(capped["expanded_text"], clause["text"])
                via_arg = mill.resolve(
                    [clause["id"]], expand=True, expand_budget=len(clause["text"])
                )[0]
                self.assertEqual(via_arg["expanded_ids"], [clause["id"]])
        finally:
            unregister_reader("expandpdf")


class ExpandCliTests(unittest.TestCase):
    def test_resolve_json_default_and_expand_flag(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            mill = Mill(settings)
            mill.resolve = MagicMock(  # type: ignore[method-assign]
                return_value=[
                    {
                        "id": "deadbeefcafebabe",
                        "text": "LOTO isolates energy.",
                        "headings": ["Lockout"],
                        "metadata": {"source": "/raw/osha.pdf", "page": 2},
                    }
                ]
            )
            report = WarmupReport(index_ok=True)
            with patch("app.cli.open_mill", return_value=(mill, report)):
                plain = runner.invoke(app, ["resolve", "deadbeefcafebabe", "--json"])
                mill.resolve.return_value = [
                    {
                        "id": "deadbeefcafebabe",
                        "text": "LOTO isolates energy.",
                        "headings": ["Lockout"],
                        "expanded_text": "If energized, lock out. LOTO isolates energy.",
                        "expanded_ids": ["aaa", "deadbeefcafebabe"],
                        "metadata": {"source": "/raw/osha.pdf", "page": 2},
                    }
                ]
                expanded = runner.invoke(
                    app, ["resolve", "deadbeefcafebabe", "--json", "--expand"]
                )
        self.assertEqual(plain.exit_code, 0, plain.output)
        self.assertEqual(expanded.exit_code, 0, expanded.output)
        mill.resolve.assert_any_call(["deadbeefcafebabe"], expand=False)
        mill.resolve.assert_any_call(["deadbeefcafebabe"], expand=True)
        plain_payload = json.loads(plain.stdout)
        self.assertNotIn("expanded_text", plain_payload["spans"][0])
        expanded_payload = json.loads(expanded.stdout)
        self.assertEqual(
            expanded_payload["spans"][0]["expanded_text"],
            "If energized, lock out. LOTO isolates energy.",
        )


if __name__ == "__main__":
    unittest.main()
