"""Phase 6: heading breadcrumbs on stored spans and resolve()."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from grain.ingest import Ingestor, headings_for_chunk
from grain.readers import MillDocument, MillItem, register_reader, unregister_reader
from grain.spans import to_span, to_span_ref
from grain.store import LanceStore
from tests.test_reader_review import _StubEmbeddings, _temp_settings
from tests.test_store import _FakeEmbeddings, _settings


class _HeadingPdfReader:
    extensions = frozenset({".pdf"})
    id = "headingpdf"

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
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
                    text="Isolate every energy source before servicing the mixer.",
                    headings=("Safety", "Lockout procedure"),
                    locator=1,
                ),
            ),
        )


class HeadingBreadcrumbTests(unittest.TestCase):
    def test_headings_for_chunk_uses_reader_crumb_and_thin_empty(self) -> None:
        items = (
            MillItem(
                kind="heading",
                text="Lockout procedure",
                headings=("Safety", "Lockout procedure"),
                locator=1,
            ),
            MillItem(
                kind="paragraph",
                text="Isolate every energy source before servicing the mixer.",
                headings=("Safety", "Lockout procedure"),
                locator=1,
            ),
        )
        self.assertEqual(
            headings_for_chunk(
                "Isolate every energy source before servicing the mixer.",
                items,
                1,
            ),
            ["Safety", "Lockout procedure"],
        )
        thin = (
            MillItem(kind="paragraph", text="Flat page text only.", headings=(), locator=1),
        )
        self.assertEqual(headings_for_chunk("Flat page text only.", thin, 1), [])

    def test_thin_txt_resolve_returns_empty_headings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "note.txt"
            doc.write_text(
                "OSHA 29 CFR 1910.147 requires lockout tagout before servicing.",
                encoding="utf-8",
            )
            store = LanceStore(settings.lance_dir, settings.collection_name)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            rows = list(store.iter_spans())
            self.assertTrue(rows)
            span_id = str(rows[0]["id"])
            resolved = store.resolve([span_id])
            self.assertEqual(resolved[0]["headings"], [])
            self.assertEqual(to_span(resolved[0])["headings"], [])
            self.assertNotIn("headings", to_span_ref(resolved[0]))

    def test_structured_reader_headings_roundtrip_on_resolve(self) -> None:
        register_reader(_HeadingPdfReader())
        try:
            with tempfile.TemporaryDirectory() as tmp:
                settings = replace(
                    _temp_settings(Path(tmp)),
                    readers=("headingpdf",),
                    readers_disable=(),
                    pdf_reader_fallback="",
                )
                pdf = settings.raw_docs_dir / "manual.pdf"
                pdf.write_bytes(b"%PDF-1.4\n")
                store = LanceStore(settings.lance_dir, settings.collection_name)
                Ingestor(
                    settings, embeddings=_StubEmbeddings(), store=store
                ).run(rebuild=True)
                rows = list(store.iter_spans())
                self.assertTrue(rows)
                resolved = store.resolve([str(rows[0]["id"])])
                self.assertEqual(
                    resolved[0]["headings"],
                    ["Safety", "Lockout procedure"],
                )
                span = to_span(resolved[0])
                self.assertEqual(span["headings"], ["Safety", "Lockout procedure"])
                self.assertIn("text", span)
                ref = to_span_ref(resolved[0])
                self.assertNotIn("headings", ref)
                self.assertEqual(set(ref) <= {"id", "source", "page", "score"}, True)
        finally:
            unregister_reader("headingpdf")

    def test_query_spanref_omits_headings_even_when_hit_has_them(self) -> None:
        hit = {
            "id": "deadbeefcafebabe",
            "text": "Isolate every energy source.",
            "headings": ["Safety", "Lockout procedure"],
            "metadata": {
                "source": "/raw/manual.pdf",
                "page": 1,
                "headings": ["Safety", "Lockout procedure"],
            },
            "cosine": 0.91,
        }
        ref = to_span_ref(hit)
        self.assertEqual(ref["id"], "deadbeefcafebabe")
        self.assertNotIn("headings", ref)
        self.assertNotIn("text", ref)
        self.assertEqual(
            to_span(hit)["headings"],
            ["Safety", "Lockout procedure"],
        )


if __name__ == "__main__":
    unittest.main()
