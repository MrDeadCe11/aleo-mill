"""Phase 6: heading breadcrumbs on stored spans and resolve()."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from grain.ingest import Ingestor, headings_for_chunk
from grain.readers import MillDocument, MillItem, register_reader, unregister_reader
from grain.spans import to_span, to_span_ref
from grain.store import LanceStore
from grain.structure import read_active_sidecar_payload, write_active_sidecar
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
                self.assertEqual(
                    set(ref) <= {"id", "source", "path", "page", "score"},
                    True,
                )
        finally:
            unregister_reader("headingpdf")

    def test_incremental_ingest_repairs_legacy_metadata_without_embedding(self) -> None:
        reader = _HeadingPdfReader()
        register_reader(reader)
        self.addCleanup(unregister_reader, reader.id)
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(
                _temp_settings(Path(tmp)),
                readers=(reader.id,),
                pdf_reader_fallback="",
            )
            pdf = settings.raw_docs_dir / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            store = LanceStore(settings.lance_dir, settings.collection_name)
            embeddings = _StubEmbeddings()
            ingestor = Ingestor(settings, embeddings=embeddings, store=store)
            ingestor.run()
            rows_before = list(store.iter_spans())
            self.assertTrue(rows_before)
            self.assertTrue(
                all(row["headings"] == ["Safety", "Lockout procedure"] for row in rows_before)
            )

            old_doc = reader.read(pdf)
            corrected_doc = replace(
                old_doc,
                items=tuple(replace(item, headings=("Corrected",)) for item in old_doc.items),
            )
            write_active_sidecar(settings, corrected_doc)
            with (
                patch.object(reader, "read", side_effect=AssertionError("unexpected reader call")) as read,
                patch.object(embeddings, "embed_documents", wraps=embeddings.embed_documents) as embed,
                patch("grain.ingest.infer_role", return_value="steps"),
            ):
                self.assertEqual(ingestor.run(), 0)
                self.assertEqual(ingestor.run(), 0)
                read.assert_not_called()
                embed.assert_not_called()
            self.assertTrue(read_active_sidecar_payload(settings, pdf)["span_metadata_synced"])
            rows_after = list(store.iter_spans())
            self.assertEqual(
                {row["id"] for row in rows_before}, {row["id"] for row in rows_after}
            )
            self.assertTrue(all(row["headings"] == ["Corrected"] for row in rows_after))
            self.assertTrue(all(row["role"] == "steps" for row in rows_after))

    def test_unmarked_sidecar_is_stamped_when_metadata_already_matches(self) -> None:
        reader = _HeadingPdfReader()
        register_reader(reader)
        self.addCleanup(unregister_reader, reader.id)
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(
                _temp_settings(Path(tmp)),
                readers=(reader.id,),
                pdf_reader_fallback="",
            )
            pdf = settings.raw_docs_dir / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            store = LanceStore(settings.lance_dir, settings.collection_name)
            embeddings = _StubEmbeddings()
            ingestor = Ingestor(settings, embeddings=embeddings, store=store)
            ingestor.run()
            write_active_sidecar(settings, reader.read(pdf))
            self.assertNotIn(
                "span_metadata_synced",
                read_active_sidecar_payload(settings, pdf),
            )
            with (
                patch.object(reader, "read", side_effect=AssertionError("unexpected reader call")) as read,
                patch.object(embeddings, "embed_documents", wraps=embeddings.embed_documents) as embed,
            ):
                self.assertEqual(ingestor.run(), 0)
                read.assert_not_called()
                embed.assert_not_called()
            self.assertTrue(read_active_sidecar_payload(settings, pdf)["span_metadata_synced"])

    def test_identical_metadata_does_not_create_new_span_table_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LanceStore(Path(tmp), "corpus")
            chunk = {
                "id": "same",
                "chunk": "Shared text.",
                "path": "/tmp/manual.pdf",
                "page_number": 1,
                "ordinal": 0,
                "role": "body",
                "headings": ["Scope"],
            }
            store.upsert([chunk], [[1.0, 0.0]])
            table = store._open_table()
            self.assertIsNotNone(table)
            assert table is not None
            version = table.version
            self.assertEqual(store.refresh_span_metadata([chunk]), {"same"})
            self.assertEqual(table.version, version)

    def test_metadata_refresh_migrates_legacy_span_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LanceStore(Path(tmp), "corpus")
            chunk = {
                "id": "same",
                "chunk": "Shared text.",
                "path": "/tmp/manual.pdf",
                "page_number": 1,
                "ordinal": 0,
                "role": "steps",
                "headings": ["Scope"],
            }
            store.upsert([chunk], [[1.0, 0.0]])
            table = store._open_table()
            assert table is not None
            # An older Lance table may not have one or both metadata columns.
            table.drop_columns(["role", "headings"])
            self.assertEqual(store.refresh_span_metadata([chunk]), {"same"})
            resolved = store.resolve(["same"])[0]
            self.assertEqual(resolved["headings"], ["Scope"])
            self.assertEqual(resolved["metadata"]["role"], "steps")
            self.assertEqual(store.refresh_span_metadata([{**chunk, "headings": []}]), {"same"})
            self.assertEqual(store.resolve(["same"])[0]["headings"], [])
            self.assertEqual(store.upsert([{**chunk, "id": "new"}], [[0.0, 1.0]]), 1)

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
