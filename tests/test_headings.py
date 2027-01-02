"""Phase 6: heading breadcrumbs on stored spans and resolve()."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from grain.ingest import Ingestor, headings_for_chunk
from grain.readers import MillDocument, MillItem, register_reader, unregister_reader
from grain.readers.review import save_review, set_file_review, ReaderReview
from grain.spans import to_span, to_span_ref
from grain.store import open_store_for_write
from grain.structure import (
    active_sidecar_path,
    sidecar_flour_digest,
    write_active_sidecar,
)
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


class _AltHeadingPdfReader(_HeadingPdfReader):
    id = "headingpdf-b"


def _applied_digest_matches(settings, source) -> bool:
    path = active_sidecar_path(settings, source)
    if not path.is_file():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    stored = str(payload.get("applied_digest") or "")
    return bool(stored) and stored == sidecar_flour_digest(payload)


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
            store = open_store_for_write(settings)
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
                store = open_store_for_write(settings)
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
                    set(ref)
                    <= {"id", "source", "path", "page", "score", "source_key", "corpus_id"},
                    True,
                )
        finally:
            unregister_reader("headingpdf")

    def test_sidecar_metadata_refresh_without_embedding(self) -> None:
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
            store = open_store_for_write(settings)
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
            rows_after = list(store.iter_spans())
            self.assertEqual(
                {row["id"] for row in rows_before}, {row["id"] for row in rows_after}
            )
            self.assertTrue(all(row["headings"] == ["Corrected"] for row in rows_after))
            self.assertTrue(all(row["role"] == "steps" for row in rows_after))

    def test_matching_sidecar_skips_without_reread(self) -> None:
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
            store = open_store_for_write(settings)
            embeddings = _StubEmbeddings()
            ingestor = Ingestor(settings, embeddings=embeddings, store=store)
            ingestor.run()
            write_active_sidecar(settings, reader.read(pdf))
            with (
                patch.object(reader, "read", side_effect=AssertionError("unexpected reader call")) as read,
                patch.object(embeddings, "embed_documents", wraps=embeddings.embed_documents) as embed,
            ):
                self.assertEqual(ingestor.run(), 0)
                read.assert_not_called()
                embed.assert_not_called()
            self.assertTrue(_applied_digest_matches(settings, pdf))

    def test_prefer_change_stamps_the_new_reader_sidecar(self) -> None:
        first = _HeadingPdfReader()
        second = _AltHeadingPdfReader()
        register_reader(first)
        register_reader(second)
        self.addCleanup(unregister_reader, first.id)
        self.addCleanup(unregister_reader, second.id)
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(
                _temp_settings(Path(tmp)),
                readers=(first.id, second.id),
                pdf_reader_fallback="",
            )
            pdf = settings.raw_docs_dir / "manual.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            store = open_store_for_write(settings)
            embeddings = _StubEmbeddings()
            Ingestor(settings, embeddings=embeddings, store=store).run()
            old_path = active_sidecar_path(settings, pdf)
            self.assertTrue(_applied_digest_matches(settings, pdf))
            review = ReaderReview()
            set_file_review(
                review,
                pdf,
                prefer=second.id,
                raw_docs_dir=settings.raw_docs_dir,
            )
            save_review(review, settings)
            Ingestor(settings, embeddings=embeddings, store=store).run()
            new_path = active_sidecar_path(settings, pdf)
            self.assertNotEqual(new_path, old_path)
            self.assertEqual(
                json.loads(new_path.read_text(encoding="utf-8"))["reader_id"],
                second.id,
            )
            self.assertTrue(_applied_digest_matches(settings, pdf))
            with patch.object(
                second, "read", side_effect=AssertionError("unexpected reader call")
            ) as read:
                self.assertEqual(
                    Ingestor(settings, embeddings=embeddings, store=store).run(),
                    0,
                )
                read.assert_not_called()

    def test_rebuild_stamps_the_written_sidecar(self) -> None:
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
            store = open_store_for_write(settings)
            embeddings = _StubEmbeddings()
            Ingestor(settings, embeddings=embeddings, store=store).run()
            Ingestor(settings, embeddings=embeddings, store=store).run(rebuild=True)
            self.assertTrue(_applied_digest_matches(settings, pdf))

    def test_identical_metadata_does_not_create_new_span_table_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)))
            settings.raw_docs_dir.mkdir(parents=True)
            source = settings.raw_docs_dir / "manual.pdf"
            source.write_bytes(b"%PDF-1.4")
            store = open_store_for_write(settings)
            import json
            from grain.store.corpus import corpus_stamp

            store.write_stamp(json.dumps(corpus_stamp(settings), sort_keys=True))
            chunk = {
                "id": "same",
                "chunk": "Shared text.",
                "path": str(source.resolve()),
                "page_number": 1,
                "ordinal": 0,
                "role": "body",
                "headings": ["Scope"],
            }
            store.upsert([chunk], [[1.0, 0.0]])
            table = store._open_table()
            self.assertIsNotNone(table)
            assert table is not None
            with store.ingest_session(settings, rebuild=False):
                table = store._open_table()
                assert table is not None
                version = table.version
                self.assertEqual(store.refresh_span_metadata([chunk]), {"same"})
                table = store._open_table()
                assert table is not None
                self.assertEqual(table.version, version)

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
