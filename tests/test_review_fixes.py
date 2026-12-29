"""Regression tests for the post-Phase-7 review fixes."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from app.cli import app
from grain.compare import compare_words
from grain.ingest import (
    Ingestor,
    pack_blocks,
    pack_structure_items,
    page_structure_items,
    split_table_chunks,
)
from grain.readers import MillDocument, MillItem, read_mill_document, register_reader, unregister_reader
from grain.readers.review import ReaderReview, resolve_review_key
from grain.store import open_store_for_write
from grain.structure import structure_root
from mill.evidence import EvidenceStore, filter_score
from tests.test_cli import _settings as _cli_settings
from tests.test_store import _FakeEmbeddings, _settings


class ReviewFixTests(unittest.TestCase):
    def test_store_import_does_not_cycle_through_needles(self) -> None:
        from grain.store import LanceStore as DirectStore

        self.assertTrue(DirectStore)

    def test_fts_hits_use_bm25_not_needle_score(self) -> None:
        store = EvidenceStore()
        ids = store.add_hits(
            [
                {
                    "id": "fts1",
                    "text": "Lockout tagout isolates hazardous energy sources.",
                    "metadata": {"source": "a.pdf", "page": 1, "role": "body"},
                    "bm25": 2.0,
                },
                {
                    "id": "needle1",
                    "text": "Lockout tagout isolates hazardous energy sources.",
                    "metadata": {"source": "a.pdf", "page": 1, "role": "body"},
                    "needle": True,
                },
            ]
        )
        fts_score = filter_score(ids[0], store, "unrelated query")
        needle_score = filter_score(ids[1], store, "unrelated query")
        self.assertLess(fts_score, 1.0)
        self.assertEqual(needle_score, 1.0)
        self.assertGreater(needle_score, fts_score)

    def test_oversized_paragraph_and_mineru_table_split(self) -> None:
        para = "Lockout procedure text. " * 140
        self.assertGreater(len(para), 400)
        chunks = pack_blocks([para], size=400, overlap=0)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 400 for chunk in chunks))

        rows = ["| Step | Action |"] + [
            f"| {i} | Isolate energy source number {i} before work |" for i in range(1, 40)
        ]
        table = "\n".join(rows)
        self.assertGreater(len(table), 400)
        table_chunks = split_table_chunks(table, size=400)
        self.assertGreater(len(table_chunks), 1)
        for chunk in table_chunks:
            self.assertTrue(chunk.startswith("| Step | Action |"))

        items = (
            MillItem(
                kind="heading",
                text="Safety Rule",
                headings=("Safety Rule",),
                locator=1,
            ),
            MillItem(
                kind="paragraph",
                text=para,
                headings=("Safety Rule",),
                locator=1,
            ),
        )
        packed = pack_structure_items(items, size=400)
        self.assertGreater(len(packed), 1)
        self.assertTrue(packed[0][0].startswith("Safety Rule"))
        self.assertNotEqual(packed[0][0].strip(), "Safety Rule")

    def test_page_items_drop_stripped_running_headers(self) -> None:
        items = (
            MillItem(
                kind="paragraph",
                text="OSHA 1910\nLock the disconnect before opening the guard.",
                headings=(),
                locator=1,
            ),
            MillItem(
                kind="paragraph",
                text="Keep the key in the lockbox.",
                headings=(),
                locator=1,
            ),
        )
        kept = page_structure_items(
            items,
            1,
            "Lock the disconnect before opening the guard.\n\nKeep the key in the lockbox.",
            stripped_running=("OSHA 1910",),
        )
        texts = [item.text for item in kept]
        self.assertEqual(len(kept), 2)
        self.assertNotIn("OSHA 1910", texts[0])
        self.assertIn("Lock the disconnect", texts[0])

    def test_compare_words_keep_unicode_letters(self) -> None:
        words = compare_words("Café naïve résumé 安全")
        self.assertIn("café", words)
        self.assertIn("naïve", words)
        self.assertIn("安全", words)

    def test_review_key_refuses_ambiguous_basename(self) -> None:
        review = ReaderReview()
        review.files["osha/manual.pdf"] = object()  # type: ignore[assignment]
        review.files["niosh/manual.pdf"] = object()  # type: ignore[assignment]
        self.assertIsNone(
            resolve_review_key(review, "/corpus/other/manual.pdf")
        )
        self.assertEqual(
            resolve_review_key(review, "/data/raw/osha/manual.pdf"),
            "osha/manual.pdf",
        )

        legacy = ReaderReview()
        legacy.files["manual.pdf"] = object()  # type: ignore[assignment]
        self.assertEqual(
            resolve_review_key(legacy, "/data/raw/manual.pdf"),
            "manual.pdf",
        )

    def test_status_does_not_delete_orphan_sidecars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _cli_settings(root)
            settings.raw_docs_dir.mkdir(parents=True)
            settings.lance_dir.mkdir(parents=True)
            from grain.store import init_corpus

            init_corpus(settings)
            orphan_dir = structure_root(settings)
            orphan_dir.mkdir(parents=True, exist_ok=True)
            orphan = orphan_dir / "deadbeefdeadbeef.json"
            orphan.write_text(
                json.dumps({"source": "/missing/gone.pdf", "items": []}) + "\n",
                encoding="utf-8",
            )
            runner = CliRunner()
            with patch("app.cli.load_settings", return_value=settings):
                result = runner.invoke(app, ["status", "--json"])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertTrue(orphan.is_file())

    def test_ingest_stops_after_first_nonempty_pdf_reader(self) -> None:
        ran: list[str] = []

        class _Ok:
            extensions = frozenset({".pdf"})

            def __init__(self, reader_id: str) -> None:
                self.id = reader_id

            def available(self) -> bool:
                return True

            def read(self, path: Path) -> MillDocument:
                ran.append(self.id)
                return MillDocument(
                    source=str(path),
                    reader_id=self.id,
                    locator_type="page",
                    items=(MillItem(kind="paragraph", text=f"{self.id} text"),),
                )

            def unload(self) -> None:
                ran.append(f"{self.id}-unload")

        register_reader(_Ok("stop_a"))
        register_reader(_Ok("stop_b"))
        self.addCleanup(unregister_reader, "stop_a")
        self.addCleanup(unregister_reader, "stop_b")
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "doc.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            doc = read_mill_document(
                pdf,
                readers_raw=".pdf:stop_a,stop_b",
                disable_raw="",
                fallback="none",
            )
        self.assertEqual(doc.reader_id, "stop_a")
        self.assertEqual(ran, ["stop_a", "stop_a-unload"])
        self.assertEqual(doc.readers_ran, ("stop_a",))

    def test_heading_backfill_reprocesses_later_files(self) -> None:
        reads: list[str] = []

        def reader(path: Path) -> list[dict]:
            reads.append(path.name)
            return [
                {
                    "path": str(path),
                    "page_number": 1,
                    "content": f"{path.stem} lockout tagout energy isolation procedure.",
                }
            ]

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "a.txt").write_text("alpha lockout", encoding="utf-8")
            (settings.raw_docs_dir / "b.txt").write_text("bravo lockout", encoding="utf-8")
            store = open_store_for_write(settings)
            ingestor = Ingestor(
                settings,
                reader=reader,
                embeddings=_FakeEmbeddings(),
                store=store,
            )
            self.assertGreater(ingestor.run(rebuild=True), 0)
            reads.clear()
            store.needs_heading_backfill = lambda: True  # type: ignore[method-assign]
            ingestor.run()
            self.assertEqual(sorted(reads), ["a.txt", "b.txt"])

    def test_skip_unchanged_after_headings_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "note.txt"
            doc.write_text(
                "OSHA 29 CFR 1910.147 requires lockout tagout before servicing.",
                encoding="utf-8",
            )
            store = open_store_for_write(settings)
            ingestor = Ingestor(
                settings, embeddings=_FakeEmbeddings(), store=store
            )
            self.assertGreater(ingestor.run(), 0)
            self.assertEqual(ingestor.run(), 0)

    def test_finalize_ingest_prunes_lancedb_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), ingest_batch_size=1)
            settings.raw_docs_dir.mkdir(parents=True)
            for i in range(6):
                (settings.raw_docs_dir / f"doc{i}.txt").write_text(
                    f"OSHA 29 CFR 1910.147 lockout tagout document {i}.",
                    encoding="utf-8",
                )
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                rebuild=True
            )
            spans_tbl = store._open_table()
            self.assertIsNotNone(spans_tbl)
            assert spans_tbl is not None
            self.assertEqual(len(spans_tbl.list_versions()), 1)
            files_tbl = getattr(store, "_open_files", lambda: None)()
            needles_tbl = getattr(store, "_open_needles", lambda: None)()
            if files_tbl is not None:
                self.assertEqual(len(files_tbl.list_versions()), 1)
            if needles_tbl is not None:
                self.assertEqual(len(needles_tbl.list_versions()), 1)
            meta_tbl = getattr(store, "_open_meta", lambda: None)()
            if meta_tbl is not None:
                self.assertEqual(len(meta_tbl.list_versions()), 1)

    def test_batch_ingest_keeps_reader_loaded_across_files_and_unloads_once(self) -> None:
        events: list[str] = []

        class _ReusePdf:
            extensions = frozenset({".pdf"})
            id = "reusepdf"

            def available(self) -> bool:
                return True

            def read(self, path: Path) -> MillDocument:
                events.append(f"read:{path.name}")
                return MillDocument(
                    source=str(path.resolve()),
                    reader_id=self.id,
                    locator_type="page",
                    items=(
                        MillItem(
                            kind="paragraph",
                            text=f"Lockout energy isolation for {path.stem}.",
                        ),
                    ),
                )

            def unload(self) -> None:
                events.append("unload")

        register_reader(_ReusePdf())
        self.addCleanup(unregister_reader, "reusepdf")
        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(
                _settings(Path(tmp)),
                readers=("reusepdf",),
                readers_disable=(),
                pdf_reader_fallback="none",
            )
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "a.pdf").write_bytes(b"%PDF-1.4\n%a\n")
            (settings.raw_docs_dir / "b.pdf").write_bytes(b"%PDF-1.4\n%b\n")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                rebuild=True
            )
        self.assertEqual(events, ["read:a.pdf", "read:b.pdf", "unload"])
