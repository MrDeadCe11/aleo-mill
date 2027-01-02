"""Regression tests for stamp gate, shared needles, duplicate drift, diversity."""

from __future__ import annotations

import math
import multiprocessing
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import patch

from grain.ingest import Ingestor, StampMismatchError, corpus_coverage
from grain.needles import (
    NeedleOverrides,
    apply_needles,
    discover_needles,
    write_discovered,
)
from grain.retrieve import retrieve
from grain.readers import MillDocument, MillItem, register_reader, unregister_reader
from grain.store import (
    MANIFEST_STATUS_DUPLICATE,
    MANIFEST_STATUS_FAILED,
    MANIFEST_STATUS_OK,
    open_store_for_write,
)
from grain.structure import active_sidecar_path, structure_root
from mill.config import Settings
from mill.evidence import EvidenceStore, filter_candidates
from grain.hygiene import diversify_ids_by_source


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class _FakeEmbeddings:
    def __init__(self, vec: list[float] | None = None) -> None:
        self.vec = vec or [1.0, 0.0, 0.0, 0.0]
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += len(texts)
        return [_unit(self.vec) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return _unit(self.vec)


def _settings(root: Path, **kw) -> Settings:
    base = dict(
        openai_base_url="http://127.0.0.1:9/v1",
        openai_api_key="local",
        llm_model="test",
        embedding_model="fake-embed",
        raw_docs_dir=root / "raw",
        lance_dir=root / "lance",
        store_backend="lance",
        collection_name="corpus",
        top_k=3,
        min_cosine=0.0,
        chunk_size=80,
        chunk_overlap=0,
        llm_temperature=0.0,
        llm_max_tokens=128,
        llm_thinking_budget=None,
        context_window=2048,
        allow_external_calls=False,
        embedding_refresh=False,
        retrieve_max_per_source=3,
        language_packs=("en",),
        context_packs=("base", "industrial"),
    )
    base.update(kw)
    return Settings(**base)


class _SlowPdf:
    extensions = frozenset({".pdf"})
    id = "ingest-slow"

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
        path.with_suffix(".pid").write_text(str(os.getpid()), encoding="utf-8")
        Event().wait(25)
        return MillDocument(
            source=str(path),
            reader_id=self.id,
            locator_type="page",
            items=(MillItem(kind="paragraph", text="slow", locator=1),),
        )


class IngestFixTests(unittest.TestCase):
    def test_stamp_mismatch_refuses_without_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "a.txt").write_text(
                "Pump P-104B requires LOTO.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            emb_a = _FakeEmbeddings([1.0, 0.0, 0.0, 0.0])
            Ingestor(settings, embeddings=emb_a, store=store).run()
            prior_stamp = store.read_stamp()
            self.assertIsNotNone(prior_stamp)

            settings_b = replace(settings, embedding_model="other-model")
            emb_b = _FakeEmbeddings([0.0, 1.0, 0.0, 0.0])
            with self.assertRaises(StampMismatchError):
                Ingestor(settings_b, embeddings=emb_b, store=store).run()
            self.assertEqual(emb_b.calls, 0)
            self.assertEqual(store.read_stamp(), prior_stamp)
            # Stale vectors still match model-A, not model-B.
            hit = store.vector_search(_unit([0.0, 1.0, 0.0, 0.0]), k=1, min_cosine=-1.0)[0]
            self.assertLess(hit["cosine"], 0.5)

            # Rebuild under new settings succeeds and restamps.
            ingestor_b = Ingestor(settings_b, embeddings=emb_b, store=store)
            written = ingestor_b.run(rebuild=True)
            self.assertGreaterEqual(written, 1)
            self.assertEqual(store.read_stamp(), ingestor_b._stamp)
            hit = store.vector_search(_unit([0.0, 1.0, 0.0, 0.0]), k=1, min_cosine=-1.0)[0]
            self.assertGreater(hit["cosine"], 0.99)

    def test_llm_stages_change_does_not_require_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "a.txt").write_text(
                "Pump P-104B requires LOTO.", encoding="utf-8"
            )
            store = open_store_for_write(settings)
            emb = _FakeEmbeddings()
            Ingestor(settings, embeddings=emb, store=store).run()
            prior = store.read_stamp()
            settings_b = replace(settings, llm_stages=("rewrite",))
            emb2 = _FakeEmbeddings()
            written = Ingestor(settings_b, embeddings=emb2, store=store).run()
            self.assertEqual(written, 0)
            self.assertEqual(emb2.calls, 0)
            self.assertEqual(store.read_stamp(), prior)

    def test_failed_retries_and_ok_fail_wipes_spans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, chunk_size=400)
            settings.raw_docs_dir.mkdir(parents=True)
            path = settings.raw_docs_dir / "doc.txt"
            path.write_text("OSHA 1910.147 lockout.", encoding="utf-8")
            store = open_store_for_write(settings)
            emb = _FakeEmbeddings()

            def ok_reader(p: Path) -> list[dict]:
                return [
                    {
                        "path": str(p.resolve()),
                        "page_number": 1,
                        "content": p.read_text(encoding="utf-8"),
                    }
                ]

            def boom_reader(p: Path) -> list[dict]:
                raise RuntimeError("boom")

            # Failed on first pass, then retries when reader recovers.
            Ingestor(settings, embeddings=emb, store=store, reader=boom_reader).run()
            entry = store.get_manifest(str(path.resolve()))
            self.assertEqual(entry and entry.status, "failed")

            written = Ingestor(
                settings, embeddings=emb, store=store, reader=ok_reader
            ).run()
            self.assertGreaterEqual(written, 1)
            self.assertTrue(store.needle_search(["1910.147"], limit=5))

            # Content change + read failure wipes prior ok spans (no stale hits).
            path.write_text("OSHA 1910.147 revised lockout.", encoding="utf-8")
            Ingestor(settings, embeddings=emb, store=store, reader=boom_reader).run()
            entry = store.get_manifest(str(path.resolve()))
            self.assertEqual(entry and entry.status, "failed")
            self.assertEqual(store.needle_search(["1910.147"], limit=5), [])
            self.assertEqual(store.count(), 0)

    def test_reingest_keeps_applied_layer2_and_include_needles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, chunk_size=400)
            settings.raw_docs_dir.mkdir(parents=True)
            for name in ("a", "b", "c"):
                (settings.raw_docs_dir / f"{name}.txt").write_text(
                    f"Doc {name}. Work at Bay 4 near North Boiler. Perform lockout tagout.",
                    encoding="utf-8",
                )
            for name in "defghijklmnop":
                (settings.raw_docs_dir / f"{name}.txt").write_text(
                    f"Unrelated filler text number {name}.",
                    encoding="utf-8",
                )
            store = open_store_for_write(settings)
            emb = _FakeEmbeddings()
            Ingestor(settings, embeddings=emb, store=store).run()
            write_discovered(settings, discover_needles(store))
            overrides = NeedleOverrides(
                include=[
                    {
                        "raw": "lockout tagout",
                        "key": "loto",
                        "kind": "custom",
                        "aliases": [],
                    }
                ],
                exclude=set(),
                aliases={"lockout tagout": "loto"},
            )
            apply_needles(store, settings, overrides=overrides)
            before_bay = {
                Path(h["metadata"]["source"]).name
                for h in store.needle_search(["bay 4"], limit=20)
            }
            before_loto = {
                Path(h["metadata"]["source"]).name
                for h in store.needle_search(["loto"], limit=20)
            }
            self.assertIn("a.txt", before_bay)
            self.assertIn("a.txt", before_loto)

            (settings.raw_docs_dir / "a.txt").write_text(
                "Doc a rev2. Work at Bay 4 near North Boiler. Perform lockout tagout.",
                encoding="utf-8",
            )
            Ingestor(settings, embeddings=emb, store=store).run()
            after_bay = {
                Path(h["metadata"]["source"]).name
                for h in store.needle_search(["bay 4"], limit=20)
            }
            after_loto = {
                Path(h["metadata"]["source"]).name
                for h in store.needle_search(["loto"], limit=20)
            }
            self.assertIn("a.txt", after_bay)
            self.assertIn("a.txt", after_loto)

    def test_duplicate_reingests_when_canonical_drifts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, chunk_size=400)
            settings.raw_docs_dir.mkdir(parents=True)
            a = settings.raw_docs_dir / "a.txt"
            b = settings.raw_docs_dir / "b.txt"
            a.write_text("Original clause: torque flange to 45 Nm.", encoding="utf-8")
            b.write_text("Original clause: torque flange to 45 Nm.", encoding="utf-8")
            store = open_store_for_write(settings)
            emb = _FakeEmbeddings()
            Ingestor(settings, embeddings=emb, store=store).run()

            a_entry = store.get_manifest(str(a.resolve()))
            b_entry = store.get_manifest(str(b.resolve()))
            self.assertEqual(a_entry and a_entry.status, MANIFEST_STATUS_OK)
            self.assertEqual(b_entry and b_entry.status, MANIFEST_STATUS_DUPLICATE)

            a.write_text("Revised clause: torque flange to 60 Nm.", encoding="utf-8")
            Ingestor(settings, embeddings=emb, store=store).run()

            b_entry = store.get_manifest(str(b.resolve()))
            self.assertEqual(b_entry and b_entry.status, MANIFEST_STATUS_OK)
            hits = store.exact_search("45 Nm", limit=10)
            self.assertTrue(hits)
            self.assertTrue(
                any(Path(h["metadata"]["source"]).name == "b.txt" for h in hits)
            )

    def test_removed_or_changed_canonical_promotes_earlier_duplicate(self):
        for removed in (True, False):
            with self.subTest(removed=removed), tempfile.TemporaryDirectory() as tmp:
                settings = _settings(Path(tmp), chunk_size=400)
                root = settings.raw_docs_dir
                root.mkdir()
                old = root / "z.txt"
                earlier = root / "a.txt"
                original = "Original clause: torque flange to 45 Nm."
                old.write_text(original, encoding="utf-8")
                earlier.write_text(original, encoding="utf-8")
                store = open_store_for_write(settings)
                emb = _FakeEmbeddings()
                Ingestor(settings, paths=[old], embeddings=emb, store=store).run()
                full = Ingestor(settings, embeddings=emb, store=store)
                full.run()
                duplicate = store.get_manifest(str(earlier))
                self.assertEqual(duplicate.status, MANIFEST_STATUS_DUPLICATE)
                self.assertEqual(duplicate.duplicate_of, str(old))

                if removed:
                    old.unlink()
                else:
                    old.write_text("Revised clause: torque flange to 60 Nm.", encoding="utf-8")
                full.run()

                self.assertEqual(store.get_manifest(str(earlier)).status, MANIFEST_STATUS_OK)
                self.assertEqual(
                    [hit["metadata"]["source"] for hit in store.exact_search("45 Nm")],
                    [str(earlier)],
                )
                if removed:
                    self.assertIsNone(store.get_manifest(str(old)))
                    self.assertFalse(active_sidecar_path(settings, old).exists())
                else:
                    self.assertEqual(store.get_manifest(str(old)).status, MANIFEST_STATUS_OK)
                    self.assertTrue(store.exact_search("60 Nm"))

    def test_targeted_ingest_checks_external_canonical_without_reconciling_other_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp), chunk_size=400)
            root = settings.raw_docs_dir
            root.mkdir()
            old, copy, unrelated = (root / name for name in ("old.txt", "copy.txt", "other.txt"))
            for path in (old, copy):
                path.write_text("Original clause: torque flange to 45 Nm.", encoding="utf-8")
            unrelated.write_text("A different indexed manual.", encoding="utf-8")
            store = open_store_for_write(settings)
            emb = _FakeEmbeddings()
            Ingestor(settings, paths=[old, unrelated], embeddings=emb, store=store).run()
            targeted = Ingestor(settings, paths=[copy], embeddings=emb, store=store)
            targeted.run()
            self.assertEqual(store.get_manifest(str(copy)).status, MANIFEST_STATUS_DUPLICATE)

            old.unlink()
            unrelated.unlink()
            targeted.run()
            self.assertEqual(store.get_manifest(str(copy)).status, MANIFEST_STATUS_OK)
            self.assertTrue(store.ids_for_source(str(copy)))
            self.assertIsNotNone(store.get_manifest(str(unrelated)))

    def test_missing_or_unreadable_corpus_does_not_prune_the_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp), chunk_size=400)
            root = settings.raw_docs_dir
            root.mkdir()
            manual = root / "manual.txt"
            manual.write_text("An indexed manual with an important clause.", encoding="utf-8")
            store = open_store_for_write(settings)
            ingest = Ingestor(settings, embeddings=_FakeEmbeddings(), store=store)
            ingest.run()

            def blocked_walk(*args, on_error, **kwargs):
                on_error(PermissionError("cannot scan the corpus"))

            with patch.object(Path, "walk", blocked_walk):
                with self.assertRaises(PermissionError):
                    ingest.run()
            root.rename(root.with_name("unmounted"))
            with self.assertRaises(FileNotFoundError):
                ingest.run()
            from grain.store import CorpusError

            with self.assertRaises(CorpusError):
                store.ids_for_source(str(manual))
            self.assertGreater(store._open_table().count_rows(), 0)
            self.assertTrue(active_sidecar_path(settings, manual).exists())

    def test_empty_full_corpus_removes_spans_needles_manifest_and_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp), chunk_size=400)
            root = settings.raw_docs_dir
            root.mkdir()
            manual = root / "manual.txt"
            manual.write_text("Energy control is governed by OSHA 1910.147.", encoding="utf-8")
            store = open_store_for_write(settings)
            ingest = Ingestor(settings, embeddings=_FakeEmbeddings(), store=store)
            ingest.run()
            self.assertTrue(store.needle_search(["1910.147"]))
            shadow = structure_root(settings) / "reader" / "untracked-shadow.json"
            shadow.parent.mkdir()
            shadow.write_text("{}", encoding="utf-8")

            manual.unlink()
            self.assertEqual(ingest.run(), 0)
            self.assertEqual(store.count(), 0)
            self.assertEqual(store.list_manifest(), [])
            self.assertEqual(store.needle_search(["1910.147"]), [])
            self.assertEqual(corpus_coverage(root, store=store).extra, [])
            self.assertEqual(list(structure_root(settings).rglob("*.json")), [])
            table = store._open_table()
            self.assertIsNotNone(table)
            assert table is not None
            self.assertEqual(table.count_rows(), 0)
            self.assertGreaterEqual(len(table.list_versions()), 1)
            self.assertEqual(list(table.list_indices()), [])
            self.assertEqual(
                store._con.execute("SELECT count(*) FROM documents").fetchone()[0], 0
            )
            self.assertEqual(
                store._con.execute("SELECT count(*) FROM needles").fetchone()[0], 0
            )

    def test_zero_row_span_table_prunes_data_and_rebuilds_fts_on_next_ingest(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp), chunk_size=400)
            root = settings.raw_docs_dir
            root.mkdir()
            manual = root / "manual.txt"
            text = "This manual covers torque and pressure."
            manual.write_text(text, encoding="utf-8")
            store = open_store_for_write(settings)
            ingest = Ingestor(settings, embeddings=_FakeEmbeddings(), store=store)
            ingest.run()
            table_dir = store.path / f"{store.table_name}.lance"
            self.assertTrue(list((table_dir / "data").glob("*.lance")))
            self.assertTrue(store.lexical_search("torque", k=1))

            manual.write_text("", encoding="utf-8")
            ingest.run()
            self.assertEqual(store.count(), 0)
            self.assertGreaterEqual(len(store._open_table().list_versions()), 1)
            self.assertEqual(list(store._open_table().list_indices()), [])

            manual.write_text(text, encoding="utf-8")
            ingest.run()
            self.assertTrue(store.lexical_search("torque", k=1))
            self.assertGreaterEqual(len(store._open_table().list_versions()), 1)

    def test_per_source_cap_does_not_drop_needle_before_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, retrieve_max_per_source=3, top_k=3)
            settings.raw_docs_dir.mkdir(parents=True)
            paras = [
                f"General safety paragraph number {i} about guards and housekeeping."
                for i in range(8)
            ]
            paras.append(
                "Energy control is governed by OSHA 1910.147 for this press line."
            )
            (settings.raw_docs_dir / "manual.txt").write_text(
                "\n\n".join(paras), encoding="utf-8"
            )
            store = open_store_for_write(settings)
            emb = _FakeEmbeddings()
            Ingestor(settings, embeddings=emb, store=store).run()
            self.assertGreaterEqual(store.count(), 4)
            self.assertTrue(store.needle_search(["1910.147"], limit=5))

            # Raw retrieve must keep the needle hit even when vector flood is large.
            hits = retrieve(settings, "1910.147", embeddings=emb, store=store)
            self.assertTrue(any("1910.147" in (h.get("text") or "") for h in hits))
            self.assertTrue(any(h.get("needle") or h.get("distance") is None for h in hits))

            # After filter + diversify (pipeline order), needle still survives the cap.
            ev = EvidenceStore()
            ids = ev.add_hits(hits)
            filtered = filter_candidates(ids, ev, "1910.147", limit=12)

            def source_for(sid: str) -> str:
                hit = ev.chunks[ev.spans[sid].chunk_id]
                return str((hit.get("metadata") or {}).get("source") or "")

            capped = diversify_ids_by_source(
                filtered, source_for, max_per_source=settings.retrieve_max_per_source
            )[: settings.top_k]
            texts = [ev.chunks[ev.spans[sid].chunk_id]["text"] for sid in capped]
            self.assertTrue(any("1910.147" in t for t in texts))

    def test_ingest_honors_reader_timeout(self):
        reader = _SlowPdf()
        register_reader(reader)
        self.addCleanup(unregister_reader, reader.id)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(
                root,
                readers=(reader.id,),
                pdf_reader_fallback="",
                reader_timeout_s=8,
            )
            settings.raw_docs_dir.mkdir(parents=True)
            settings.lance_dir.mkdir(parents=True)
            pdf = settings.raw_docs_dir / "slow.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            entry = store.get_manifest(str(pdf.resolve()))
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertEqual(entry.status, MANIFEST_STATUS_FAILED)
            self.assertIn("exceeded 8 s", entry.error or "")
            pid = int(pdf.with_suffix(".pid").read_text(encoding="utf-8"))
            self.assertNotEqual(pid, os.getpid())
            self.assertNotIn(pid, [child.pid for child in multiprocessing.active_children()])

    def test_ingest_passes_allow_external_calls_to_reader(self):
        reader = _SlowPdf()
        register_reader(reader)
        self.addCleanup(unregister_reader, reader.id)
        calls: list[tuple[float, object]] = []

        def fake(stub, path, timeout_s, *, allow_external_calls=None):
            calls.append((timeout_s, allow_external_calls))
            return MillDocument(
                source=str(path),
                reader_id=stub.id,
                locator_type="page",
                items=(MillItem(kind="paragraph", text="Lockout procedure.", locator=1),),
            )

        for allow in (False, True):
            with self.subTest(allow=allow), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                settings = _settings(
                    root,
                    readers=(reader.id,),
                    pdf_reader_fallback="",
                    reader_timeout_s=5,
                    allow_external_calls=allow,
                )
                settings.raw_docs_dir.mkdir(parents=True)
                settings.lance_dir.mkdir(parents=True)
                (settings.raw_docs_dir / "doc.pdf").write_bytes(b"%PDF-1.4\n")
                calls.clear()
                with patch("grain.readers.timed.read_with_timeout", side_effect=fake):
                    Ingestor(
                        settings, embeddings=_FakeEmbeddings(), store=open_store_for_write(settings)
                    ).run()
                self.assertEqual(calls, [(5, allow)])

    def test_incremental_ingest_compares_new_pdf_only(self):
        reads: list[str] = []

        class _CountPdf:
            extensions = frozenset({".pdf"})

            def __init__(self, reader_id: str, text: str) -> None:
                self.id = reader_id
                self._text = text

            def available(self) -> bool:
                return True

            def read(self, path: Path) -> MillDocument:
                reads.append(f"{self.id}:{path.name}")
                return MillDocument(
                    source=str(path),
                    reader_id=self.id,
                    locator_type="page",
                    items=(MillItem(kind="paragraph", text=self._text, locator=1),),
                )

        register_reader(_CountPdf("ing-cmp-a", "Alpha ingest compare lockout."))
        register_reader(_CountPdf("ing-cmp-b", "Beta ingest compare lockout."))
        self.addCleanup(unregister_reader, "ing-cmp-a")
        self.addCleanup(unregister_reader, "ing-cmp-b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(
                root,
                readers=("ing-cmp-a", "ing-cmp-b"),
                pdf_reader_fallback="",
            )
            settings.raw_docs_dir.mkdir(parents=True)
            settings.lance_dir.mkdir(parents=True)
            first = settings.raw_docs_dir / "one.pdf"
            first.write_bytes(b"%PDF-1.4 one\n")
            store = open_store_for_write(settings)
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                rebuild=True
            )
            reads.clear()
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                rebuild=False
            )
            self.assertEqual(reads, [])
            extra = settings.raw_docs_dir / "two.pdf"
            extra.write_bytes(b"%PDF-1.4 two\n")
            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run(
                rebuild=False
            )
            self.assertEqual(reads, ["ing-cmp-a:two.pdf", "ing-cmp-b:two.pdf"])


if __name__ == "__main__":
    unittest.main()
