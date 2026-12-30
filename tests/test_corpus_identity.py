"""Checkpoint 2D: corpus identity, source_key mapping, and fail-closed reads."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import threading
import unittest
import uuid
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from grain.ingest import Ingestor, corpus_coverage_for
from grain.retrieve import retrieve
from grain.spans import span_id
from grain.store import CorpusError, init_corpus, open_store, open_store_for_write
from grain.store.corpus import (
    corpus_dir,
    load_registry,
    make_source_key,
    normalize_rel_path,
    path_to_source_key,
    registry_path,
    source_key_to_path,
    spans_lance_dir,
    state_db_path,
)
from mill.runtime import Mill
from mill.stamp import index_stamp_for
from tests.test_store import _FakeEmbeddings, _settings


SECRET = "SECRET_CORPUS_BODY_9f3a"


def _write_doc(settings, name: str = "note.txt", body: str = SECRET) -> Path:
    settings.raw_docs_dir.mkdir(parents=True, exist_ok=True)
    path = settings.raw_docs_dir / name
    path.write_text(body, encoding="utf-8")
    return path


class SourceKeyTests(unittest.TestCase):
    def test_normalize_rejects_absolute_dotdot_and_nul(self):
        with self.assertRaises(CorpusError):
            normalize_rel_path("/abs.txt")
        with self.assertRaises(CorpusError):
            normalize_rel_path("../escape.txt")
        with self.assertRaises(CorpusError):
            normalize_rel_path("ok/\0x.txt")
        self.assertEqual(normalize_rel_path("docs/a.txt"), "docs/a.txt")
        self.assertEqual(make_source_key("default", "docs/a.txt"), "default:docs/a.txt")

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            outside = Path(tmp) / "outside.txt"
            root.mkdir()
            outside.write_text("nope", encoding="utf-8")
            link = root / "escape.txt"
            link.symlink_to(outside)
            with self.assertRaises(CorpusError):
                path_to_source_key(link, {"default": root})


class CorpusIdentityTests(unittest.TestCase):
    def _ingest(self, settings, body: str = SECRET):
        path = _write_doc(settings, body=body)
        store = open_store_for_write(settings)
        written = Ingestor(
            settings, embeddings=_FakeEmbeddings(), store=store
        ).run()
        self.assertGreaterEqual(written, 1)
        return path, store

    def test_same_collection_two_ids_are_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = _settings(root / "one")
            second = _settings(root / "two")
            self.assertEqual(first.collection_name, second.collection_name)
            path_a, store_a = self._ingest(first, body="alpha lockout " + SECRET)
            path_b, store_b = self._ingest(second, body="bravo torque " + SECRET)
            self.assertNotEqual(
                load_registry(first.lance_dir)["collections"]["corpus"],
                load_registry(second.lance_dir)["collections"]["corpus"],
            )
            hits_a = retrieve(
                first, "lockout", embeddings=_FakeEmbeddings(), store=store_a
            )
            hits_b = retrieve(
                second, "torque", embeddings=_FakeEmbeddings(), store=store_b
            )
            self.assertTrue(hits_a)
            self.assertTrue(hits_b)
            self.assertTrue(all(SECRET in (hit.get("text") or "") or "alpha" in (hit.get("text") or "") for hit in hits_a))
            self.assertNotEqual(store_a.resolve([hits_a[0]["id"]])[0]["text"], store_b.resolve([hits_b[0]["id"]])[0]["text"])
            table = store_a._open_table()
            self.assertIsNotNone(table)
            assert table is not None
            names = set(table.schema.names)
            self.assertIn("source_key", names)
            self.assertNotIn("source", names)
            rows = table.search().select(["source_key"]).to_list()
            self.assertEqual(rows[0]["source_key"], "default:note.txt")
            self.assertNotIn(str(path_a.resolve()), json.dumps(rows))
            self.assertTrue(path_b.is_file())

    def test_read_without_init_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_doc(settings)
            with self.assertRaises(CorpusError) as raised:
                open_store(settings)
            self.assertNotIn(SECRET, str(raised.exception))
            self.assertFalse((settings.lance_dir / "corpora").exists())

    def test_legacy_four_table_lance_fails_closed(self):
        from grain.store import LanceStore

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_doc(settings)
            legacy = LanceStore(settings.lance_dir, settings.collection_name)
            legacy.upsert(
                [
                    {
                        "id": "legacy1",
                        "chunk": SECRET,
                        "path": str((settings.raw_docs_dir / "note.txt").resolve()),
                        "page_number": 1,
                        "ordinal": 0,
                    }
                ],
                [[1.0, 0.0, 0.0, 0.0]],
            )
            with self.assertRaises(CorpusError) as raised:
                open_store(settings)
            self.assertEqual(str(raised.exception), "legacy index is unbound")
            self.assertNotIn(SECRET, str(raised.exception))
            self.assertEqual(legacy.resolve(["legacy1"])[0]["text"], SECRET)

    def test_missing_and_invalid_stamps_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _path, store = self._ingest(settings)
            db = state_db_path(settings.lance_dir, store.corpus_id)
            con = sqlite3.connect(db)
            try:
                con.execute("UPDATE corpus_meta SET stamp = '' WHERE one = 1")
                con.commit()
            finally:
                con.close()
            with self.assertRaises(CorpusError) as missing:
                open_store(settings)
            self.assertEqual(str(missing.exception), "index stamp is missing")
            self.assertNotIn(SECRET, str(missing.exception))

            con = sqlite3.connect(db)
            try:
                con.execute(
                    "UPDATE corpus_meta SET stamp = ? WHERE one = 1",
                    ("{not-json",),
                )
                con.commit()
            finally:
                con.close()
            with self.assertRaises(CorpusError) as invalid:
                open_store(settings)
            self.assertEqual(str(invalid.exception), "index stamp is invalid")
            self.assertNotIn(SECRET, str(invalid.exception))

            con = sqlite3.connect(db)
            try:
                con.execute(
                    "UPDATE corpus_meta SET stamp = ? WHERE one = 1",
                    ("{}",),
                )
                con.commit()
            finally:
                con.close()
            with self.assertRaises(CorpusError) as empty:
                open_store(settings)
            self.assertEqual(str(empty.exception), "index stamp is invalid")
            self.assertNotIn(SECRET, str(empty.exception))

            drifted = json.dumps(index_stamp_for(settings), sort_keys=True, default=str)
            payload = json.loads(drifted)
            payload["chunk_size"] = int(payload["chunk_size"]) + 1
            con = sqlite3.connect(db)
            try:
                con.execute(
                    "UPDATE corpus_meta SET stamp = ? WHERE one = 1",
                    (json.dumps(payload, sort_keys=True),),
                )
                con.commit()
            finally:
                con.close()
            with self.assertRaises(CorpusError) as chunked:
                open_store(settings)
            self.assertEqual(str(chunked.exception), "index stamp is invalid")
            self.assertNotIn(SECRET, str(chunked.exception))

    def test_unknown_user_version_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_doc(settings)
            init_corpus(settings)
            corpus_id = load_registry(settings.lance_dir)["collections"]["corpus"]
            db = state_db_path(settings.lance_dir, corpus_id)
            con = sqlite3.connect(db)
            try:
                con.execute("PRAGMA user_version = 99")
                con.commit()
            finally:
                con.close()
            with self.assertRaises(CorpusError) as raised:
                open_store(settings)
            self.assertNotIn(SECRET, str(raised.exception))
            con = sqlite3.connect(db)
            try:
                self.assertEqual(con.execute("PRAGMA user_version").fetchone()[0], 99)
                count = con.execute("SELECT count(*) FROM documents").fetchone()[0]
            finally:
                con.close()
            self.assertEqual(count, 0)

    def test_switched_roots_fail_closed_without_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _path, store = self._ingest(settings)
            other = Path(tmp) / "other-raw"
            other.mkdir()
            (other / "note.txt").write_text(SECRET, encoding="utf-8")
            switched = replace(settings, raw_docs_dir=other)
            before = store.count()
            with self.assertRaises(CorpusError) as raised:
                open_store(switched)
            self.assertEqual(str(raised.exception), "corpus root does not match")
            self.assertNotIn(SECRET, str(raised.exception))
            reopened = open_store(settings)
            self.assertEqual(reopened.count(), before)
            self.assertIn(SECRET, reopened.resolve(store.ids_for_source(str(_path.resolve())))[0]["text"])

    def test_root_relocation_without_reembedding(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            path, store = self._ingest(settings)
            old_ids = store.ids_for_source(str(path.resolve()))
            self.assertTrue(old_ids)
            moved = Path(tmp) / "relocated"
            settings.raw_docs_dir.rename(moved)
            db = state_db_path(settings.lance_dir, store.corpus_id)
            con = sqlite3.connect(db)
            try:
                con.execute(
                    "UPDATE corpus_roots SET path = ? WHERE root_id = 'default'",
                    (str(moved.resolve()),),
                )
                con.commit()
            finally:
                con.close()
            relocated = replace(settings, raw_docs_dir=moved)
            reopened = open_store(relocated)
            new_path = moved / "note.txt"
            self.assertEqual(
                reopened.ids_for_source(str(new_path.resolve())),
                old_ids,
            )
            hits = retrieve(
                relocated, "lockout", embeddings=_FakeEmbeddings(), store=reopened
            )
            self.assertTrue(hits)
            self.assertEqual(hits[0]["id"], old_ids[0])
            self.assertEqual(
                Path(hits[0]["metadata"]["source"]).resolve(),
                new_path.resolve(),
            )
            key = path_to_source_key(new_path, {"default": moved})
            self.assertEqual(
                span_id(key, 1, 0, hits[0]["text"]),
                hits[0]["id"],
            )

    def test_stale_handle_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _path, store = self._ingest(settings)
            registry = registry_path(settings.lance_dir)
            payload = json.loads(registry.read_text(encoding="utf-8"))
            payload["collections"]["corpus"] = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
            registry.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(CorpusError) as raised:
                store.vector_search([1.0, 0.0, 0.0, 0.0], k=3, min_cosine=0.0)
            self.assertNotIn(SECRET, str(raised.exception))

    def test_direct_retrieval_and_rejected_query_returns_no_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            path, store = self._ingest(settings)
            hits = retrieve(settings, "lockout", embeddings=_FakeEmbeddings())
            self.assertTrue(hits)
            self.assertIn(SECRET, hits[0]["text"])
            self.assertEqual(
                Path(hits[0]["metadata"]["source"]).resolve(),
                path.resolve(),
            )
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            mill._store = open_store(settings)
            resolved = mill.resolve([hits[0]["id"]])
            self.assertEqual(len(resolved), 1)

            other = Path(tmp) / "elsewhere"
            other.mkdir()
            switched = replace(settings, raw_docs_dir=other)
            with self.assertRaises(CorpusError) as raised:
                retrieve(switched, "lockout " + SECRET, embeddings=_FakeEmbeddings())
            message = str(raised.exception)
            self.assertNotIn(SECRET, message)
            self.assertNotIn("lockout", message)

            mill.apply_settings(switched)
            with (
                patch("mill.pipeline.append_run") as append,
                self.assertRaises(CorpusError) as query_raised,
            ):
                mill.query("lockout " + SECRET, write_run=True)
            self.assertNotIn(SECRET, str(query_raised.exception))
            append.assert_not_called()

    def test_same_lance_dir_two_ids_are_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _path, store_a = self._ingest(settings, body="alpha lockout " + SECRET)
            store_a._con.close()
            registry = load_registry(settings.lance_dir)
            id_a = registry["collections"]["corpus"]
            id_b = str(uuid.uuid4())
            src = corpus_dir(settings.lance_dir, id_a)
            dst = corpus_dir(settings.lance_dir, id_b)
            shutil.copytree(src, dst)
            con = sqlite3.connect(state_db_path(settings.lance_dir, id_b))
            try:
                con.execute(
                    "UPDATE corpus_meta SET corpus_id = ? WHERE one = 1",
                    (id_b,),
                )
                con.commit()
            finally:
                con.close()
            payload = json.loads(registry_path(settings.lance_dir).read_text(encoding="utf-8"))
            payload["collections"]["corpus"] = id_b
            registry_path(settings.lance_dir).write_text(
                json.dumps(payload), encoding="utf-8"
            )
            (settings.raw_docs_dir / "note.txt").write_text(
                "bravo torque " + SECRET, encoding="utf-8"
            )
            Ingestor(
                settings,
                embeddings=_FakeEmbeddings(),
                store=open_store_for_write(settings),
            ).run(rebuild=True)
            hits_b = retrieve(
                settings, "torque", embeddings=_FakeEmbeddings()
            )
            self.assertTrue(hits_b)
            self.assertIn("bravo", hits_b[0]["text"])
            payload["collections"]["corpus"] = id_a
            registry_path(settings.lance_dir).write_text(
                json.dumps(payload), encoding="utf-8"
            )
            hits_a = retrieve(
                settings, "lockout", embeddings=_FakeEmbeddings()
            )
            self.assertTrue(hits_a)
            self.assertIn("alpha", hits_a[0]["text"])
            self.assertNotIn("bravo", hits_a[0]["text"])

    def test_cached_handle_cannot_serve_another_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = _settings(root / "one")
            second = _settings(root / "two")
            self._ingest(first, body="alpha lockout " + SECRET)
            self._ingest(second, body="bravo torque " + SECRET)
            mill = Mill(first)
            mill._embeddings = _FakeEmbeddings()
            mill._store = open_store(first)
            mill.apply_settings(second)
            mill._embeddings = _FakeEmbeddings()
            hits = mill.retrieve("torque")
            self.assertTrue(hits)
            self.assertIn("bravo", hits[0]["text"])
            self.assertNotIn("alpha", hits[0]["text"])
            store_a = open_store(first)
            with self.assertRaises(CorpusError):
                store_a.rebind(second)

    def test_missing_state_db_is_not_recreated(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_doc(settings)
            init_corpus(settings)
            corpus_id = load_registry(settings.lance_dir)["collections"]["corpus"]
            db = state_db_path(settings.lance_dir, corpus_id)
            db.unlink()
            for suffix in ("-wal", "-shm"):
                sidecar = Path(str(db) + suffix)
                if sidecar.exists():
                    sidecar.unlink()
            with self.assertRaises(CorpusError) as raised:
                init_corpus(settings)
            self.assertEqual(str(raised.exception), "corpus state is missing")
            self.assertFalse(db.exists())
            with self.assertRaises(CorpusError):
                open_store(settings)
            self.assertFalse(db.exists())

    def test_rejected_open_does_not_rewrite_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _path, store = self._ingest(settings)
            db = state_db_path(settings.lance_dir, store.corpus_id)
            before = db.read_bytes()
            other = Path(tmp) / "other-raw"
            other.mkdir()
            switched = replace(settings, raw_docs_dir=other)
            with self.assertRaises(CorpusError):
                open_store(switched)
            self.assertEqual(db.read_bytes(), before)

    def test_missing_spans_table_fails_closed(self):
        import lancedb

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _path, store = self._ingest(settings)
            db = lancedb.connect(str(store.path))
            db.drop_table("spans")
            with self.assertRaises(CorpusError) as raised:
                open_store(settings)
            self.assertEqual(str(raised.exception), "span table is missing")
            self.assertNotIn(SECRET, str(raised.exception))

    def test_store_accepts_queries_from_another_thread(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _path, store = self._ingest(settings)
            errors: list[BaseException] = []
            counts: list[int] = []

            def worker() -> None:
                try:
                    counts.append(store.count())
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()
            self.assertEqual(errors, [])
            self.assertEqual(counts, [store.count()])

    def test_finalize_fsyncs_before_publishing_lance_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            path = _write_doc(settings)
            store = open_store_for_write(settings)
            order: list[str] = []
            real_fsync = __import__("grain.store.corpus", fromlist=["_fsync_lance"])._fsync_lance

            def tracking(lance_path):
                order.append("fsync")
                return real_fsync(lance_path)

            class _TracingCon:
                def __init__(self, con):
                    self._con = con

                def execute(self, sql, params=()):
                    if "UPDATE active_state SET spans_lance_version" in str(sql):
                        order.append("publish")
                    return self._con.execute(sql, params)

                def __getattr__(self, name):
                    return getattr(self._con, name)

            store._con = _TracingCon(store._con)
            with patch("grain.store.corpus._fsync_lance", side_effect=tracking):
                written = Ingestor(
                    settings, embeddings=_FakeEmbeddings(), store=store
                ).run()
            self.assertGreaterEqual(written, 1)
            self.assertIn("fsync", order)
            self.assertIn("publish", order)
            self.assertLess(order.index("fsync"), order.index("publish"))
            self.assertTrue(path.is_file())

            db = state_db_path(settings.lance_dir, store.corpus_id)
            con = sqlite3.connect(db)
            try:
                before = int(
                    con.execute(
                        "SELECT spans_lance_version FROM active_state WHERE one = 1"
                    ).fetchone()[0]
                )
            finally:
                con.close()
            with patch(
                "grain.store.corpus._fsync_lance",
                side_effect=OSError("disk"),
            ):
                with self.assertRaises(OSError):
                    Ingestor(
                        settings,
                        embeddings=_FakeEmbeddings(),
                        store=open_store_for_write(settings),
                    ).run()
            con = sqlite3.connect(db)
            try:
                after = int(
                    con.execute(
                        "SELECT spans_lance_version FROM active_state WHERE one = 1"
                    ).fetchone()[0]
                )
            finally:
                con.close()
            self.assertGreater(before, 0)
            self.assertEqual(after, before)
            reopened = open_store(settings)
            self.assertGreater(reopened.count(), 0)
            self.assertIn(
                SECRET,
                reopened.resolve(reopened.ids_for_source(str(path.resolve())))[0]["text"],
            )
            pending = reopened._con.execute("SELECT count(*) FROM pending_ops").fetchone()
            self.assertEqual(int(pending[0]), 1)

    def test_unnormalized_source_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _path, store = self._ingest(settings)
            with self.assertRaises(CorpusError):
                store.ids_for_source("other:note.txt")
            with self.assertRaises(CorpusError):
                store.ids_for_source("default:../note.txt")
            self.assertTrue(store.ids_for_source("default:note.txt"))
            self.assertTrue(spans_lance_dir(settings.lance_dir, store.corpus_id).exists())

    def test_source_key_roundtrip_uses_corpus_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            path = _write_doc(settings)
            init_corpus(settings)
            store = open_store(settings)
            key = path_to_source_key(path, {"default": settings.raw_docs_dir})
            self.assertEqual(key, "default:note.txt")
            self.assertEqual(
                source_key_to_path(key, {"default": settings.raw_docs_dir}).resolve(),
                path.resolve(),
            )
            self.assertEqual(store.count(), 0)

    def test_warmed_mill_ingest_then_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            path, _store = self._ingest(settings)
            mill = Mill(settings)
            mill._embeddings = _FakeEmbeddings()
            mill._store = open_store(settings)
            extra = settings.raw_docs_dir / "two.txt"
            extra.write_text("second lockout " + SECRET, encoding="utf-8")
            written = mill.ingest()
            self.assertGreaterEqual(written, 1)
            hits = mill.retrieve("lockout")
            self.assertTrue(hits)
            self.assertIn(SECRET, hits[0]["text"])
            self.assertTrue(path.is_file())
            drifted = replace(settings, chunk_size=settings.chunk_size + 1)
            mill.apply_settings(drifted)
            mill._embeddings = _FakeEmbeddings()
            with self.assertRaises(CorpusError):
                mill.retrieve("lockout")
            mill._embeddings = _FakeEmbeddings()
            rebuilt = mill.ingest(rebuild=True)
            self.assertGreaterEqual(rebuilt, 1)
            mill._embeddings = _FakeEmbeddings()
            hits = mill.retrieve("lockout")
            self.assertTrue(hits)

    def test_writer_open_refuses_stamp_drift_without_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            self._ingest(settings)
            drifted = replace(settings, chunk_size=settings.chunk_size + 1)
            with self.assertRaises(CorpusError) as raised:
                open_store_for_write(drifted)
            self.assertEqual(str(raised.exception), "index stamp is invalid")
            writer = open_store_for_write(drifted, rebuild=True)
            self.assertEqual(writer.corpus_id, load_registry(settings.lance_dir)["collections"]["corpus"])
            writer.close()

    def test_retrieve_and_coverage_rebind_supplied_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = _settings(root / "one")
            second = _settings(root / "two")
            self._ingest(first, body="alpha lockout " + SECRET)
            self._ingest(second, body="bravo torque " + SECRET)
            store_a = open_store(first)
            with self.assertRaises(CorpusError) as retrieve_raised:
                retrieve(
                    second, "lockout " + SECRET, embeddings=_FakeEmbeddings(), store=store_a
                )
            self.assertNotIn(SECRET, str(retrieve_raised.exception))
            with self.assertRaises(CorpusError) as coverage_raised:
                corpus_coverage_for(second, store=store_a)
            self.assertNotIn(SECRET, str(coverage_raised.exception))

    def test_missing_registry_does_not_orphan_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _path, store = self._ingest(settings)
            registry_path(settings.lance_dir).unlink()
            before = sorted(
                child.name
                for child in (settings.lance_dir / "corpora").iterdir()
                if child.is_dir()
            )
            with self.assertRaises(CorpusError) as raised:
                init_corpus(settings)
            self.assertEqual(str(raised.exception), "corpus registry is missing")
            with self.assertRaises(CorpusError):
                open_store_for_write(settings)
            with self.assertRaises(CorpusError):
                open_store(settings)
            after = sorted(
                child.name
                for child in (settings.lance_dir / "corpora").iterdir()
                if child.is_dir()
            )
            self.assertEqual(after, before)
            self.assertEqual(after, [store.corpus_id])
            self.assertFalse(registry_path(settings.lance_dir).exists())

    def test_extra_stamp_pins_and_review_pins_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _path, store = self._ingest(settings)
            payload = json.loads(store.read_stamp())
            payload.setdefault("model_pins", {})["extra-reader"] = "ffff"
            db = state_db_path(settings.lance_dir, store.corpus_id)
            con = sqlite3.connect(db)
            try:
                con.execute(
                    "UPDATE corpus_meta SET stamp = ? WHERE one = 1",
                    (json.dumps(payload, sort_keys=True),),
                )
                con.commit()
            finally:
                con.close()
            with self.assertRaises(CorpusError) as extra:
                open_store(settings)
            self.assertEqual(str(extra.exception), "index stamp is invalid")
            self.assertNotIn(SECRET, str(extra.exception))

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            _write_doc(settings)
            from grain.readers.review import ReaderReview, save_review, set_file_review

            real = index_stamp_for

            def stamped(stamp_settings, *, review_readers=frozenset()):
                payload = real(stamp_settings, review_readers=review_readers)
                if review_readers:
                    payload = dict(payload)
                    pins = dict(payload.get("model_pins") or {})
                    pins["review-reader"] = "abc123"
                    payload["model_pins"] = pins
                return payload

            with patch("grain.store.corpus.index_stamp_for", side_effect=stamped):
                store = open_store_for_write(settings)
                review = ReaderReview()
                set_file_review(
                    review,
                    "note.txt",
                    prefer="review-reader",
                    raw_docs_dir=settings.raw_docs_dir,
                )
                save_review(review, settings)
                written = Ingestor(
                    settings, embeddings=_FakeEmbeddings(), store=store
                ).run()
                self.assertGreaterEqual(written, 1)
                opened = open_store(settings)
                self.assertGreater(opened.count(), 0)
                save_review(ReaderReview(), settings)
                with self.assertRaises(CorpusError) as missing_review:
                    open_store(settings)
                self.assertEqual(str(missing_review.exception), "index stamp is invalid")
