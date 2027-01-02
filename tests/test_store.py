"""CorpusStore and SpanStore end-to-end tests."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from grain.ingest import Ingestor, corpus_coverage_for
from grain.store import (
    MANIFEST_STATUS_DUPLICATE,
    MANIFEST_STATUS_FAILED,
    MANIFEST_STATUS_OK,
    FileManifest,
    CorpusStore,
    open_store_for_write,
)
from mill.config import Settings
from mill.runtime import Mill


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class _FakeEmbeddings:
    """Deterministic 4-dim toy embedder for real CorpusStore roundtrip tests."""

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        return _unit(
            [
                1.0 + low.count("lockout") + low.count("energy"),
                1.0 + low.count("1910.147") + low.count("osha"),
                1.0 + low.count("torque") + low.count("bearing"),
                1.0 + (len(low) % 7) * 0.1,
            ]
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _settings(root: Path, *, backend: str = "lance") -> Settings:
    return Settings(
        openai_base_url="http://127.0.0.1:9/v1",
        openai_api_key="local",
        llm_model="test",
        embedding_model="fake-embed",
        raw_docs_dir=root / "raw",
        lance_dir=root / "lance",
        store_backend=backend,
        collection_name="corpus",
        top_k=5,
        min_cosine=0.0,
        chunk_size=400,
        chunk_overlap=50,
        llm_temperature=0.0,
        llm_max_tokens=128,
        llm_thinking_budget=None,
        context_window=2048,
        allow_external_calls=False,
        embedding_refresh=False,
    )


def _corpus_stamp_json(settings: Settings) -> str:
    import json

    from grain.store.corpus import corpus_stamp

    return json.dumps(corpus_stamp(settings), sort_keys=True)


def _open_empty(root: Path):
    settings = _settings(root)
    settings.raw_docs_dir.mkdir(parents=True, exist_ok=True)
    return settings, open_store_for_write(settings)


def _write_store(root: Path):
    settings, store = _open_empty(root)
    store.write_stamp(_corpus_stamp_json(settings))
    return settings, store


def _src(settings: Settings, *parts: str) -> str:
    path = settings.raw_docs_dir.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path.resolve())


class CorpusStoreTests(unittest.TestCase):
    def test_empty_store_operations_are_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings, store = _open_empty(Path(tmp))
            missing = _src(settings, "nope.txt")
            self.assertEqual(store.backend, "lance")
            self.assertEqual(store.count(), 0)
            self.assertEqual(store.existing_ids(["a", "b"]), set())
            self.assertEqual(store.ids_for_source(missing), [])
            self.assertEqual(store.list_sources(), set())
            self.assertIsNone(store.get_manifest(missing))
            self.assertEqual(store.list_manifest(), [])
            self.assertIsNone(store.find_manifest_by_sha256("deadbeef"))
            self.assertIsNone(store.read_stamp())
            self.assertEqual(store.vector_search([1.0, 0.0], k=3, min_cosine=0.0), [])
            self.assertEqual(store.lexical_search("lockout", k=3), [])
            self.assertEqual(store.exact_search("1910.147", limit=5), [])
            self.assertEqual(store.resolve(["a"]), [])
            store.delete_ids(["a"])
            store.delete_source(missing)
            store.finalize_ingest()

    def test_upsert_search_exact_resolve_delete_and_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings, store = _write_store(Path(tmp))
            loto = _src(settings, "o'reilly", "loto.txt")
            maint = _src(settings, "maint.txt")
            chunks = [
                {
                    "id": "s1",
                    "chunk": "OSHA 29 CFR 1910.147 governs lockout tagout energy isolation.",
                    "path": loto,
                    "page_number": 1,
                    "ordinal": 0,
                },
                {
                    "id": "s2",
                    "chunk": "Spindle bearing torque spec is 45 N-m (100% check).",
                    "path": maint,
                    "page_number": 2,
                    "ordinal": 0,
                },
            ]
            vecs = [
                _unit([1.0, 0.0, 0.0, 0.0]),
                _unit([0.0, 1.0, 0.0, 0.0]),
            ]
            self.assertEqual(store.upsert(chunks, vecs), 2)
            store.finalize_ingest()

            self.assertEqual(store.count(), 2)
            self.assertEqual(store.existing_ids(["s1", "missing"]), {"s1"})
            self.assertEqual(store.list_sources(), {Path(loto), Path(maint)})
            self.assertEqual(store.ids_for_source(loto), ["s1"])

            # Upsert updates an existing id cleanly via merge_insert (no duplicate rows).
            store.upsert(
                [
                    {
                        "id": "s1",
                        "chunk": "OSHA 29 CFR 1910.147 governs lockout tagout energy isolation (rev 2).",
                        "path": loto,
                        "page_number": 1,
                        "ordinal": 0,
                    }
                ],
                [_unit([1.0, 0.0, 0.0, 0.0])],
            )
            store.finalize_ingest()
            self.assertEqual(store.count(), 2)

            # Vector search respects cosine order and min_cosine.
            vhits = store.vector_search(_unit([1.0, 0.0, 0.0, 0.0]), k=2, min_cosine=0.5)
            self.assertEqual([h["id"] for h in vhits], ["s1"])
            self.assertAlmostEqual(vhits[0]["cosine"], 1.0, places=4)

            # Native Lance FTS lexical search finds matching span.
            lhits = store.lexical_search("lockout tagout", k=2)
            self.assertTrue(lhits)
            self.assertEqual(lhits[0]["id"], "s1")

            # Exact literal search handles punctuation and '%' without LIKE wildcard issues.
            ehits = store.exact_search("1910.147", limit=5)
            self.assertEqual([h["id"] for h in ehits], ["s1"])
            pct_hits = store.exact_search("100%", limit=5)
            self.assertEqual([h["id"] for h in pct_hits], ["s2"])

            # Resolve preserves order and skips missing.
            resolved = store.resolve(["s2", "missing", "s1"])
            self.assertEqual([h["id"] for h in resolved], ["s2", "s1"])
            self.assertIn("rev 2", resolved[1]["text"])

            # Delete by id and by source (including SQL quote in path).
            store.delete_ids(["s2"])
            self.assertEqual(store.count(), 1)
            store.delete_source(loto)
            self.assertEqual(store.count(), 0)

            # Rebuild drops table cleanly.
            store.upsert(chunks, vecs)
            self.assertEqual(store.count(), 2)
            store.rebuild()
            self.assertEqual(store.count(), 0)

    def test_missing_fts_does_not_build_index_on_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings, store = _write_store(Path(tmp))
            chunks = [
                {
                    "id": "s1",
                    "chunk": "OSHA 29 CFR 1910.147 governs lockout tagout energy isolation.",
                    "path": _src(settings, "loto.txt"),
                    "page_number": 1,
                    "ordinal": 0,
                }
            ]
            store.upsert(chunks, [_unit([1.0, 0.0, 0.0, 0.0])])
            store.finalize_ingest()
            table = store._open_head_table()
            assert table is not None
            for index in table.list_indices():
                table.drop_index(index.name)
            store._con.execute(
                "UPDATE active_state SET spans_lance_version = ? WHERE one = 1",
                (int(table.version),),
            )
            store._table = None
            store.checkout_latest()
            with self.assertWarns(RuntimeWarning):
                self.assertEqual(store.lexical_search("lockout", k=3), [])
            table = store._open_head_table()
            assert table is not None
            self.assertEqual(list(table.list_indices()), [])

    def test_checkout_latest_sees_writes_from_another_handle(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings, first = _write_store(Path(tmp))
            first.upsert(
                [
                    {
                        "id": "s1",
                        "chunk": "OSHA 29 CFR 1910.147 governs lockout tagout energy isolation.",
                        "path": _src(settings, "loto.txt"),
                        "page_number": 1,
                        "ordinal": 0,
                    }
                ],
                [_unit([1.0, 0.0, 0.0, 0.0])],
            )
            first.finalize_ingest()
            self.assertEqual(first.count(), 1)
            second = open_store_for_write(settings)
            second.upsert(
                [
                    {
                        "id": "s2",
                        "chunk": "Spindle bearing torque spec is 45 N-m.",
                        "path": _src(settings, "maint.txt"),
                        "page_number": 2,
                        "ordinal": 0,
                    }
                ],
                [_unit([0.0, 1.0, 0.0, 0.0])],
            )
            second.finalize_ingest()
            first.checkout_latest()
            self.assertEqual(first.count(), 2)

    def test_ingestor_and_mill_roundtrip_on_corpusstore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root, backend="lance")
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "safety.txt"
            doc.write_text(
                "OSHA 29 CFR 1910.147 requires lockout tagout before servicing energy sources.",
                encoding="utf-8",
            )

            emb = _FakeEmbeddings()
            store = open_store_for_write(settings)
            self.assertIsInstance(store, CorpusStore)

            ingestor = Ingestor(settings, embeddings=emb, store=store)
            written = ingestor.run()
            self.assertGreaterEqual(written, 1)

            cov = corpus_coverage_for(settings, store=store)
            self.assertEqual(len(cov.missing), 0)
            self.assertEqual(len(cov.ingested), 1)
            entry = store.get_manifest(str(doc.resolve()))
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertEqual(entry.status, MANIFEST_STATUS_OK)
            self.assertGreater(entry.chunk_count, 0)
            self.assertEqual(entry.reader, "text")
            self.assertEqual(entry.fallback_from, "")
            self.assertEqual(store.read_stamp(), ingestor._stamp)

            # Second incremental ingest skips via files manifest (no re-read/embed).
            written_again = ingestor.run()
            self.assertEqual(written_again, 0)

            # Mill retrieves and resolves from the same CorpusStore.
            mill = Mill(settings)
            mill._embeddings = emb
            hits = mill.retrieve("1910.147 lockout", k=3)
            self.assertTrue(hits)
            resolved = mill.resolve([hits[0]["id"]])
            self.assertEqual(len(resolved), 1)
            self.assertIn("1910.147", resolved[0]["text"])

    def test_file_manifest_skip_duplicate_failed_and_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.raw_docs_dir.mkdir(parents=True)
            a = settings.raw_docs_dir / "a.txt"
            b = settings.raw_docs_dir / "b.txt"
            bad = settings.raw_docs_dir / "bad.txt"
            body = "OSHA 29 CFR 1910.147 lockout tagout energy isolation procedure."
            a.write_text(body, encoding="utf-8")
            b.write_text(body, encoding="utf-8")  # exact duplicate of a
            bad.write_text("unreachable", encoding="utf-8")

            emb = _FakeEmbeddings()
            store = open_store_for_write(settings)

            def reader(path: Path) -> list[dict]:
                if path.name == "bad.txt":
                    raise RuntimeError("corrupt")
                text = path.read_text(encoding="utf-8")
                return [{"path": str(path.resolve()), "page_number": 1, "content": text}]

            calls: list[str] = []

            def counting_reader(path: Path) -> list[dict]:
                calls.append(path.name)
                return reader(path)

            ingestor = Ingestor(
                settings, embeddings=emb, store=store, reader=counting_reader
            )
            written = ingestor.run()
            self.assertGreaterEqual(written, 1)
            self.assertEqual(sorted(calls), ["a.txt", "bad.txt"])  # b skipped as duplicate

            cov = corpus_coverage_for(settings, store=store)
            self.assertEqual(len(cov.ingested), 2)  # a ok + b duplicate
            self.assertEqual(len(cov.missing), 0)
            self.assertEqual(len(cov.failed), 1)
            self.assertEqual(len(cov.duplicates), 1)

            a_entry = store.get_manifest(str(a.resolve()))
            b_entry = store.get_manifest(str(b.resolve()))
            bad_entry = store.get_manifest(str(bad.resolve()))
            self.assertEqual(a_entry and a_entry.status, MANIFEST_STATUS_OK)
            self.assertEqual(b_entry and b_entry.status, MANIFEST_STATUS_DUPLICATE)
            self.assertEqual(b_entry and b_entry.duplicate_of, str(a.resolve()))
            self.assertEqual(bad_entry and bad_entry.status, MANIFEST_STATUS_FAILED)
            self.assertIn("corrupt", (bad_entry.error if bad_entry else ""))

            # Unchanged ok/duplicate skip; failed rows always retry.
            calls.clear()
            self.assertEqual(ingestor.run(), 0)
            self.assertEqual(calls, ["bad.txt"])

            # Stamp mismatch refuses without --rebuild (avoids restamping stale vectors).
            from dataclasses import replace

            from grain.ingest import StampMismatchError

            calls.clear()
            prior_stamp = store.read_stamp()
            drifted = Ingestor(
                replace(settings, chunk_size=settings.chunk_size + 1),
                embeddings=emb,
                store=store,
                reader=counting_reader,
            )
            with self.assertRaises(StampMismatchError):
                drifted.run()
            self.assertEqual(calls, [])
            self.assertEqual(store.read_stamp(), prior_stamp)

            # Rebuild clears spans + files manifest + index stamp.
            store.rebuild()
            self.assertEqual(store.count(), 0)
            self.assertEqual(store.list_manifest(), [])
            self.assertEqual(store.list_sources(), set())
            self.assertIsNone(store.read_stamp())

    def test_upsert_batches_embed_and_store(self):
        from dataclasses import replace
        from unittest.mock import MagicMock

        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), ingest_batch_size=3)
            emb = MagicMock()
            emb.embed_documents.side_effect = lambda texts: [
                _unit([float(i + 1), 0.0, 0.0, 0.0]) for i, _ in enumerate(texts)
            ]
            store = MagicMock()
            store.refresh_span_metadata.return_value = set()
            store.upsert.side_effect = lambda chunks, vectors: len(chunks)
            ingestor = Ingestor(settings, embeddings=emb, store=store)
            chunks = [
                {
                    "id": f"c{i}",
                    "path": "/doc.txt",
                    "page_number": 1,
                    "ordinal": i,
                    "chunk": f"chunk {i}",
                }
                for i in range(7)
            ]
            written = ingestor.upsert(chunks)
            self.assertEqual(written, 7)
            self.assertEqual(emb.embed_documents.call_count, 3)
            self.assertEqual(
                [len(call.args[0]) for call in emb.embed_documents.call_args_list],
                [3, 3, 1],
            )
            self.assertEqual(store.upsert.call_count, 3)
            self.assertEqual(
                [len(call.args[0]) for call in store.upsert.call_args_list],
                [3, 3, 1],
            )

    def test_index_stamp_roundtrip_and_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings, store = _open_empty(Path(tmp))
            stamp = _corpus_stamp_json(settings)
            self.assertIsNone(store.read_stamp())
            store.write_stamp(stamp)
            self.assertEqual(store.read_stamp(), stamp)
            rewritten = json.dumps({**json.loads(stamp), "chunk_size": 1}, sort_keys=True)
            store.write_stamp(rewritten)
            self.assertEqual(store.read_stamp(), rewritten)
            store.rebuild()
            self.assertIsNone(store.read_stamp())

    def test_manifest_crud_and_list_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings, store = _write_store(Path(tmp))
            source = _src(settings, "a.txt")
            copy = _src(settings, "copy.txt")
            store.upsert(
                [
                    {
                        "id": "s1",
                        "chunk": "Lockout tagout.",
                        "path": source,
                        "page_number": 1,
                        "ordinal": 0,
                    }
                ],
                [[1.0, 0.0]],
            )
            entry = FileManifest(
                source=source,
                sha256="abc",
                mtime=1.0,
                size=10,
                chunk_count=2,
                status=MANIFEST_STATUS_OK,
                stamp='{"k":1}',
            )
            store.upsert_manifest(entry)
            got = store.get_manifest(source)
            self.assertEqual(got, entry)
            self.assertEqual(store.find_manifest_by_sha256("abc"), entry)
            self.assertEqual(store.list_sources(), {Path(source)})

            store.upsert_manifest(
                FileManifest(
                    source=copy,
                    sha256="abc",
                    mtime=1.0,
                    size=10,
                    status=MANIFEST_STATUS_DUPLICATE,
                    duplicate_of=source,
                    stamp='{"k":1}',
                )
            )
            self.assertEqual(
                store.list_sources(),
                {Path(source), Path(copy)},
            )
            store.delete_source(source)
            self.assertIsNone(store.get_manifest(source))
            self.assertEqual(store.list_sources(), {Path(copy)})

    def test_upsert_uses_explicit_span_schema(self):
        from grain.store.spans import span_schema

        with tempfile.TemporaryDirectory() as tmp:
            settings, store = _write_store(Path(tmp))
            store.upsert(
                [
                    {
                        "id": "s1",
                        "chunk": "Lockout tagout.",
                        "path": _src(settings, "a.txt"),
                        "page_number": 1,
                        "ordinal": 0,
                    }
                ],
                [[0.0, 1.0, 0.0]],
            )
            table = store._open_table()
            self.assertIsNotNone(table)
            assert table is not None
            expected = span_schema(3)
            self.assertEqual(table.schema.names, expected.names)
            vector = table.schema.field("vector")
            self.assertEqual(vector.type.list_size, 3)

    def test_invalid_vector_batches_leave_schema_and_rows_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings, store = _write_store(Path(tmp))
            chunk = {
                "id": "a",
                "chunk": "first",
                "path": _src(settings, "a.txt"),
                "page_number": 1,
                "ordinal": 0,
            }
            chunks = [chunk, {**chunk, "id": "b", "ordinal": 1}]
            for vectors in (
                [[1.0]], [[1.0], [2.0], [3.0]], [[], []],
                [[1.0], [1.0, 2.0]], [[1.0, 2.0], [1.0]],
            ):
                with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                    store.upsert(chunks, vectors)
                self.assertIsNone(store._open_table())

            store.upsert([chunk], [[1.0, 2.0]])
            table = store._open_table()
            assert table is not None
            version = table.version
            with self.assertRaisesRegex(ValueError, "dimension"):
                store.upsert([{**chunk, "chunk": "replacement"}], [[1.0]])
            store._table = None
            table = store._open_table()
            assert table is not None
            self.assertEqual(table.version, version)
            self.assertEqual(store.resolve(["a"])[0]["text"], "first")

    def test_commit_needles_indexes_after_apply_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings, store = _write_store(Path(tmp))
            source = _src(settings, "a.txt")
            store.upsert(
                [
                    {
                        "id": "s1",
                        "chunk": "Bay 4 lockout.",
                        "path": source,
                        "page_number": 1,
                        "ordinal": 0,
                    }
                ],
                [[1.0, 0.0]],
            )
            from grain.needles.model import Needle

            store.upsert_needles(
                [Needle(key="bay 4", raw="Bay 4", kind="custom", span_id="s1", source=source)]
            )
            store.commit_needles()
            hits = store.needle_search(["bay 4"], limit=5)
            self.assertEqual([hit["id"] for hit in hits], ["s1"])

    def test_corpus_store_sha256_point_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            path = settings.raw_docs_dir / "a.txt"
            path.write_text("Lockout tagout before servicing.", encoding="utf-8")
            store = open_store_for_write(settings)
            from grain.ingest import Ingestor

            Ingestor(settings, embeddings=_FakeEmbeddings(), store=store).run()
            entry = store.get_manifest(str(path.resolve()))
            self.assertIsNotNone(entry)
            rows = store.manifests_for_sha256(entry.sha256)
            self.assertEqual([row.source for row in rows], [str(path.resolve())])
            self.assertEqual(store.document_row("default:a.txt")["sha256"], entry.sha256)
            store.close()


class CorpusMigrationTests(unittest.TestCase):
    def setUp(self):
        from grain.store.corpus import state_db_path

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings, store = _write_store(self.root)
        self.corpus_id = store.corpus_id
        path = self.settings.raw_docs_dir / "a.txt"
        path.write_text("Lockout tagout before servicing.", encoding="utf-8")
        Ingestor(self.settings, embeddings=_FakeEmbeddings(), store=store).run()
        self.count = store.count()
        self.assertGreater(self.count, 0)
        store.close()
        self.db = state_db_path(self.settings.lance_dir, self.corpus_id)

    def _query(self, sql: str):
        import sqlite3
        from contextlib import closing

        with closing(sqlite3.connect(self.db, isolation_level=None)) as con:
            return con.execute(sql).fetchall()

    def _version(self) -> int:
        return self._query("PRAGMA user_version")[0][0]

    def _downgrade_to_v1(self) -> None:
        from contextlib import closing

        from grain.store.sqlite import STATE_MIGRATIONS, connect_sqlite, migrate

        kept = {
            table: self._query(f"SELECT * FROM {table}")
            for table in ("corpus_meta", "corpus_roots", "active_state", "documents", "needles")
        }
        self.db.unlink()
        with closing(connect_sqlite(self.db)) as con:
            migrate(con, STATE_MIGRATIONS[:1], latest=1)
            for table, rows in kept.items():
                for row in rows:
                    values = row[:2] if table == "corpus_roots" else row
                    marks = ", ".join("?" for _ in values)
                    con.execute(f"INSERT INTO {table} VALUES ({marks})", values)
            con.execute(
                "INSERT INTO reader_suggestions (source_key, prefer, notes) "
                "VALUES ('default:a.txt', 'docling', 'kept')"
            )

    def test_only_writers_migrate_outdated_schema(self):
        from dataclasses import replace

        from grain.store import CorpusError
        from grain.store.corpus import (
            bound_corpus_roots,
            corpus_dir,
            open_corpus_state,
            open_corpus_store,
        )
        from grain.store.locking import corpus_writer_lock
        from grain.store.sqlite import STATE_USER_VERSION, SchemaError

        self._downgrade_to_v1()
        before = self.db.read_bytes()
        with self.assertRaisesRegex(CorpusError, "run `aleo-mill ingest` to upgrade"):
            open_corpus_store(self.settings)
        with self.assertRaisesRegex(SchemaError, "run `aleo-mill ingest` to upgrade"):
            bound_corpus_roots(self.settings)
        with self.assertRaisesRegex(SchemaError, "run `aleo-mill ingest` to upgrade"):
            with open_corpus_state(self.settings):
                pass
        other = self.root / "other"
        other.mkdir()
        with self.assertRaisesRegex(CorpusError, "root does not match"):
            open_corpus_store(replace(self.settings, raw_docs_dir=other), writable=True)
        with corpus_writer_lock(corpus_dir(self.settings.lance_dir, self.corpus_id)):
            with self.assertRaisesRegex(CorpusError, "writer is busy"):
                open_corpus_store(self.settings, writable=True)
        self.assertEqual(self._version(), 1)
        self.assertEqual(self.db.read_bytes(), before)

        store = open_corpus_store(self.settings, writable=True)
        try:
            self.assertEqual(store.count(), self.count)
            self.assertIsNotNone(store.document_row("default:a.txt"))
        finally:
            store.close()
        self.assertEqual(self._version(), STATE_USER_VERSION)
        self.assertEqual(
            self._query("SELECT source_key, page, prefer, notes FROM reader_suggestions"),
            [("default:a.txt", 0, "docling", "kept")],
        )
        open_corpus_store(self.settings).close()

    def test_init_corpus_migrates_for_cli_ingest(self):
        from grain.store import init_corpus
        from grain.store.sqlite import STATE_USER_VERSION

        self._downgrade_to_v1()
        self.assertEqual(init_corpus(self.settings), self.corpus_id)
        self.assertEqual(self._version(), STATE_USER_VERSION)

    def test_future_schema_fails_closed_for_readers_and_writers(self):
        from grain.store import CorpusError
        from grain.store.corpus import open_corpus_store
        from grain.store.sqlite import STATE_USER_VERSION

        future = STATE_USER_VERSION + 1
        self._query(f"PRAGMA user_version = {future}")
        for writable in (False, True):
            with self.subTest(writable=writable), self.assertRaisesRegex(
                CorpusError, "schema version is unsupported"
            ):
                open_corpus_store(self.settings, rebuild=writable, writable=writable)
        self.assertEqual(self._version(), future)


def _chunk(cid, source, page, ordinal, text="span text", headings=("H",)):
    return {"id": cid, "path": source, "page_number": page, "ordinal": ordinal,
            "chunk": text, "headings": list(headings)}


class BoundedSpanAccessTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.settings, self.store = _write_store(Path(tmp.name))
        self.addCleanup(self.store.close)
        self.doc = _src(self.settings, "it's manual.pdf")
        self.other = _src(self.settings, "other.pdf")

    def _put(self, chunks):
        self.store.upsert(chunks, [[1.0, 0.0, 0.0, 0.0]] * len(chunks))

    def _ids(self, hits):
        return [hit["id"] for hit in hits]

    def test_neighbors_follow_page_ordinal_id_across_gaps(self):
        import random

        chunks = [
            _chunk(f"s{page:02d}{ordinal}{tie}", self.doc, page, ordinal)
            for page in (1, 2, 7) for ordinal in range(3) for tie in "ab"
        ]
        chunks += [_chunk(f"o{i}", self.other, 2, i) for i in range(5)]
        chunks.append(_chunk("empty", self.doc, 2, 1, text=""))
        random.Random(7).shuffle(chunks)
        self._put(chunks)
        self.store.finalize_ingest()

        ordered = self.store.spans_for_source(self.doc)
        self.assertEqual(len(ordered), 18)
        for index in (0, 5, 6, 11, 17):
            hit = ordered[index]
            meta = hit["metadata"]
            locus = (meta["page"], meta["ordinal"], hit["id"])
            self.assertEqual(self.store.span_at(self.doc, hit["id"]), hit)
            self.assertEqual(
                self.store.span_neighbors(self.doc, locus, before=True, limit=5),
                ordered[:index][::-1][:5],
            )
            self.assertEqual(
                self.store.span_neighbors(self.doc, locus, before=False, limit=5),
                ordered[index + 1 : index + 6],
            )
        self.assertIsNone(self.store.span_at(self.doc, "o1"))
        self.assertIsNone(self.store.span_at(self.doc, "empty"))
        self.assertIsNone(self.store.span_at(self.doc, "missing"))

    def test_neighbor_query_uses_source_key_index(self):
        from grain.store.spans import _neighbor_query, lance_select_columns

        self._put([_chunk(f"s{i}", self.doc, 1 + i // 10, i % 10) for i in range(50)])
        self.store.finalize_ingest()
        tbl = self.store._open_table()
        plan = _neighbor_query(
            tbl, self.store._key_for(self.doc), (3, 4, "s24"),
            before=True, limit=4, select=lance_select_columns(tbl),
        ).explain_plan(True)
        self.assertIn("source_key_idx", plan)
        self.assertIn("fetch=4", plan)

    def test_neighbors_see_buffered_writes(self):
        self._put([_chunk(f"s{i}", self.doc, 1, i) for i in range(4)])
        with self.store.ingest_session(self.settings, rebuild=False):
            self._put([_chunk("new", self.doc, 1, 9)])
            self.store.delete_ids(["s2"])
            self.assertEqual(self.store.span_at(self.doc, "new")["id"], "new")
            self.assertIsNone(self.store.span_at(self.doc, "s2"))
            after = self.store.span_neighbors(self.doc, (1, 1, "s1"), before=False, limit=5)
            self.assertEqual(self._ids(after), ["s3", "new"])
            before = self.store.span_neighbors(self.doc, (1, 9, "new"), before=True, limit=2)
            self.assertEqual(self._ids(before), ["s3", "s1"])

    def test_iter_spans_streams_batches_from_one_snapshot(self):
        from unittest.mock import patch

        from grain.store import corpus, spans

        self._put([_chunk(f"s{i:03d}", self.doc, 1, i) for i in range(40)])
        pulled = []
        real = corpus.lance_scan

        class Counting:
            def __init__(self, reader):
                self.reader = reader

            def __next__(self):
                batch = next(self.reader)
                pulled.append(batch.num_rows)
                return batch

            def close(self):
                self.reader.close()

        with patch.object(spans, "SPAN_SCAN_BATCH", 8), patch.object(
            corpus, "lance_scan", lambda *a: Counting(real(*a))
        ):
            stream = self.store.iter_spans()
            first = next(stream)
            self.assertEqual(pulled, [8])
            self.store.delete_ids([f"s{i:03d}" for i in range(40) if f"s{i:03d}" != first["id"]])
            rest = list(stream)
        self.assertEqual(len(rest), 39)
        self.assertEqual(sum(pulled), 40)
        self.assertEqual(first["source"], self.doc)
        self.assertNotIn("vector", first)

    def test_iter_spans_closes_scan_when_pending_rows_stop(self):
        from unittest.mock import patch

        from grain.store import corpus

        self._put([_chunk(f"s{i:03d}", self.doc, 1, i) for i in range(4)])
        closed = []
        real = corpus.lance_scan

        class Tracking:
            def __init__(self, reader):
                self.reader = reader

            def __iter__(self):
                return self

            def __next__(self):
                return next(self.reader)

            def close(self):
                closed.append(True)
                self.reader.close()

        with self.store.ingest_session(self.settings, rebuild=False):
            self._put([_chunk("new", self.doc, 1, 9)])
            with patch.object(corpus, "lance_scan", lambda *a: Tracking(real(*a))):
                stream = self.store.iter_spans()
                first = next(stream)
                stream.close()
        self.assertEqual(first["id"], "new")
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
