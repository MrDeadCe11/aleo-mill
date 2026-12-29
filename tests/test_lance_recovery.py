"""Checkpoint 2A: can one write span LanceDB and SQLite and survive a killed process?

LanceDB holds `spans`; SQLite (WAL) holds everything else, including which Lance version
is live. The engines share no transaction, so the writer records its intent first:

    1. commit `pending_ops(spans_gen, committed_lance_version)`
    2. change Lance `spans` and refresh its indexes
    3. commit documents, needles and `active_state` together, and clear `pending_ops`

Readers take `active_state` from SQLite and pin that Lance version; they never read HEAD.
This is a feasibility model of that protocol on synthetic data. It uses no Mill storage code.
A killed process is covered. Power loss is not: Lance does not fsync what it writes.
"""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import shutil
import signal
import sqlite3
import tempfile
import time
import unittest
import warnings
from contextlib import closing
from datetime import timedelta
from operator import itemgetter
from pathlib import Path
from unittest.mock import patch

import lancedb
import pyarrow as pa
from lancedb.index import FTS, BTree

SPANS_PER_DOC = 40
BATCH_ROWS = 32
DIM = 4
WAIT_S = 60

SCHEMA = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("text", pa.string(), nullable=False),
        pa.field("source_key", pa.string(), nullable=False),
        pa.field("page", pa.int64(), nullable=False),
        pa.field("ordinal", pa.int64(), nullable=False),
        pa.field("vector", pa.list_(pa.float32(), DIM), nullable=False),
    ]
)

DDL = """
CREATE TABLE active_state (
    one INTEGER PRIMARY KEY CHECK (one = 1),
    revision INTEGER NOT NULL,
    spans_gen INTEGER NOT NULL,
    spans_lance_version INTEGER NOT NULL
) STRICT;
CREATE TABLE documents (source_key TEXT PRIMARY KEY, body TEXT NOT NULL) STRICT;
CREATE TABLE needles (
    key TEXT PRIMARY KEY,
    span_id TEXT NOT NULL,
    source_key TEXT NOT NULL REFERENCES documents(source_key) ON DELETE CASCADE
) STRICT;
CREATE TABLE pending_ops (
    one INTEGER PRIMARY KEY CHECK (one = 1),
    spans_gen INTEGER NOT NULL,
    committed_lance_version INTEGER NOT NULL
) STRICT;
"""

# A corpus maps source_key to a body word. A change maps source_key to its new body,
# or to None to remove the document.
Corpus = dict[str, str]
Change = dict[str, str | None]

A: Corpus = {"default:d0.pdf": "alpha", "default:d1.pdf": "alpha", "default:d2.pdf": "alpha"}
# One edit, one removal, one addition; d2 is untouched.
TO_B: Change = {"default:d0.pdf": "bravo", "default:d1.pdf": None, "default:d3.pdf": "bravo"}
TO_C: Change = {"default:d2.pdf": "charlie", "default:d4.pdf": "charlie"}


def changed(corpus: Corpus, change: Change) -> Corpus:
    merged = {**corpus, **change}
    return {key: body for key, body in merged.items() if body is not None}


def span_rows(corpus: Corpus) -> list[dict]:
    rows = []
    for source_key, body in sorted(corpus.items()):
        for ordinal in range(SPANS_PER_DOC):
            page = ordinal // 10 + 1
            text = f"valve {body} step {ordinal} of {source_key}"
            digest = hashlib.sha256(f"{source_key}\n{page}\n{ordinal}\n{text}".encode()).digest()
            rows.append(
                {
                    "id": digest.hex()[:16],
                    "text": text,
                    "source_key": source_key,
                    "page": page,
                    "ordinal": ordinal,
                    "vector": [float(b) + 1.0 for b in digest[:DIM]],
                }
            )
    return rows


def needle_rows(corpus: Corpus) -> list[tuple[str, str, str]]:
    return [
        (f"TAG-{row['source_key']}-{row['ordinal']}", row["id"], row["source_key"])
        for row in span_rows(corpus)
        if row["ordinal"] % 10 == 0
    ]


def expected(corpus: Corpus) -> dict:
    """What a complete read of `corpus` returns, whichever engine each part comes from."""
    rows = span_rows(corpus)
    texts = {row["id"]: row["text"] for row in rows}
    needles = sorted(needle_rows(corpus))
    return {
        "documents": corpus,
        "spans": sorted(rows, key=itemgetter("id")),
        "needles": needles,
        "needle_texts": {key: texts[span_id] for key, span_id, _ in needles},
        "fts_ids": sorted(texts),
        "source_ids": sorted(row["id"] for row in rows if row["source_key"] == "default:d1.pdf"),
        "nearest_ids": [row["id"] for row in rows[:1]],
    }


# --- storage model -----------------------------------------------------------------------


def connect(root: Path) -> sqlite3.Connection:
    # Autocommit: every transaction below is an explicit BEGIN.
    con = sqlite3.connect(root / "state.db", isolation_level=None, timeout=WAIT_S)
    con.execute("PRAGMA synchronous=FULL")
    con.execute("PRAGMA foreign_keys=ON")
    return con


def generation_dir(root: Path, gen: int) -> Path:
    return root / "generations" / f"spans_g{gen}" / "lance"


def open_spans(root: Path, gen: int):
    return lancedb.connect(generation_dir(root, gen)).open_table("spans")


def add_spans(table, rows: list[dict]) -> None:
    """Stream bounded Arrow batches as a single Lance version."""
    if rows:
        batches = (
            pa.RecordBatch.from_pylist(rows[start : start + BATCH_ROWS], schema=SCHEMA)
            for start in range(0, len(rows), BATCH_ROWS)
        )
        table.add(pa.RecordBatchReader.from_batches(SCHEMA, batches))


def refresh_indexes(table) -> None:
    # optimize() also prunes old versions. SQLite may still name one as the rollback
    # target, even if the previous write was months ago. Only replace indexes here.
    fts = FTS(with_position=True, lower_case=True, remove_stop_words=True)
    for column, config in (("text", fts), ("id", BTree()), ("source_key", BTree())):
        table.create_index(column, config=config, replace=True)


def create_generation(root: Path, gen: int, corpus: Corpus):
    path = generation_dir(root, gen)
    path.mkdir(parents=True)
    table = lancedb.connect(path).create_table("spans", schema=SCHEMA)
    add_spans(table, span_rows(corpus))
    refresh_indexes(table)
    return table


def active_state(con: sqlite3.Connection) -> tuple[int, int, int]:
    return con.execute(
        "SELECT revision, spans_gen, spans_lance_version FROM active_state"
    ).fetchone()


def write_state(con: sqlite3.Connection, change: Change, gen: int, version: int) -> None:
    """Body of the publishing transaction. The caller commits."""
    for source_key, body in change.items():
        con.execute("DELETE FROM documents WHERE source_key = ?", (source_key,))
        if body is not None:
            con.execute("INSERT INTO documents VALUES (?, ?)", (source_key, body))
    con.executemany("INSERT INTO needles VALUES (?, ?, ?)", needle_rows(changed({}, change)))
    con.execute(
        "UPDATE active_state SET revision = revision + 1, spans_gen = ?, spans_lance_version = ?",
        (gen, version),
    )
    con.execute("DELETE FROM pending_ops")


def create_store(root: Path, corpus: Corpus) -> None:
    table = create_generation(root, 1, corpus)
    with closing(connect(root)) as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(DDL)
        con.execute("BEGIN IMMEDIATE")
        con.execute("INSERT INTO active_state VALUES (1, 0, 1, ?)", (table.version,))
        write_state(con, dict(corpus), 1, table.version)
        con.execute("COMMIT")


def recover(con: sqlite3.Connection, root: Path, reached=lambda name: None) -> bool:
    """Undo a write that never published. Safe to repeat. Returns whether one was found."""
    pending = con.execute("SELECT spans_gen, committed_lance_version FROM pending_ops").fetchone()
    _revision, gen, version = active_state(con)
    table = open_spans(root, gen)
    if pending is None:
        if table.version != version:
            raise RuntimeError(f"unexplained Lance version {table.version}, expected {version}")
        return False
    if pending != (gen, version):
        raise RuntimeError(f"pending write {pending} does not match active {(gen, version)}")
    if table.version != version:
        table.restore(version)
    reached("restored")
    # `restore` adds a version instead of moving HEAD back. Publish the new number:
    # cleanup keeps HEAD only, and would delete the version the old number names.
    con.execute("BEGIN IMMEDIATE")
    con.execute("UPDATE active_state SET spans_lance_version = ?", (table.version,))
    con.execute("DELETE FROM pending_ops")
    con.execute("COMMIT")
    return True


def apply_change(con: sqlite3.Connection, root: Path, change: Change, reached) -> None:
    _revision, gen, version = active_state(con)
    con.execute("INSERT INTO pending_ops VALUES (1, ?, ?)", (gen, version))
    reached("pending")
    table = open_spans(root, gen)
    keys = ", ".join(f"'{key}'" for key in change)
    table.delete(f"source_key IN ({keys})")
    reached("deleted")
    add_spans(table, span_rows(changed({}, change)))
    reached("added")
    refresh_indexes(table)
    con.execute("BEGIN IMMEDIATE")
    write_state(con, change, gen, table.version)
    reached("before_commit")
    con.execute("COMMIT")
    reached("after_commit")


def swap_generation(con: sqlite3.Connection, root: Path, corpus: Corpus, reached) -> None:
    """Rebuild into a new directory, then flip to it in one SQLite commit."""
    _revision, gen, _version = active_state(con)
    old = {row[0]: None for row in con.execute("SELECT source_key FROM documents")}
    table = create_generation(root, gen + 1, corpus)
    con.execute("BEGIN IMMEDIATE")
    write_state(con, {**old, **corpus}, gen + 1, table.version)
    reached("before_commit")
    con.execute("COMMIT")
    reached("after_commit")


class Reader:
    """A query-side handle, kept open across revisions like a long-lived Mill process."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.con = connect(root)
        self.con.execute("PRAGMA query_only=ON")
        self.gen: int | None = None
        self.table = None
        self.state: dict = {}

    def pin(self, midway=lambda: None) -> int:
        """Fix one revision: SQLite rows from one snapshot, and the Lance version they name."""
        self.con.execute("BEGIN")
        revision, gen, version = active_state(self.con)
        midway()
        self.state = {
            "revision": revision,
            "documents": dict(self.con.execute("SELECT source_key, body FROM documents")),
            "needles": self.con.execute(
                "SELECT key, span_id, source_key FROM needles ORDER BY key"
            ).fetchall(),
        }
        self.con.execute("COMMIT")
        if gen != self.gen:
            self.table = open_spans(self.root, gen)
            self.gen = gen
        self.table.checkout(version)
        return revision

    def finish(self) -> dict:
        """Query Lance at the pinned version, through every index."""
        table = self.table
        rows = table.to_arrow().to_pylist()
        limit = len(rows) + 1000  # room for rows that should not be there
        fts = table.search("valve", query_type="fts").select(["id", "_score"]).limit(limit)
        # B deletes this source; a rollback must recover its index entries too.
        source = table.search().where("source_key = 'default:d1.pdf'").select(["id"]).limit(limit)
        needles = self.state["needles"]
        needle_ids = ", ".join(f"'{span_id}'" for _, span_id, _ in needles)
        by_id = {}
        if needle_ids:
            found = table.search().where(f"id IN ({needle_ids})").select(["id", "text"])
            by_id = {row["id"]: row["text"] for row in found.limit(limit).to_list()}
        # Derive the query from SQLite, not from the vectors under test.
        fixtures = span_rows(self.state["documents"])
        probe = fixtures[0]["vector"] if fixtures else [1.0] * DIM
        nearest = table.search(probe).metric("cosine").select(["id", "_distance"]).limit(1).to_list()
        return {
            **self.state,
            "spans": sorted(rows, key=itemgetter("id")),
            "needle_texts": {k: by_id.get(sid) for k, sid, _ in needles},
            "fts_ids": sorted(row["id"] for row in fts.to_list()),
            "source_ids": sorted(row["id"] for row in source.to_list()),
            "nearest_ids": [row["id"] for row in nearest],
        }

    def read(self) -> dict:
        self.pin()
        return self.finish()


# --- child processes ---------------------------------------------------------------------


def _reader_process(root: Path, conn) -> None:
    reader = Reader(root)
    conn.send("ready")
    while (command := conn.recv()) != "stop":
        try:
            conn.send(getattr(reader, command)())
        except Exception as exc:  # reported to, and failed by, the parent
            conn.send(f"{type(exc).__name__}: {exc}")


def _writer_process(root: Path, conn, work: list[tuple], kill_at: str, pause: bool) -> None:
    """Recover, then run `work`. SIGKILL itself at `kill_at`, or report every boundary."""

    def reached(name: str) -> None:
        if name == kill_at:
            os.kill(os.getpid(), signal.SIGKILL)
        if pause:
            conn.send(name)
            conn.recv()

    with closing(connect(root)) as con:
        recovered = recover(con, root, reached)
        for kind, payload in work:
            {"change": apply_change, "swap": swap_generation}[kind](con, root, payload, reached)
    conn.send({"recovered": recovered})


class LanceRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ctx = multiprocessing.get_context("spawn")

    def _start(self, target, *args):
        parent, child = self.ctx.Pipe()
        proc = self.ctx.Process(target=target, args=(self.root, child, *args), daemon=True)
        proc.start()
        child.close()
        self.addCleanup(parent.close)
        self.addCleanup(proc.join, WAIT_S)
        self.addCleanup(proc.kill)
        return proc, parent

    def _recv(self, conn):
        self.assertTrue(conn.poll(WAIT_S), "child process did not answer")
        return conn.recv()

    def _ask(self, conn, command: str):
        conn.send(command)
        return self._recv(conn)

    def _reader(self):
        _proc, conn = self._start(_reader_process)
        self.assertEqual(self._recv(conn), "ready")
        return conn

    def _write(self, *work: tuple) -> dict:
        """Run a writer in a fresh process to completion."""
        proc, conn = self._start(_writer_process, list(work), "", False)
        result = self._recv(conn)
        proc.join(WAIT_S)
        self.assertEqual(proc.exitcode, 0)
        return result

    def _killed_write(self, kill_at: str, *work: tuple) -> None:
        proc, _conn = self._start(_writer_process, list(work), kill_at, False)
        proc.join(WAIT_S)
        self.assertEqual(proc.exitcode, -signal.SIGKILL)

    def _paused_write(self, *work: tuple):
        """Yield each boundary while the writer process waits there."""
        proc, conn = self._start(_writer_process, list(work), "", True)
        while isinstance(message := self._recv(conn), str):
            yield message
            conn.send("go")
        proc.join(WAIT_S)
        self.assertEqual(proc.exitcode, 0)

    def _state(self) -> tuple[tuple[int, int, int], list]:
        with closing(connect(self.root)) as con:
            self.assertEqual(con.execute("PRAGMA integrity_check").fetchall(), [("ok",)])
            self.assertEqual(con.execute("PRAGMA journal_mode").fetchone(), ("wal",))
            return active_state(con), con.execute("SELECT * FROM pending_ops").fetchall()

    def _head(self, gen: int = 1) -> int:
        return open_spans(self.root, gen).version

    def assertSnapshot(self, got, revision: int, corpus: Corpus) -> None:
        self.assertEqual(got, {"revision": revision, **expected(corpus)})

    def assertIndexed(self, gen: int = 1) -> None:
        """Every row is in every index, and id/source_key filters use theirs."""
        table = open_spans(self.root, gen)
        self.assertEqual(
            {(i.name, i.index_type) for i in table.list_indices()},
            {("text_idx", "FTS"), ("id_idx", "BTree"), ("source_key_idx", "BTree")},
        )
        for name in ("text_idx", "id_idx", "source_key_idx"):
            stats = table.index_stats(name)
            self.assertEqual(stats.num_unindexed_rows, 0, name)
            self.assertEqual(stats.num_indexed_rows, table.count_rows(), name)
        for column in ("id", "source_key"):
            plan = table.search().where(f"{column} = 'x'").explain_plan()
            self.assertIn(f"@{column}_idx(BTree)", plan)

    def test_batched_write_is_one_version_with_working_indexes(self):
        create_store(self.root, A)
        self.assertGreater(len(span_rows(A)), 3 * BATCH_ROWS)
        # Create, one streamed add, three indexes. Not one version per batch or document.
        self.assertEqual(self._head(), 5)
        self.assertIndexed()
        self.assertSnapshot(Reader(self.root).read(), 1, A)

    def test_index_refresh_never_runs_age_based_cleanup_before_publication(self):
        create_store(self.root, A)

        def check_boundary(name):
            if name == "before_commit":
                self.assertIndexed()  # B is indexed, but SQLite still points to A.
                reader = Reader(self.root)
                with closing(reader.con):
                    self.assertSnapshot(reader.read(), 1, A)

        # A freshly created fixture would survive the default seven-day cutoff.
        # Forbid the pruning API so the result doesn't depend on the age of A.
        with (
            patch.object(lancedb.table.LanceTable, "optimize", side_effect=AssertionError("prune")),
            closing(connect(self.root)) as con,
        ):
            apply_change(con, self.root, TO_B, check_boundary)
        self.assertSnapshot(Reader(self.root).read(), 2, changed(A, TO_B))

    def test_kill_before_commit_rolls_back_and_never_resurrects_the_lost_write(self):
        for kill_at in ("pending", "deleted", "added", "before_commit"):
            with self.subTest(kill_at=kill_at):
                self._fresh_root()
                create_store(self.root, A)
                active, _ = self._state()
                self._killed_write(kill_at, ("change", TO_B))

                # SQLite still names A and holds the evidence; Lance HEAD has moved on.
                state, pending = self._state()
                self.assertEqual(state, active)
                self.assertEqual(pending, [(1, active[1], active[2])])
                if kill_at == "pending":
                    self.assertEqual(self._head(), active[2])
                else:
                    self.assertGreater(self._head(), active[2])
                # Readers are right even before any writer has recovered.
                reader = self._reader()
                self.assertSnapshot(self._ask(reader, "read"), 1, A)

                self.assertEqual(self._write(), {"recovered": True})
                state, pending = self._state()
                self.assertEqual((state[0], state[2], pending), (1, self._head(), []))
                self.assertIndexed()
                self.assertSnapshot(self._ask(reader, "read"), 1, A)

                self.assertEqual(self._write(("change", TO_C)), {"recovered": False})
                self.assertIndexed()
                self.assertSnapshot(self._ask(reader, "read"), 2, changed(A, TO_C))

    def test_kill_after_commit_keeps_the_write(self):
        create_store(self.root, A)
        self._killed_write("after_commit", ("change", TO_B))
        state, pending = self._state()
        self.assertEqual((state[0], state[2], pending), (2, self._head(), []))
        b = changed(A, TO_B)
        self.assertSnapshot(Reader(self.root).read(), 2, b)
        self.assertEqual(self._write(("change", TO_C)), {"recovered": False})
        self.assertIndexed()
        self.assertSnapshot(Reader(self.root).read(), 3, changed(b, TO_C))

    def test_kill_during_recovery_can_be_repeated(self):
        create_store(self.root, A)
        self._killed_write("before_commit", ("change", TO_B))
        for _ in range(2):
            self._killed_write("restored")
            self.assertEqual(len(self._state()[1]), 1)
            self.assertSnapshot(Reader(self.root).read(), 1, A)
        self.assertEqual(self._write(("change", TO_C)), {"recovered": True})
        self.assertSnapshot(Reader(self.root).read(), 2, changed(A, TO_C))

    def test_recovered_version_survives_cleanup(self):
        create_store(self.root, A)
        (_, _, before), _ = self._state()
        self._killed_write("before_commit", ("change", TO_B))
        self._write()
        (_, _, after), _ = self._state()
        self.assertGreater(after, before)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # warns that zero age breaks readers
            open_spans(self.root, 1).optimize(
                cleanup_older_than=timedelta(0), delete_unverified=True
            )
        # The number SQLite held before recovery now names nothing.
        with self.assertRaisesRegex(ValueError, "no longer exists"):
            open_spans(self.root, 1).checkout(before)
        self.assertSnapshot(Reader(self.root).read(), 1, A)

    def test_unexplained_lance_version_stops_the_writer(self):
        create_store(self.root, A)
        open_spans(self.root, 1).delete("source_key = 'default:d0.pdf'")
        with closing(connect(self.root)) as con:
            with self.assertRaisesRegex(RuntimeError, "unexplained Lance version"):
                recover(con, self.root)
        self.assertSnapshot(Reader(self.root).read(), 1, A)

    def test_reader_sees_all_of_a_or_all_of_b_at_every_boundary(self):
        create_store(self.root, A)
        b = changed(A, TO_B)
        reader, in_flight = self._reader(), self._reader()
        self.assertEqual(self._ask(in_flight, "pin"), 1)
        seen = []
        for boundary in self._paused_write(("change", TO_B)):
            seen.append(boundary)
            done = boundary == "after_commit"
            with self.subTest(boundary=boundary):
                self.assertSnapshot(self._ask(reader, "read"), 2 if done else 1, b if done else A)
                # A query that began on A finishes on A.
                self.assertSnapshot(self._ask(in_flight, "finish"), 1, A)
        # "restored" is absent: there was nothing to recover.
        self.assertEqual(seen, ["pending", "deleted", "added", "before_commit", "after_commit"])
        self.assertSnapshot(self._ask(in_flight, "read"), 2, b)

    def test_commit_between_a_readers_queries_does_not_mix_revisions(self):
        """The race below rarely lands in this window, so force it."""
        create_store(self.root, A)
        reader = Reader(self.root)
        self.assertEqual(reader.pin(midway=lambda: self._write(("change", TO_B))), 1)
        self.assertSnapshot(reader.finish(), 1, A)
        self.assertSnapshot(reader.read(), 2, changed(A, TO_B))

    def test_reader_racing_an_unpaused_writer_never_sees_a_mix(self):
        create_store(self.root, A)
        corpora, work = {1: A}, []
        for revision in range(2, 14):
            word = f"word{revision}"
            change: Change = {"default:d0.pdf": word, f"default:n{revision}.pdf": word}
            if revision > 2:
                change[f"default:n{revision - 1}.pdf"] = None
            corpora[revision] = changed(corpora[revision - 1], change)
            work.append(("change", change))
        reader, in_flight = self._reader(), self._reader()
        seen = []
        # Race freely within each burst. Hold a query across all four commits
        # and sample the published revision between bursts even on a busy host.
        for start in range(0, len(work), 4):
            burst = work[start : start + 4]
            before = start + 1
            after = before + len(burst)
            self.assertEqual(self._ask(in_flight, "pin"), before)
            proc, conn = self._start(_writer_process, burst, "", False)
            deadline = time.monotonic() + WAIT_S
            while not conn.poll(0):
                self.assertLess(time.monotonic(), deadline, "writer stalled")
                got = self._ask(reader, "read")
                self.assertIsInstance(got, dict, got)
                self.assertIn(got["revision"], range(before, after + 1))
                self.assertSnapshot(got, got["revision"], corpora[got["revision"]])
                seen.append(got["revision"])
            self.assertEqual(self._recv(conn), {"recovered": False})
            proc.join(WAIT_S)
            self.assertEqual(proc.exitcode, 0)
            self.assertSnapshot(self._ask(in_flight, "finish"), before, corpora[before])
            published = self._ask(reader, "read")
            self.assertSnapshot(published, after, corpora[after])
            seen.append(published["revision"])
        self.assertEqual(seen, sorted(seen))
        self.assertGreater(len(set(seen)), 2, seen)
        self.assertSnapshot(self._ask(reader, "read"), 13, corpora[13])

    def test_reader_reopens_after_a_generation_swap(self):
        create_store(self.root, A)
        c = changed(A, TO_C)
        reader, in_flight = self._reader(), self._reader()
        self.assertSnapshot(self._ask(reader, "read"), 1, A)
        self.assertEqual(self._ask(in_flight, "pin"), 1)
        for boundary in self._paused_write(("swap", c)):
            done = boundary == "after_commit"
            with self.subTest(boundary=boundary):
                self.assertSnapshot(self._ask(reader, "read"), 2 if done else 1, c if done else A)
                # The old generation is still on disk, so a query already on it completes.
                self.assertSnapshot(self._ask(in_flight, "finish"), 1, A)
        self.assertEqual(self._state()[0][:2], (2, 2))
        self.assertIndexed(gen=2)
        shutil.rmtree(generation_dir(self.root, 1).parent)
        for conn in (reader, in_flight):
            self.assertSnapshot(self._ask(conn, "read"), 2, c)

    def test_empty_tables_read_as_empty_and_can_be_refilled(self):
        create_store(self.root, {})
        reader = self._reader()
        self.assertSnapshot(self._ask(reader, "read"), 1, {})
        self._killed_write("before_commit", ("change", dict(A)))
        self.assertSnapshot(self._ask(reader, "read"), 1, {})
        self.assertEqual(self._write(("change", dict(A))), {"recovered": True})
        self.assertSnapshot(self._ask(reader, "read"), 2, A)
        self.assertIndexed()
        self._write(("change", {key: None for key in A}))
        self.assertSnapshot(self._ask(reader, "read"), 3, {})
        self._write(("change", dict(A)))
        self.assertSnapshot(self._ask(reader, "read"), 4, A)
        self.assertIndexed()

    def _fresh_root(self) -> None:
        self.root = Path(tempfile.mkdtemp(dir=self.root))


if __name__ == "__main__":
    unittest.main()
