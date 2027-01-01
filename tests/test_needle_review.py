"""Layer-2 discovery, HITL overrides, and apply rebuild."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from grain.needles import (
    NeedleOverrides,
    apply_needles,
    discover_needles,
    keys_from_query_with_overrides,
    load_applied_phrases,
    load_discovered,
    load_overrides,
    needles_for_chunks,
    write_discovered,
)
from grain.packs import activate
from grain.retrieve import retrieve
from grain.store import open_store_for_write
from mill.config import Settings


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class _FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_unit([1.0, 0.0, 0.0, 0.0]) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return _unit([1.0, 0.0, 0.0, 0.0])


def _settings(root: Path) -> Settings:
    return Settings(
        openai_base_url="http://127.0.0.1:9/v1",
        openai_api_key="local",
        llm_model="test",
        embedding_model="fake-embed",
        raw_docs_dir=root / "raw",
        lance_dir=root / "lance",
        store_backend="lance",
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
        retrieve_max_per_source=0,
        language_packs=("en",),
        context_packs=("base", "industrial"),
    )


def _seed_store(settings: Settings):
    settings.raw_docs_dir.mkdir(parents=True, exist_ok=True)
    store = open_store_for_write(settings)
    import json
    from grain.store.corpus import corpus_stamp

    store.write_stamp(json.dumps(corpus_stamp(settings), sort_keys=True))
    chunks = []
    for name, text, role, span_id in (
        ("a.txt", "Work at Bay 4 near North Boiler. Follow SOP-412.", "body", "a1"),
        ("b.txt", "Bay 4 isolation checklist. North Boiler valves listed.", "body", "b1"),
        ("c.txt", "Equipment ID: UNIT-99A. Model: X100.", "body", "c1"),
        ("toc.txt", "Table of Contents Bay 4 North Boiler", "toc", "toc1"),
    ):
        path = settings.raw_docs_dir / name
        path.write_text(text, encoding="utf-8")
        chunks.append(
            {
                "id": span_id,
                "chunk": text,
                "path": str(path.resolve()),
                "page_number": 1,
                "ordinal": 0,
                "role": role,
            }
        )
    vecs = [_unit([1.0, 0.0, 0.0, 0.0]) for _ in chunks]
    store.upsert(chunks, vecs)
    store.upsert_needles(needles_for_chunks(chunks))
    store.finalize_ingest()
    return store


class NeedleReviewTests(unittest.TestCase):
    def test_load_overrides_include_exclude_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "needles.yaml"
            path.write_text(
                "\n".join(
                    [
                        "include:",
                        "  - raw: lockout tagout",
                        "    key: loto",
                        "    aliases: [LOTO, lock-out]",
                        "exclude:",
                        "  - API",
                        "  - key: rfc",
                        "aliases:",
                        "  lock out: loto",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            ov = load_overrides(path)
            self.assertIn("api", ov.exclude)
            self.assertIn("rfc", ov.exclude)
            self.assertEqual(ov.aliases.get("lock-out"), "loto")
            self.assertEqual(ov.aliases.get("lock out"), "loto")
            self.assertEqual(len(ov.include), 1)
            self.assertEqual(ov.include[0]["key"], "loto")

    def test_discover_writes_layer2_in_df_band(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            hygiene = activate(settings.language_packs, settings.context_packs)
            store = _seed_store(settings)

            candidates = discover_needles(
                store, min_df=2, max_df_fraction=0.9, hygiene=hygiene
            )
            layer1 = [c for c in candidates if c.layer == 1]
            layer2 = [c for c in candidates if c.layer == 2]
            self.assertTrue(any(c.key == "sop-412" for c in layer1))
            keys2 = {c.key for c in layer2}
            self.assertIn("bay 4", keys2)
            self.assertIn("north boiler", keys2)
            # toc-only phrase shouldn't be the only source; Bay 4 appears in body docs
            path = write_discovered(settings, candidates)
            self.assertTrue(path.is_file())
            loaded = load_discovered(settings)
            self.assertTrue(any(c.key == "bay 4" for c in loaded))

    def test_apply_exclude_and_include_phrase(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            hygiene = activate(settings.language_packs, settings.context_packs)
            store = _seed_store(settings)

            candidates = discover_needles(
                store, min_df=2, max_df_fraction=0.9, hygiene=hygiene
            )
            write_discovered(settings, candidates)

            overrides = NeedleOverrides(
                include=[
                    {
                        "raw": "lockout tagout",
                        "key": "loto",
                        "kind": "custom",
                        "aliases": ["lock-out"],
                    }
                ],
                exclude={"north boiler"},
                aliases={"lock-out": "loto", "lockout tagout": "loto"},
            )
            # Put phrase into a span so include can hit
            extra = settings.raw_docs_dir / "d.txt"
            extra.write_text("Perform lockout tagout before Bay 4 work.", encoding="utf-8")
            store.upsert(
                [
                    {
                        "id": "d1",
                        "chunk": "Perform lockout tagout before Bay 4 work.",
                        "path": str(extra.resolve()),
                        "page_number": 1,
                        "ordinal": 0,
                        "role": "body",
                    }
                ],
                [_unit([1.0, 0.0, 0.0, 0.0])],
            )

            stats = apply_needles(store, settings, overrides=overrides)
            self.assertGreater(stats["needles_written"], 0)
            self.assertGreaterEqual(stats["include_keys"], 1)

            # Excluded Layer-2 key should not resolve via needle_search
            self.assertEqual(store.needle_search(["north boiler"], limit=5), [])
            # Bay 4 still present; include key present
            self.assertTrue(store.needle_search(["bay 4"], limit=5))
            hits = store.needle_search(["loto"], limit=5)
            self.assertTrue(hits)
            self.assertTrue(any(h["id"] == "d1" for h in hits))

            phrases = load_applied_phrases(settings)
            self.assertTrue(any("bay 4" in p or p == "bay 4" for p in phrases))
            self.assertIn("loto", phrases)

    def test_query_matcher_and_retrieve(self):
        overrides = NeedleOverrides(
            include=[{"raw": "Bay 4", "key": "bay 4", "kind": "custom", "aliases": []}],
            exclude=set(),
            aliases={"north boiler room": "north boiler"},
        )
        keys = keys_from_query_with_overrides(
            "shutdown at Bay 4 near the north boiler room",
            phrases=["bay 4", "north boiler"],
            overrides=overrides,
        )
        self.assertIn("bay 4", keys)
        self.assertIn("north boiler", keys)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            hygiene = activate(settings.language_packs, settings.context_packs)
            store = _seed_store(settings)
            candidates = discover_needles(
                store, min_df=2, max_df_fraction=0.9, hygiene=hygiene
            )
            write_discovered(settings, candidates)
            apply_needles(store, settings, overrides=NeedleOverrides())

            emb = _FakeEmbeddings()
            hits = retrieve(settings, "Bay 4", embeddings=emb, store=store)
            self.assertTrue(hits)
            self.assertTrue(
                any("Bay 4" in (h.get("text") or "") for h in hits)
            )

    def test_sibling_roots_cannot_share_needle_overrides(self) -> None:
        from grain.needles.review import save_overrides_state
        from grain.store.corpus import init_corpus

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = _settings(root / "left")
            right = _settings(root / "right")
            left.raw_docs_dir.mkdir(parents=True)
            right.raw_docs_dir.mkdir(parents=True)
            sibling = root / "needles.yaml"
            sibling.write_text("exclude:\n  - shared\n", encoding="utf-8")
            init_corpus(left)
            init_corpus(right)
            save_overrides_state(
                left,
                NeedleOverrides(exclude={"left-only"}),
            )
            self.assertIn("left-only", load_overrides(left).exclude)
            self.assertEqual(load_overrides(right).exclude, set())
            self.assertFalse(load_overrides(right).is_excluded("shared"))

    def test_overrides_round_trip_keeps_include_aliases(self) -> None:
        from grain.needles.review import save_overrides_state
        from grain.store.corpus import init_corpus

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            init_corpus(settings)
            overrides = NeedleOverrides(
                include=[
                    {
                        "raw": "lockout tagout",
                        "key": "loto",
                        "kind": "custom",
                        "aliases": ["lock-out"],
                    }
                ],
                exclude={"north boiler"},
                aliases={"lock-out": "loto", "lockout tagout": "loto"},
            )
            save_overrides_state(settings, overrides)
            loaded = load_overrides(settings)
            self.assertEqual(len(loaded.include), 1)
            self.assertEqual(loaded.include[0]["key"], "loto")
            self.assertIn("lock-out", loaded.include[0]["aliases"])
            self.assertEqual(loaded.aliases.get("lock-out"), "loto")
            save_overrides_state(settings, loaded)
            again = load_overrides(settings)
            self.assertIn("lock-out", again.include[0]["aliases"])

    def test_apply_needles_bumps_revision_and_commits_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            store = _seed_store(settings)
            try:
                before = int(
                    store._con.execute(
                        "SELECT revision FROM active_state WHERE one = 1"
                    ).fetchone()[0]
                )
                overrides = NeedleOverrides(
                    include=[
                        {
                            "raw": "Bay 4",
                            "key": "bay 4",
                            "kind": "custom",
                            "aliases": [],
                        }
                    ],
                    exclude={"unit-99a"},
                )
                stats = apply_needles(store, settings, overrides=overrides)
                self.assertGreater(stats["needles_written"], 0)
                after = int(
                    store._con.execute(
                        "SELECT revision FROM active_state WHERE one = 1"
                    ).fetchone()[0]
                )
                self.assertGreater(after, before)
                loaded = load_overrides(settings)
                self.assertEqual(loaded.include[0]["key"], "bay 4")
                self.assertIn("unit-99a", loaded.exclude)
            finally:
                store.close()

    def test_apply_needles_rolls_back_overrides_with_the_transaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            store = _seed_store(settings)
            try:
                before = load_overrides(settings)
                with patch(
                    "grain.store.corpus.replace_sqlite_needles",
                    side_effect=RuntimeError("boom"),
                ):
                    with self.assertRaises(RuntimeError):
                        apply_needles(
                            store,
                            settings,
                            overrides=NeedleOverrides(exclude={"lockout"}),
                        )
                after = load_overrides(settings)
                self.assertEqual(after.exclude, before.exclude)
                self.assertEqual(after.include, before.include)
            finally:
                store.close()


def _reference_discover(spans, *, min_df, max_df_fraction, hygiene):
    """The pre-streaming algorithm, kept as an oracle."""
    from grain.needles import review
    from grain.needles.extract import extract_needles

    n_docs = max(1, len({str(r.get("source") or "") for r in spans if r.get("source")}))
    max_df = max(min_df, int(n_docs * max_df_fraction))
    stats = {}

    def bump(key, kind, layer, raw, source):
        slot = stats.setdefault((key, kind, layer), {"sources": set(), "count": 0, "samples": []})
        slot["count"] += 1
        if source:
            slot["sources"].add(source)
        if raw and raw not in slot["samples"] and len(slot["samples"]) < 5:
            slot["samples"].append(raw)

    for row in spans:
        if str(row.get("role") or "body") in review._SKIP_ROLES:
            continue
        text, source = str(row.get("text") or ""), str(row.get("source") or "")
        if not text.strip():
            continue
        for needle in extract_needles(text, hygiene=hygiene):
            bump(needle.key, needle.kind, 1, needle.raw, source)
        for raw, kind, key in review._layer2_candidates(text, hygiene):
            bump(key, kind, 2, raw, source)
    out = []
    for (key, kind, layer), slot in stats.items():
        df = len(slot["sources"])
        if layer == 2 and (df < min_df or df > max_df):
            continue
        out.append(review.DiscoveredCandidate(key, kind, df, slot["count"], tuple(slot["samples"]), layer))
    out.sort(key=lambda c: (-c.layer, -c.df, -c.count, c.key))
    return out


class _StreamStore:
    def __init__(self, rows):
        self.rows = rows
        self.pulled = 0

    def count(self):
        return len(self.rows)

    def iter_spans(self):
        for row in self.rows:
            self.pulled += 1
            yield row


class StreamingDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.hygiene = activate(("en",), ("base", "industrial"))

    def _rows(self):
        import random

        rng = random.Random(3)
        phrases = ["Bay 4", "bay 4", "North Boiler", "NORTH BOILER", "South Pump", "SOP-412",
                   "OSHA 29 CFR 1910.147", "UNIT-99A", "x100b", "X100B", "West Gate"]
        rows = []
        for doc in range(12):
            for _ in range(6):
                rows.append({
                    "source": f"/raw/{doc}.txt",
                    "role": rng.choice(["body"] * 6 + ["toc", ""]),
                    "text": "Check " + " and ".join(rng.sample(phrases, 3)) + f" near tag{doc}q.",
                })
        rows += [{"source": "/raw/only-toc.txt", "role": "toc", "text": "Bay 4"},
                 {"source": "", "text": "Follow SOP-412 at Bay 4."},
                 {"source": "/raw/blank.txt", "text": "  "}]
        return rows

    def test_streamed_counts_match_reference(self):
        import random

        grouped = self._rows()
        mixed = list(grouped)
        random.Random(5).shuffle(mixed)
        for rows in (grouped, mixed, []):
            for min_df, fraction in ((0, 0.5), (1, 1.0), (2, 0.2), (3, 0.6)):
                with self.subTest(n=len(rows), min_df=min_df, fraction=fraction):
                    expected = _reference_discover(
                        rows,
                        min_df=min_df,
                        max_df_fraction=fraction,
                        hygiene=self.hygiene,
                    )
                    got = discover_needles(
                        _StreamStore(rows),
                        min_df=min_df,
                        max_df_fraction=fraction,
                        hygiene=self.hygiene,
                    )
                    self.assertEqual(got, expected)
        self.assertTrue(any(c.layer == 2 for c in discover_needles(
            _StreamStore(grouped), min_df=2, max_df_fraction=1.0, hygiene=self.hygiene)))

    def test_discovery_consumes_spans_as_they_arrive(self):
        from grain.needles import review

        store = _StreamStore(self._rows())
        seen = []
        real = review._layer2_candidates
        events = []
        with patch.object(review, "_layer2_candidates",
                          lambda text, hygiene=None: seen.append(store.pulled) or real(text, hygiene)):
            discover_needles(store, on_progress=events.append, hygiene=self.hygiene)
        self.assertLessEqual(seen[0], 7)
        self.assertEqual((events[0].current, events[0].total), (1, len(store.rows)))
        self.assertEqual((events[-1].current, events[-1].total), (len(store.rows), len(store.rows)))

    def test_write_discovered_batches_atomically(self):
        import sqlite3
        from contextlib import contextmanager

        from grain.needles import review
        from grain.store.corpus import init_corpus

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir()
            init_corpus(settings)
            cands = [review.DiscoveredCandidate(f"k{i}", "custom", 2, 3, ("K",), 2) for i in range(25)]
            sizes = []
            real = review.open_corpus_state

            class Spy:
                def __init__(self, con):
                    self.con = con

                def execute(self, *args):
                    return self.con.execute(*args)

                def executemany(self, sql, batch):
                    sizes.append(len(batch))
                    return self.con.executemany(sql, batch)

            @contextmanager
            def spy(*args, **kwargs):
                with real(*args, **kwargs) as con:
                    yield Spy(con)

            with patch.object(review, "_DISCOVERED_BATCH", 10), patch.object(
                review, "open_corpus_state", spy
            ):
                write_discovered(settings, iter(cands))
                self.assertEqual(sizes, [10, 10, 5])
                self.assertEqual(set(load_discovered(settings)), set(cands))
                with self.assertRaises(sqlite3.IntegrityError):
                    write_discovered(settings, [*cands[:12], cands[0]])
            self.assertEqual(set(load_discovered(settings)), set(cands))


if __name__ == "__main__":
    unittest.main()
