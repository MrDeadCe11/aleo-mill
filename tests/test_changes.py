"""ChangeBatch validation, empty-batch no-op, and indexed targeted plans."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from grain.changes import (
    CHANGE_ADD,
    CHANGE_EDIT,
    CHANGE_REMOVE,
    CHANGE_RENAME,
    ChangeBatch,
    ChangeError,
    ChangeOp,
    plan_changes,
)
from grain.ingest import Ingestor, corpus_files
from grain.store import MANIFEST_STATUS_DUPLICATE, MANIFEST_STATUS_OK, open_store_for_write
from grain.store.corpus import CorpusError, open_corpus_store, parse_cache_dir, resolve_corpus_id
from tests.test_store import _FakeEmbeddings, _settings


def _ingest(settings, paths=None):
    store = open_store_for_write(settings)
    Ingestor(settings, paths=paths, embeddings=_FakeEmbeddings(), store=store).run()
    return store


def _batch(settings, store, *ops: ChangeOp) -> ChangeBatch:
    return ChangeBatch(
        corpus_id=store.corpus_id,
        root_id="default",
        ops=ops,
    )


def _unindexed_document_query(sql: str) -> bool:
    text = " ".join(str(sql).split())
    upper = text.upper()
    if "FROM DOCUMENTS" not in upper:
        return False
    if "COUNT(" in upper or "LIMIT 1" in upper:
        return False
    where_at = upper.find(" WHERE ")
    if where_at < 0:
        return True
    clause = upper[where_at:]
    return "SOURCE_KEY" not in clause and "SHA256" not in clause


class ChangeBatchTests(unittest.TestCase):
    def test_empty_batch_is_noop_and_does_not_scan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "a.txt").write_text("Keep the mill dry.", encoding="utf-8")
            store = _ingest(settings)
            batch = ChangeBatch(corpus_id=store.corpus_id, root_id="default", ops=())
            with (
                patch("grain.ingest.corpus_files", side_effect=AssertionError("scanned")),
                patch.object(Path, "walk", side_effect=AssertionError("scanned")),
            ):
                plan = plan_changes(settings, batch, store=store)
            self.assertEqual(plan.ops, ())
            self.assertFalse(plan.scanned_root)
            self.assertEqual(corpus_files(settings.raw_docs_dir)[0].name, "a.txt")
            store.close()

    def test_targeted_edit_uses_point_lookups(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            keep = settings.raw_docs_dir / "keep.txt"
            edit = settings.raw_docs_dir / "edit.txt"
            keep.write_text("Unrelated indexed manual.", encoding="utf-8")
            edit.write_text("Original clause: torque flange to 45 Nm.", encoding="utf-8")
            store = _ingest(settings)
            prior_key = store.parse_cache_key_for(str(edit.resolve()))
            self.assertTrue(prior_key)
            edit.write_text("Revised clause: torque flange to 60 Nm.", encoding="utf-8")
            scans: list[str] = []

            def tracer(sql: str) -> None:
                if _unindexed_document_query(sql):
                    scans.append(sql)

            store._con.set_trace_callback(tracer)
            try:
                with patch.object(store, "list_manifest", side_effect=AssertionError("full scan")):
                    plan = plan_changes(
                        settings,
                        _batch(settings, store, ChangeOp(CHANGE_EDIT, "default:edit.txt")),
                        store=store,
                    )
                    Ingestor(
                        settings,
                        paths=[edit],
                        embeddings=_FakeEmbeddings(),
                        store=store,
                    ).run()
            finally:
                store._con.set_trace_callback(None)
            self.assertEqual(scans, [])
            self.assertEqual(plan.ops[0].source_key, "default:edit.txt")
            self.assertTrue(plan.ops[0].sha256)
            self.assertNotEqual(plan.ops[0].parse_cache_key, prior_key)
            self.assertEqual(store.get_manifest(str(keep.resolve())).status, MANIFEST_STATUS_OK)
            self.assertTrue(store.exact_search("60 Nm"))
            store.close()

    def test_duplicate_promotion_rename_and_parse_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            root = settings.raw_docs_dir
            root.mkdir(parents=True)
            first = root / "a.txt"
            second = root / "z.txt"
            text = "Original clause: torque flange to 45 Nm."
            first.write_text(text, encoding="utf-8")
            second.write_text(text, encoding="utf-8")
            store = _ingest(settings)
            first_status = store.get_manifest(str(first.resolve())).status
            if first_status == MANIFEST_STATUS_OK:
                canonical, copy = first, second
            else:
                canonical, copy = second, first
            self.assertEqual(store.get_manifest(str(copy.resolve())).status, MANIFEST_STATUS_DUPLICATE)
            cache_key = store.parse_cache_key_for(str(canonical.resolve()))
            self.assertTrue(cache_key)
            added = root / "b.txt"
            added.write_text(text, encoding="utf-8")
            add_plan = plan_changes(
                settings,
                _batch(settings, store, ChangeOp(CHANGE_ADD, "default:b.txt")),
                store=store,
            )
            self.assertEqual(add_plan.ops[0].duplicate_of, f"default:{canonical.name}")
            self.assertEqual(add_plan.ops[0].parse_cache_key, cache_key)
            remove_plan = plan_changes(
                settings,
                _batch(
                    settings,
                    store,
                    ChangeOp(CHANGE_REMOVE, f"default:{canonical.name}"),
                ),
                store=store,
            )
            self.assertEqual(remove_plan.ops[0].promote, (f"default:{copy.name}",))
            canonical.write_text("Revised clause: torque flange to 60 Nm.", encoding="utf-8")
            edit_plan = plan_changes(
                settings,
                _batch(
                    settings,
                    store,
                    ChangeOp(CHANGE_EDIT, f"default:{canonical.name}"),
                ),
                store=store,
            )
            self.assertEqual(edit_plan.ops[0].promote, (f"default:{copy.name}",))
            self.assertEqual(edit_plan.ops[0].parse_cache_key, "")
            renamed = root / "renamed.txt"
            canonical.write_text(text, encoding="utf-8")
            canonical.replace(renamed)
            rename_plan = plan_changes(
                settings,
                _batch(
                    settings,
                    store,
                    ChangeOp(
                        CHANGE_RENAME,
                        f"default:{canonical.name}",
                        "default:renamed.txt",
                    ),
                ),
                store=store,
            )
            self.assertEqual(rename_plan.ops[0].new_key, "default:renamed.txt")
            self.assertEqual(rename_plan.ops[0].parse_cache_key, cache_key)
            store.close()

    def test_rejects_stale_hidden_unsupported_symlink_staging_and_private_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            settings = _settings(base)
            settings.raw_docs_dir.mkdir(parents=True)
            ok = settings.raw_docs_dir / "ok.txt"
            ok.write_text("Indexed note.", encoding="utf-8")
            store = _ingest(settings)
            hidden = settings.raw_docs_dir / ".secret.txt"
            hidden.write_text("hidden", encoding="utf-8")
            (settings.raw_docs_dir / "notes.bin").write_bytes(b"nope")
            outside = base / "outside.txt"
            outside.write_text("escaped", encoding="utf-8")
            (settings.raw_docs_dir / "escape.txt").symlink_to(outside)
            outside_dir = base / "outside-dir"
            outside_dir.mkdir()
            (settings.raw_docs_dir / "ext_dir").symlink_to(outside_dir)
            (settings.raw_docs_dir / ".hidden-alias.txt").symlink_to(ok)
            (settings.raw_docs_dir / "alias.bin").symlink_to(ok)
            staging = settings.raw_docs_dir / ".import-stage"
            staging.mkdir()
            (staging / "drop.txt").write_text("staged", encoding="utf-8")
            stale = ChangeBatch(corpus_id="00000000-0000-0000-0000-000000000000", root_id="default")
            with self.assertRaises(ChangeError):
                plan_changes(settings, stale, store=store)
            with self.assertRaises(ChangeError):
                plan_changes(
                    settings,
                    _batch(
                        settings,
                        store,
                        ChangeOp(CHANGE_ADD, "default:ok.txt", "default:other.txt"),
                    ),
                    store=store,
                )
            for key in (
                "default:.secret.txt",
                "default:notes.bin",
                "default:escape.txt",
                "default:.hidden-alias.txt",
                "default:alias.bin",
                "default:.import-stage/drop.txt",
            ):
                with self.subTest(key=key), self.assertRaises(ChangeError):
                    plan_changes(
                        settings,
                        _batch(settings, store, ChangeOp(CHANGE_ADD, key)),
                        store=store,
                    )
            with self.assertRaises(ChangeError):
                plan_changes(
                    settings,
                    _batch(
                        settings,
                        store,
                        ChangeOp(CHANGE_REMOVE, "default:ext_dir/missing.txt"),
                    ),
                    store=store,
                )
            store.close()

            private_root = base / "private"
            private_settings = replace(
                _settings(private_root),
                raw_docs_dir=private_root / "lance",
                lance_dir=private_root / "lance",
            )
            private_settings.raw_docs_dir.mkdir(parents=True)
            private_store = open_store_for_write(private_settings)
            planted = (
                Path(private_settings.lance_dir)
                / "corpora"
                / private_store.corpus_id
                / "note.txt"
            )
            planted.write_text("private cache stand-in", encoding="utf-8")
            with self.assertRaises(ChangeError):
                plan_changes(
                    private_settings,
                    ChangeBatch(
                        corpus_id=private_store.corpus_id,
                        root_id="default",
                        ops=(
                            ChangeOp(
                                CHANGE_ADD,
                                f"default:corpora/{private_store.corpus_id}/note.txt",
                            ),
                        ),
                    ),
                    store=private_store,
                )
            private_store.close()
            inspect = open_corpus_store(settings, require_roots=False)
            try:
                with self.assertRaises(CorpusError):
                    inspect.write_stamp("nope")
            finally:
                inspect.close()
            self.assertEqual(resolve_corpus_id(settings), store.corpus_id)
            self.assertTrue(parse_cache_dir(settings.lance_dir, store.corpus_id).is_dir())

    def test_unrelated_root_key_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "a.txt").write_text("Root A note.", encoding="utf-8")
            store = _ingest(settings)
            with self.assertRaises(ChangeError):
                plan_changes(
                    settings,
                    ChangeBatch(
                        corpus_id=store.corpus_id,
                        root_id="default",
                        ops=(ChangeOp(CHANGE_ADD, "other:a.txt"),),
                    ),
                    store=store,
                )
            store.close()
