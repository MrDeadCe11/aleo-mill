"""Helpers used by the Workbench GUI (no Tk window)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.gui import _parse_drop_paths, import_paths_into_corpus


class GuiImportHelpers(unittest.TestCase):
    def test_parse_drop_paths(self):
        paths = _parse_drop_paths("{/tmp/My Docs} /tmp/other.pdf")
        self.assertEqual(paths, [Path("/tmp/My Docs"), Path("/tmp/other.pdf")])

    def test_import_copies_outside_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            src = root / "incoming"
            src.mkdir()
            (src / "a.txt").write_text("hello lockout", encoding="utf-8")
            (src / "skip.bin").write_bytes(b"\x00\x01")
            imported = import_paths_into_corpus(corpus, [src])
            self.assertEqual(len(imported), 1)
            self.assertTrue(imported[0].is_file())
            self.assertTrue(str(imported[0]).startswith(str(corpus.resolve())))
            self.assertEqual(imported[0].read_text(encoding="utf-8"), "hello lockout")

    def test_import_keeps_paths_already_under_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus"
            corpus.mkdir()
            doc = corpus / "doc.txt"
            doc.write_text("body", encoding="utf-8")
            imported = import_paths_into_corpus(corpus, [doc])
            self.assertEqual(imported, [doc.resolve()])
            self.assertFalse(any(path.name.startswith(".import-") for path in corpus.iterdir()))

    def test_import_skips_hidden_symlink_and_unsupported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            src = root / "incoming"
            src.mkdir()
            (src / "keep.txt").write_text("keep", encoding="utf-8")
            (src / ".hidden.txt").write_text("secret", encoding="utf-8")
            (src / "skip.bin").write_bytes(b"\x00")
            outside = root / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            (src / "link.txt").symlink_to(outside)
            imported = import_paths_into_corpus(corpus, [src])
            names = {path.name for path in imported}
            self.assertEqual(names, {"keep.txt"})
            self.assertFalse((corpus / "incoming" / ".hidden.txt").exists())
            self.assertFalse((corpus / "incoming" / "link.txt").exists())
            for path in imported:
                self.assertTrue(str(path).startswith(str(corpus.resolve())))

    def test_import_rejects_symlinked_dest_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            outside = root / "outside"
            outside.mkdir()
            (corpus / "_dropped").symlink_to(outside)
            src = root / "note.txt"
            src.write_text("body", encoding="utf-8")
            with self.assertRaises(ValueError):
                import_paths_into_corpus(corpus, [src])
            self.assertEqual(list(outside.iterdir()), [])

    def test_import_does_not_overwrite_different_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            dropped = corpus / "_dropped"
            dropped.mkdir(parents=True)
            existing = dropped / "note.txt"
            existing.write_text("original", encoding="utf-8")
            src = root / "note.txt"
            src.write_text("replacement", encoding="utf-8")
            imported = import_paths_into_corpus(corpus, [src])
            self.assertEqual(existing.read_text(encoding="utf-8"), "original")
            self.assertEqual(len(imported), 1)
            self.assertNotEqual(imported[0], existing.resolve())
            self.assertEqual(imported[0].read_text(encoding="utf-8"), "replacement")

    def test_import_reuses_dest_hash_on_name_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            dropped = corpus / "_dropped"
            dropped.mkdir(parents=True)
            existing = dropped / "copy.txt"
            existing.write_text("same-bytes", encoding="utf-8")
            src = root / "copy.txt"
            src.write_text("same-bytes", encoding="utf-8")
            imported = import_paths_into_corpus(corpus, [src])
            self.assertEqual(imported, [existing.resolve()])
            self.assertFalse((dropped / "copy-2.txt").exists())

    def test_import_dedupes_identical_files_in_one_drop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            src = root / "incoming"
            src.mkdir()
            (src / "a.txt").write_text("same-bytes", encoding="utf-8")
            (src / "b.txt").write_text("same-bytes", encoding="utf-8")
            imported = import_paths_into_corpus(corpus, [src])
            self.assertEqual(len(imported), 1)
            published = [path for path in (corpus / "incoming").rglob("*") if path.is_file()]
            self.assertEqual(len(published), 1)
            self.assertEqual(imported[0], published[0].resolve())

    def test_interrupted_copy_does_not_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            src = root / "note.txt"
            src.write_text("body", encoding="utf-8")
            with patch("app.gui.os.link", side_effect=OSError("interrupted")):
                with self.assertRaises(OSError):
                    import_paths_into_corpus(corpus, [src])
            self.assertFalse((corpus / "_dropped" / "note.txt").exists())
            leftovers = [path for path in corpus.rglob("*") if path.is_file()]
            self.assertEqual(leftovers, [])

    def test_import_allows_hidden_ancestor_outside_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            hidden_parent = root / ".private"
            hidden_parent.mkdir()
            src = hidden_parent / "note.txt"
            src.write_text("from hidden parent", encoding="utf-8")
            imported = import_paths_into_corpus(corpus, [src])
            self.assertEqual(len(imported), 1)
            self.assertEqual(imported[0].read_text(encoding="utf-8"), "from hidden parent")

    def test_import_skips_hidden_folder_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            src = root / ".secret"
            src.mkdir()
            (src / "note.txt").write_text("hidden folder", encoding="utf-8")
            imported = import_paths_into_corpus(corpus, [src])
            self.assertEqual(imported, [])
            self.assertFalse((corpus / ".secret").exists())

    def test_import_skips_corpus_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            outside = root / "outside"
            outside.mkdir()
            secret = outside / "secret.txt"
            secret.write_text("escaped", encoding="utf-8")
            (corpus / "linkdir").symlink_to(outside)
            imported = import_paths_into_corpus(corpus, [corpus / "linkdir" / "secret.txt"])
            self.assertEqual(imported, [])
            self.assertFalse((corpus / "_dropped" / "secret.txt").exists())

    def test_interrupted_multi_file_publish_rolls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            src = root / "incoming"
            src.mkdir()
            (src / "a.txt").write_text("one", encoding="utf-8")
            (src / "b.txt").write_text("two", encoding="utf-8")
            calls = {"n": 0}
            real_link = os.link

            def flaky(src_path, dest_path):
                calls["n"] += 1
                if calls["n"] >= 2:
                    raise OSError("interrupted")
                return real_link(src_path, dest_path)

            with patch("app.gui.os.link", side_effect=flaky):
                with self.assertRaises(OSError):
                    import_paths_into_corpus(corpus, [src])
            leftovers = [path for path in corpus.rglob("*") if path.is_file()]
            self.assertEqual(leftovers, [])

    def test_import_rejects_broken_dest_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            dropped = corpus / "_dropped"
            dropped.mkdir(parents=True)
            (dropped / "note.txt").symlink_to(root / "missing.txt")
            src = root / "note.txt"
            src.write_text("body", encoding="utf-8")
            imported = import_paths_into_corpus(corpus, [src])
            self.assertEqual(len(imported), 1)
            self.assertEqual(imported[0].name, "note-2.txt")
            self.assertTrue((dropped / "note.txt").is_symlink())


if __name__ == "__main__":
    unittest.main()
