"""Helpers used by the Workbench GUI (no Tk window)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
