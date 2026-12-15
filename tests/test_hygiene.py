"""Hygiene: normalize, tokenize, FS guards, roles, diversity."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from grain.hygiene import (
    diversify_by_source,
    infer_role,
    is_hidden_or_lockfile,
    normalize_text,
    resolve_under_root,
    strip_running_headers_footers,
    tokenize,
)
from grain.ingest import corpus_files
from grain.readers import _page_needs_ocr, read_docx
from mill.config import Settings
from mill.evidence import filter_score, query_terms
from mill.evidence import EvidenceStore


class HygieneTests(unittest.TestCase):
    def test_normalize_nfkc_ligatures_and_dehyphenation(self):
        raw = "ﬁle soft\xadhyphen and multi-\nline wrap"
        out = normalize_text(raw)
        self.assertIn("file", out)
        self.assertNotIn("\xad", out)
        self.assertIn("multiline", out.replace(" ", ""))
        self.assertIn("soft", out)
        self.assertIn("hyphen", out)

    def test_dehyphen_preserves_identifier_codes(self):
        from grain.needles import extract_needles

        out = normalize_text("See SOP-\n412 before service.")
        self.assertIn("SOP-412", out)
        self.assertNotIn("SOP412", out)
        keys = {n.key for n in extract_needles(out)}
        self.assertIn("sop-412", keys)

    def test_tokenize_unicode_letters(self):
        tokens = tokenize("LOTO Θεσσαλονίκη 1910")
        self.assertIn("loto", tokens)
        self.assertIn("θεσσαλονίκη", tokens)
        self.assertIn("1910", tokens)
        self.assertNotIn("the", tokens)

    def test_query_terms_uses_unicode_tokenizer(self):
        terms = query_terms("what about Θεσσαλονίκη lockout?")
        self.assertIn("θεσσαλονίκη", terms)
        self.assertIn("lockout", terms)
        self.assertNotIn("what", terms)

    def test_infer_role_toc_and_body(self):
        toc = "Table of Contents\nIntro..........1\nSafety.........5\nAppendix......20"
        self.assertEqual(infer_role(toc), "toc")
        self.assertEqual(
            infer_role("Employees must isolate energy before servicing equipment."),
            "body",
        )

    def test_infer_role_ignores_false_cover_and_index_cues(self):
        proprietary_body = (
            "This formulation is proprietary. Mix ratio 3:1 by weight, "
            "cure 24h at 60C before installing the flange."
        )
        self.assertEqual(infer_role(proprietary_body), "body")
        index_finger = (
            "The index finger guard must stay in place.\n"
            + "\n".join(f"Check item {i} on the press." for i in range(9))
        )
        self.assertEqual(infer_role(index_finger), "body")

    def test_strip_running_headers_footers(self):
        pages = [
            {"path": "a", "page_number": i, "content": f"CONFIDENTIAL\nBody page {i}\nPage {i}"}
            for i in range(1, 5)
        ]
        cleaned = strip_running_headers_footers(pages)
        for page in cleaned:
            self.assertNotIn("CONFIDENTIAL", page["content"])
            self.assertIn("Body page", page["content"])
            self.assertIn("CONFIDENTIAL", page.get("stripped_running") or [])

    def test_strip_running_headers_keeps_repeated_body_warning(self):
        pages = [
            {
                "path": "a",
                "page_number": i,
                "content": (
                    f"ACME Corp SOP\n"
                    f"Step {i}: do thing {i}\n"
                    "WARNING: Lock out before servicing.\n"
                    f"Page {i}"
                ),
            }
            for i in range(1, 5)
        ]
        cleaned = strip_running_headers_footers(pages)
        for page in cleaned:
            self.assertIn("WARNING: Lock out before servicing.", page["content"])
            self.assertIn(f"Step {page['page_number']}:", page["content"])
            # Margins (title / page#) may strip; body warning must not.
            self.assertNotIn(
                "WARNING: Lock out before servicing.",
                page.get("stripped_running") or [],
            )

    def test_diversify_by_source(self):
        hits = [
            {"id": "1", "metadata": {"source": "/a.pdf"}},
            {"id": "2", "metadata": {"source": "/a.pdf"}},
            {"id": "3", "metadata": {"source": "/a.pdf"}},
            {"id": "4", "metadata": {"source": "/b.pdf"}},
        ]
        kept = diversify_by_source(hits, max_per_source=2)
        self.assertEqual([h["id"] for h in kept], ["1", "2", "4"])

    def test_corpus_files_skips_hidden_lockfile_and_escape_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            root.mkdir()
            good = root / "ok.txt"
            good.write_text("x", encoding="utf-8")
            (root / ".secret.txt").write_text("x", encoding="utf-8")
            (root / "~$lock.docx").write_bytes(b"x")
            hidden_dir = root / ".git"
            hidden_dir.mkdir()
            (hidden_dir / "x.pdf").write_bytes(b"%PDF")

            outside = Path(tmp) / "outside.txt"
            outside.write_text("y", encoding="utf-8")
            link = root / "escape.txt"
            try:
                link.symlink_to(outside)
            except OSError:
                self.skipTest("symlinks not supported")

            found = {p.name for p in corpus_files(root)}
            self.assertEqual(found, {"ok.txt"})

            self.assertTrue(is_hidden_or_lockfile(root / ".secret.txt", root=root))
            self.assertIsNone(resolve_under_root(link, root))

    def test_corpus_files_under_dot_directory_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / ".worktrees" / "mill" / "data" / "raw"
            raw.mkdir(parents=True)
            (raw / "a.txt").write_text("hello", encoding="utf-8")
            (raw / ".secret.txt").write_text("nope", encoding="utf-8")
            found = {p.name for p in corpus_files(raw)}
            self.assertEqual(found, {"a.txt"})
            self.assertFalse(is_hidden_or_lockfile(raw / "a.txt", root=raw))
            self.assertTrue(is_hidden_or_lockfile(raw / ".secret.txt", root=raw))

    def test_docx_skips_tracked_deletions(self):
        import zipfile

        doc_xml = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:r><w:t>Keep this. </w:t></w:r>
      <w:del><w:r><w:delText>Delete me.</w:delText></w:r></w:del>
      <w:r><w:t>Also keep.</w:t></w:r>
    </w:p>
    <w:p>
      <w:moveFrom><w:r><w:t>Moved away.</w:t></w:r></w:moveFrom>
      <w:r><w:t>Stayed.</w:t></w:r>
    </w:p>
  </w:body>
</w:document>"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rev.docx"
            with zipfile.ZipFile(path, "w") as zf:
                zf.writestr("word/document.xml", doc_xml)
            pages = read_docx(path)
        text = pages[0]["content"]
        self.assertIn("Keep this.", text)
        self.assertIn("Also keep.", text)
        self.assertIn("Stayed.", text)
        self.assertNotIn("Delete me", text)
        self.assertNotIn("Moved away", text)

    def test_page_needs_ocr_for_thin_image_page(self):
        page = MagicMock()
        page.images = [object(), object()]
        page.mediabox.width = 612
        page.mediabox.height = 792
        self.assertTrue(_page_needs_ocr(page, "Fig. 1"))
        self.assertFalse(_page_needs_ocr(page, "x" * 500))
        blank = MagicMock()
        blank.images = []
        self.assertTrue(_page_needs_ocr(blank, "   "))

    def test_filter_score_downranks_non_body(self):
        store = EvidenceStore()
        ids = store.add_hits(
            [
                {
                    "id": "body1",
                    "text": "Lockout tagout isolates hazardous energy sources.",
                    "metadata": {"source": "a.pdf", "page": 1, "role": "body"},
                    "cosine": 0.8,
                },
                {
                    "id": "toc1",
                    "text": "Table of Contents\nIntro..........1\nSafety.........5",
                    "metadata": {"source": "a.pdf", "page": 2, "role": "toc"},
                    "cosine": 0.8,
                },
            ]
        )
        body_sid, toc_sid = ids[0], ids[1]
        self.assertGreater(
            filter_score(body_sid, store, "lockout energy"),
            filter_score(toc_sid, store, "lockout energy"),
        )


if __name__ == "__main__":
    unittest.main()
