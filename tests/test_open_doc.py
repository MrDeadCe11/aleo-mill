"""Open cited corpus documents from query references."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.open_doc import (
    corpus_doc_path,
    document_uri,
    open_command,
    open_corpus_doc,
    osc8_link,
)


class OpenDocTests(unittest.TestCase):
    def test_corpus_doc_path_rejects_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            root.mkdir()
            outside = Path(tmp) / "secret.pdf"
            outside.write_bytes(b"%PDF")
            with self.assertRaises(FileNotFoundError):
                corpus_doc_path(outside, root)

    def test_corpus_doc_path_accepts_file_under_raw(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            root.mkdir()
            doc = root / "osha.pdf"
            doc.write_bytes(b"%PDF")
            self.assertEqual(corpus_doc_path(doc, root), doc.resolve())

    def test_corpus_doc_path_resolves_source_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            root.mkdir()
            doc = root / "osha.pdf"
            doc.write_bytes(b"%PDF")

            class _Settings:
                raw_docs_dir = root

            self.assertEqual(
                corpus_doc_path("default:osha.pdf", root, settings=_Settings()),
                doc.resolve(),
            )
            self.assertEqual(corpus_doc_path("default:osha.pdf", root), doc.resolve())

    def test_corpus_doc_path_rejects_source_key_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            root.mkdir()
            outside = Path(tmp) / "secret.pdf"
            outside.write_bytes(b"%PDF")

            class _Settings:
                raw_docs_dir = root

            with self.assertRaises(FileNotFoundError):
                corpus_doc_path("default:../secret.pdf", root, settings=_Settings())

    def test_corpus_doc_path_accepts_non_default_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            extra = Path(tmp) / "extra"
            raw.mkdir()
            extra.mkdir()
            doc = extra / "manual.pdf"
            doc.write_bytes(b"%PDF")

            class _Settings:
                raw_docs_dir = raw

            with patch(
                "grain.store.corpus.bound_corpus_roots",
                return_value={"default": raw, "extra": extra},
            ):
                self.assertEqual(
                    corpus_doc_path("extra:manual.pdf", raw, settings=_Settings()),
                    doc.resolve(),
                )

    def test_document_uri_adds_pdf_page(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "manual.pdf"
            doc.write_bytes(b"%PDF")
            uri = document_uri(doc, 7)
            self.assertTrue(uri.startswith("file://"))
            self.assertTrue(uri.endswith("#page=7"))

    def test_open_command_prefers_papers_for_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "manual.pdf"
            doc.write_bytes(b"%PDF")
            with patch(
                "app.open_doc.shutil.which",
                side_effect=lambda name: "/usr/bin/papers" if name == "papers" else None,
            ):
                self.assertEqual(
                    open_command(doc, 4),
                    ["/usr/bin/papers", "--page-index", "4", str(doc)],
                )

    def test_open_corpus_doc_launches_viewer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            root.mkdir()
            doc = root / "note.txt"
            doc.write_text("lockout", encoding="utf-8")
            with patch("app.open_doc.subprocess.Popen") as popen:
                opened = open_corpus_doc(doc, root)
            self.assertEqual(opened, doc.resolve())
            popen.assert_called_once()
            argv = popen.call_args.args[0]
            self.assertEqual(argv[-1], str(doc.resolve()))

    def test_viewer_gets_display_env_without_secrets(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            root.mkdir()
            doc = root / "note.txt"
            doc.write_text("lockout", encoding="utf-8")
            shell = {
                "OPENAI_API_KEY": "sk-synthetic",
                "HF_TOKEN": "hf_synthetic",
                "DISPLAY": ":0",
                "WAYLAND_DISPLAY": "wayland-1",
            }
            with (
                patch.dict(os.environ, shell),
                patch("app.open_doc.subprocess.Popen") as popen,
            ):
                open_corpus_doc(doc, root)
        env = popen.call_args.kwargs["env"]
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("HF_TOKEN", env)
        self.assertEqual(env["DISPLAY"], ":0")
        self.assertEqual(env["WAYLAND_DISPLAY"], "wayland-1")

    def test_osc8_wraps_label(self) -> None:
        linked = osc8_link("osha.pdf p.2", "file:///tmp/osha.pdf#page=2")
        self.assertIn("osha.pdf p.2", linked)
        self.assertIn("file:///tmp/osha.pdf#page=2", linked)


if __name__ == "__main__":
    unittest.main()
