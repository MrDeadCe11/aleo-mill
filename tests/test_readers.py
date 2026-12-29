"""Document readers for txt, md, html, docx, pptx, csv, and OCR images."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from pathlib import Path

from grain.ingest import corpus_files
from grain.readers import (
    configured_allow_disable,
    read_csv,
    read_document,
    read_docx,
    read_html,
    read_image,
    read_pptx,
    read_text,
)
from grain.readers.optional import offline, reader_setting


class ReaderSettingTests(unittest.TestCase):
    """Reader knobs see `.env` without it being exported to the environment."""

    def _run(self, dotenv: str, shell: dict[str, str], fn):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(dotenv, encoding="utf-8")
            with patch("mill.config.ROOT", root), patch.dict(os.environ, shell, clear=True):
                result = fn()
                self.assertEqual(dict(os.environ), shell)
        return result

    def test_offline_reads_dotenv(self):
        self.assertTrue(self._run("ALLOW_EXTERNAL_CALLS=false\n", {}, offline))
        self.assertFalse(self._run("ALLOW_EXTERNAL_CALLS=true\n", {}, offline))
        self.assertFalse(self._run("", {}, offline))

    def test_empty_allow_external_calls_is_offline(self):
        self.assertTrue(self._run("ALLOW_EXTERNAL_CALLS=\n", {}, offline))
        self.assertTrue(self._run("", {"ALLOW_EXTERNAL_CALLS": ""}, offline))

    def test_shell_wins_over_dotenv(self):
        self.assertFalse(
            self._run("ALLOW_EXTERNAL_CALLS=false\n", {"ALLOW_EXTERNAL_CALLS": "true"}, offline)
        )
        self.assertEqual(
            self._run(
                "UNSTRUCTURED_STRATEGY=fast\n",
                {"UNSTRUCTURED_STRATEGY": "hi_res"},
                lambda: reader_setting("UNSTRUCTURED_STRATEGY", "auto"),
            ),
            "hi_res",
        )

    def test_reader_knobs_read_dotenv(self):
        self.assertEqual(
            self._run(
                "UNSTRUCTURED_STRATEGY=fast\n",
                {},
                lambda: reader_setting("UNSTRUCTURED_STRATEGY", "auto"),
            ),
            "fast",
        )
        self.assertEqual(
            self._run("", {}, lambda: reader_setting("MINERU_TIER", "standard")),
            "standard",
        )
        allow, disabled = self._run(
            "READERS=docling,marker\nREADERS_DISABLE=marker\n", {}, configured_allow_disable
        )
        self.assertEqual(allow, ("docling", "marker"))
        self.assertEqual(disabled, frozenset({"marker"}))


class OcrEnvTests(unittest.TestCase):
    def test_ocr_tools_run_without_parent_secrets(self):
        from grain.readers.builtin import ocr

        shell = {"OPENAI_API_KEY": "sk-synthetic", "HF_TOKEN": "hf_synthetic"}
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "page.png"
            image.write_bytes(b"png")
            with (
                patch.dict(os.environ, shell),
                patch.object(ocr.subprocess, "run") as run,
            ):
                run.return_value.stdout = "text"
                self.assertEqual(ocr.tesseract_file(image), "text")
                ocr.ocr_pdf_page(Path(tmp) / "doc.pdf", 1)
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            env = call.kwargs["env"]
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertNotIn("HF_TOKEN", env)
            self.assertIn("PATH", env)


class ReaderTests(unittest.TestCase):
    def test_text_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "notes.md"
            p.write_text("# Safety\n\nAlways wear eye protection.", encoding="utf-8")
            pages = read_document(p)
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["page_number"], 1)
        self.assertIn("Always wear eye protection.", pages[0]["content"])

    def test_html_strips_script_and_style(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sop.html"
            p.write_text(
                "<html><head><style>.x{}</style></head>"
                "<body><h1>SOP 12</h1><script>alert(1)</script>"
                "<p>Shut off main valve.</p></body></html>",
                encoding="utf-8",
            )
            pages = read_html(p)
        self.assertEqual(len(pages), 1)
        self.assertIn("SOP 12", pages[0]["content"])
        self.assertIn("Shut off main valve.", pages[0]["content"])
        self.assertNotIn("alert(1)", pages[0]["content"])

    def test_docx_paragraphs_and_table(self):
        doc_xml = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Lockout Procedure</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Step</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Action</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>1</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Disconnect power</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "proc.docx"
            with zipfile.ZipFile(p, "w") as zf:
                zf.writestr("word/document.xml", doc_xml)
            pages = read_docx(p)
        self.assertEqual(len(pages), 1)
        self.assertIn("Lockout Procedure", pages[0]["content"])
        self.assertIn("1 | Disconnect power", pages[0]["content"])

    def test_pptx_slides_ordered_numerically(self):
        slide = lambda text: (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f"<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
            "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "deck.pptx"
            with zipfile.ZipFile(p, "w") as zf:
                zf.writestr("ppt/slides/slide10.xml", slide("Slide Ten"))
                zf.writestr("ppt/slides/slide2.xml", slide("Slide Two"))
                zf.writestr("ppt/slides/slide1.xml", slide("Slide One"))
            pages = read_pptx(p)
        self.assertEqual([pg["content"] for pg in pages], ["Slide One", "Slide Two", "Slide Ten"])
        self.assertEqual([pg["page_number"] for pg in pages], [1, 2, 3])

    def test_csv_preserves_headers_per_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "limits.csv"
            p.write_text("Chemical,PEL\nAmmonia,50 ppm\nChlorine,1 ppm\n", encoding="utf-8")
            pages = read_csv(p)
        self.assertEqual(len(pages), 1)
        self.assertIn("Chemical: Ammonia; PEL: 50 ppm", pages[0]["content"])
        self.assertIn("Chemical: Chlorine; PEL: 1 ppm", pages[0]["content"])

    def test_image_uses_tesseract(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sign.jpg"
            p.write_bytes(b"\xff\xd8\xff")
            with (
                patch(
                    "grain.readers.builtin.ocr.tesseract_available",
                    return_value=True,
                ),
                patch(
                    "grain.readers.builtin.ocr.tesseract_file",
                    return_value="DANGER HIGH VOLTAGE\n",
                ),
            ):
                pages = read_image(p)
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["content"], "DANGER HIGH VOLTAGE")

    def test_corpus_files_discovers_all_supported_extensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["a.pdf", "b.epub", "c.txt", "d.md", "e.docx", "f.pptx", "g.csv", "h.jpg", "skip.bin"]:
                (root / name).write_bytes(b"x")
            found = [p.name for p in corpus_files(root)]
        self.assertNotIn("skip.bin", found)
        self.assertEqual(
            found,
            ["a.pdf", "b.epub", "c.txt", "d.md", "e.docx", "f.pptx", "g.csv", "h.jpg"],
        )


class ScratchSweepTests(unittest.TestCase):
    def test_killing_worker_cleans_only_abandoned_scratch(self) -> None:
        import os
        import subprocess
        import sys
        import time

        from grain.readers.timed import sweep_abandoned_scratch
        from grain.store.corpus import corpus_tmp_dir, init_corpus, resolve_corpus_id
        from tests.test_store import _settings

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            corpus_id = init_corpus(settings)
            root = corpus_tmp_dir(Path(settings.lance_dir), corpus_id)
            root.mkdir(parents=True, exist_ok=True)
            live = root / "mill-reader-live"
            live.mkdir()
            (live / "owner.pid").write_text(str(os.getpid()), encoding="utf-8")
            dead = root / "mill-reader-dead"
            dead.mkdir()
            worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            (dead / "owner.pid").write_text(str(worker.pid), encoding="utf-8")
            worker.kill()
            worker.wait(timeout=5)
            deadline = time.time() + 2
            while time.time() < deadline and worker.poll() is None:
                time.sleep(0.05)
            removed = sweep_abandoned_scratch(root)
            self.assertGreaterEqual(removed, 1)
            self.assertFalse(dead.exists())
            self.assertTrue(live.exists())
            self.assertEqual(resolve_corpus_id(settings), corpus_id)

    def test_corpus_scratch_is_private_and_keeps_live_pid_dir(self) -> None:
        import os
        import stat

        from grain.readers.timed import (
            corpus_scratch,
            scratch_directory,
            sweep_abandoned_scratch,
        )
        from grain.store.corpus import init_corpus
        from tests.test_store import _settings

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            init_corpus(settings)
            with corpus_scratch(settings) as root:
                self.assertEqual(stat.S_IMODE(root.stat().st_mode), 0o700)
                with scratch_directory("mill-reader-") as work:
                    self.assertEqual(stat.S_IMODE(work.stat().st_mode), 0o700)
                    self.assertTrue((work / "owner.pid").is_file())
                    self.assertIn(str(os.getpid()), work.name)
                    live = root / f"mill-reader-{os.getpid()}-pending"
                    live.mkdir()
                    sweep_abandoned_scratch(root)
                    self.assertTrue(live.exists())
                    self.assertTrue(work.exists())


if __name__ == "__main__":
    unittest.main()
