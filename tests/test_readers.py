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
from grain.readers.optional import offline, reader_setting, reader_settings_scope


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
        self.assertTrue(self._run("", {}, offline))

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

    def test_ocr_uses_configured_languages_and_dpi(self):
        from grain.readers.builtin import ocr

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "OCR_LANGUAGES=eng+deu\nOCR_DPI=300\n", encoding="utf-8"
            )
            image = root / "page.png"
            image.write_bytes(b"png")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
                patch.object(ocr.subprocess, "run") as run,
            ):
                run.return_value.stdout = "text"
                ocr.tesseract_file(image)
                ocr.ocr_pdf_page(root / "doc.pdf", 1)
        tesseract_cmd = run.call_args_list[0][0][0]
        ppm_cmd = run.call_args_list[1][0][0]
        self.assertEqual(ppm_cmd[ppm_cmd.index("-r") + 1], "300")
        self.assertEqual(tesseract_cmd[tesseract_cmd.index("-l") + 1], "eng+deu")

    def test_ocr_languages_join_comma_lists_for_tesseract(self):
        from grain.readers.builtin import ocr

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("OCR_LANGUAGES=eng,deu\n", encoding="utf-8")
            with (
                patch("mill.config.ROOT", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                self.assertEqual(ocr.ocr_languages(), "eng+deu")

    def test_bound_settings_override_reader_env(self):
        from dataclasses import replace

        from mill.config import load_settings

        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(
                load_settings(dotenv_path=Path(tmp) / "missing.env"),
                ocr_dpi=300,
                ocr_languages="deu",
            )
        with patch.dict(os.environ, {"OCR_DPI": "200", "OCR_LANGUAGES": "eng"}):
            self.assertEqual(reader_setting("OCR_DPI", "200"), "200")
            with reader_settings_scope(settings):
                self.assertEqual(reader_setting("OCR_DPI", "200"), "300")
                self.assertEqual(reader_setting("OCR_LANGUAGES", "eng"), "deu")
            self.assertEqual(reader_setting("OCR_DPI", "200"), "200")

    def test_blank_mineru_image_dir_uses_scratch_and_worker_env_tracks_knobs(self):
        from dataclasses import replace
        from types import SimpleNamespace

        from grain.readers import mineru
        from grain.readers.optional import overlay_reader_knobs, worker_reader_knobs
        from mill.config import load_settings

        seen_dirs: list[str] = []

        class _Pipe:
            def get_content_list(self, image_dir: str):
                seen_dirs.append(image_dir)
                return []

        class _Dataset:
            def __init__(self, _bytes: bytes) -> None:
                pass

            def apply(self, _fn, ocr: bool = True):
                return SimpleNamespace(pipe_ocr_mode=lambda _writer: _Pipe())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "sample.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            settings = replace(
                load_settings(dotenv_path=root / "missing.env"),
                mineru_image_dir="",
                ocr_dpi=300,
            )
            fake_modules = {
                "magic_pdf": SimpleNamespace(),
                "magic_pdf.data": SimpleNamespace(),
                "magic_pdf.data.data_reader_writer": SimpleNamespace(
                    FileBasedDataWriter=lambda d: d
                ),
                "magic_pdf.data.dataset": SimpleNamespace(PymuDocDataset=_Dataset),
                "magic_pdf.model": SimpleNamespace(),
                "magic_pdf.model.doc_analyze_by_custom_model": SimpleNamespace(
                    doc_analyze=object()
                ),
            }
            with (
                reader_settings_scope(settings),
                patch.dict("sys.modules", fake_modules),
            ):
                mineru._magic_pdf_payload(pdf)
                env: dict[str, str] = {}
                overlay_reader_knobs(env)
                self.assertEqual(env["OCR_DPI"], "300")
                self.assertEqual(worker_reader_knobs()["OCR_DPI"], "300")
        self.assertEqual(len(seen_dirs), 1)
        self.assertTrue(seen_dirs[0])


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


class ExtractCapTests(unittest.TestCase):
    def _reader(self, path: Path) -> list[dict]:
        pages = int(path.read_text(encoding="utf-8").strip() or "1")
        return [
            {
                "path": str(path),
                "page_number": index,
                "content": f"lockout page {index}",
            }
            for index in range(1, pages + 1)
        ]

    def test_page_cap_fails_new_file_and_keeps_previous_revision(self) -> None:
        from dataclasses import replace

        from grain.ingest import PAGE_CAP_ERROR, Ingestor, RebuildAbortedError
        from grain.store import MANIFEST_STATUS_FAILED, MANIFEST_STATUS_OK, open_store_for_write
        from tests.test_store import _FakeEmbeddings, _settings

        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), ingest_max_pages=2)
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "manual.txt"
            doc.write_text("1\n", encoding="utf-8")
            store = open_store_for_write(settings)
            ingest = Ingestor(
                settings, reader=self._reader, embeddings=_FakeEmbeddings(), store=store
            )
            self.assertGreater(ingest.run(), 0)
            before = store.ids_for_source(str(doc.resolve()))
            self.assertTrue(before)
            doc.write_text("3\n", encoding="utf-8")
            ingest.run()
            entry = store.get_manifest(str(doc.resolve()))
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertEqual(entry.status, MANIFEST_STATUS_OK)
            self.assertIn(PAGE_CAP_ERROR, entry.error)
            self.assertEqual(store.ids_for_source(str(doc.resolve())), before)

            fresh = settings.raw_docs_dir / "fresh.txt"
            fresh.write_text("3\n", encoding="utf-8")
            ingest.run()
            failed = store.get_manifest(str(fresh.resolve()))
            self.assertIsNotNone(failed)
            assert failed is not None
            self.assertEqual(failed.status, MANIFEST_STATUS_FAILED)
            self.assertEqual(store.ids_for_source(str(fresh.resolve())), [])

            from grain.ingest import corpus_coverage

            coverage = corpus_coverage(settings.raw_docs_dir, store=store)
            self.assertIn(doc.resolve(), coverage.stale)
            self.assertIn(PAGE_CAP_ERROR, coverage.stale_errors[doc.resolve()])
            doc.write_text("1\n", encoding="utf-8")
            ingest.run()
            restored = store.get_manifest(str(doc.resolve()))
            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertEqual(restored.status, MANIFEST_STATUS_OK)
            self.assertEqual(restored.error, "")
            coverage = corpus_coverage(settings.raw_docs_dir, store=store)
            self.assertNotIn(doc.resolve(), coverage.stale)
            store.close()

    def test_page_cap_uses_max_locator_after_empty_pages_drop(self) -> None:
        from dataclasses import replace

        from grain.ingest import PAGE_CAP_ERROR, Ingestor
        from grain.store import MANIFEST_STATUS_FAILED, open_store_for_write
        from tests.test_store import _FakeEmbeddings, _settings

        def sparse(path: Path) -> list[dict]:
            return [
                {"path": str(path), "page_number": 1, "content": "first"},
                {"path": str(path), "page_number": 3, "content": "third"},
            ]

        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), ingest_max_pages=2)
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "manual.txt"
            doc.write_text("sparse\n", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(
                settings, reader=sparse, embeddings=_FakeEmbeddings(), store=store
            ).run()
            failed = store.get_manifest(str(doc.resolve()))
            self.assertIsNotNone(failed)
            assert failed is not None
            self.assertEqual(failed.status, MANIFEST_STATUS_FAILED)
            self.assertIn(PAGE_CAP_ERROR, failed.error)
            store.close()

    def test_pdf_page_cap_rejects_before_read(self) -> None:
        from dataclasses import replace

        from grain.ingest import PAGE_CAP_ERROR, Ingestor
        from grain.store import MANIFEST_STATUS_FAILED, open_store_for_write
        from tests.helpers import synthetic_pdf
        from tests.test_store import _FakeEmbeddings, _settings

        reads: list[Path] = []

        def counting(path: Path) -> list[dict]:
            reads.append(path)
            return [{"path": str(path), "page_number": 1, "content": "should not run"}]

        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), ingest_max_pages=2)
            settings.raw_docs_dir.mkdir(parents=True)
            pdf = synthetic_pdf(settings.raw_docs_dir / "manual.pdf", pages=3)
            store = open_store_for_write(settings)
            Ingestor(
                settings, reader=counting, embeddings=_FakeEmbeddings(), store=store
            ).run()
            self.assertEqual(reads, [])
            failed = store.get_manifest(str(pdf.resolve()))
            self.assertIsNotNone(failed)
            assert failed is not None
            self.assertEqual(failed.status, MANIFEST_STATUS_FAILED)
            self.assertIn(PAGE_CAP_ERROR, failed.error)
            store.close()

    def test_kept_page_cap_error_is_retried_after_revert(self) -> None:
        from dataclasses import replace

        from grain.changes import CHANGE_EDIT, batch_from_reconciliation, plan_reconciliation
        from grain.ingest import PAGE_CAP_ERROR, Ingestor
        from grain.store import open_store_for_write
        from grain.store.corpus import path_to_source_key
        from tests.test_store import _FakeEmbeddings, _settings

        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), ingest_max_pages=2)
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "manual.txt"
            doc.write_text("1\n", encoding="utf-8")
            store = open_store_for_write(settings)
            ingest = Ingestor(
                settings, reader=self._reader, embeddings=_FakeEmbeddings(), store=store
            )
            ingest.run()
            doc.write_text("3\n", encoding="utf-8")
            ingest.run()
            entry = store.get_manifest(str(doc.resolve()))
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertIn(PAGE_CAP_ERROR, entry.error)
            doc.write_text("1\n", encoding="utf-8")
            plan = plan_reconciliation(settings, store=store)
            batch = batch_from_reconciliation(settings, store, plan)
            key = path_to_source_key(doc.resolve(), store._roots)
            self.assertTrue(
                any(op.kind == CHANGE_EDIT and op.source_key == key for op in batch.ops)
            )
            store.close()

    def test_failed_page_cap_is_skipped_until_the_cap_is_raised(self) -> None:
        from dataclasses import replace

        from grain.changes import CHANGE_EDIT, batch_from_reconciliation, plan_reconciliation
        from grain.ingest import PAGE_CAP_ERROR, Ingestor
        from grain.store import MANIFEST_STATUS_FAILED, open_store_for_write
        from grain.store.corpus import path_to_source_key
        from tests.test_store import _FakeEmbeddings, _settings

        with tempfile.TemporaryDirectory() as tmp:
            settings = replace(_settings(Path(tmp)), ingest_max_pages=2)
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "manual.txt"
            doc.write_text("3\n", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(
                settings, reader=self._reader, embeddings=_FakeEmbeddings(), store=store
            ).run()
            failed = store.get_manifest(str(doc.resolve()))
            self.assertIsNotNone(failed)
            assert failed is not None
            self.assertEqual(failed.status, MANIFEST_STATUS_FAILED)
            self.assertIn(PAGE_CAP_ERROR, failed.error)
            key = path_to_source_key(doc.resolve(), store._roots)
            plan = plan_reconciliation(settings, store=store)
            batch = batch_from_reconciliation(settings, store, plan)
            self.assertFalse(
                any(op.kind == CHANGE_EDIT and op.source_key == key for op in batch.ops)
            )
            raised = replace(settings, ingest_max_pages=4)
            plan = plan_reconciliation(raised, store=store)
            batch = batch_from_reconciliation(raised, store, plan)
            self.assertTrue(
                any(op.kind == CHANGE_EDIT and op.source_key == key for op in batch.ops)
            )
            store.close()

    def test_new_duplicate_does_not_demote_unchanged_incumbent(self) -> None:
        from grain.ingest import Ingestor
        from grain.store import MANIFEST_STATUS_DUPLICATE, MANIFEST_STATUS_OK, open_store_for_write
        from tests.test_store import _FakeEmbeddings, _settings

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            incumbent = settings.raw_docs_dir / "notes.txt"
            body = "OSHA 29 CFR 1910.147 lockout tagout energy isolation procedure."
            incumbent.write_text(body, encoding="utf-8")
            store = open_store_for_write(settings)
            ingest = Ingestor(
                settings, reader=self._reader_text, embeddings=_FakeEmbeddings(), store=store
            )
            ingest.run()
            copy = settings.raw_docs_dir / "notes.md"
            copy.write_text(body, encoding="utf-8")
            ingest.run()
            kept = store.get_manifest(str(incumbent.resolve()))
            added = store.get_manifest(str(copy.resolve()))
            self.assertIsNotNone(kept)
            self.assertIsNotNone(added)
            assert kept is not None and added is not None
            self.assertEqual(kept.status, MANIFEST_STATUS_OK)
            self.assertEqual(added.status, MANIFEST_STATUS_DUPLICATE)
            self.assertEqual(added.duplicate_of, str(incumbent.resolve()))
            store.close()

    def _reader_text(self, path: Path) -> list[dict]:
        return [
            {
                "path": str(path),
                "page_number": 1,
                "content": path.read_text(encoding="utf-8"),
            }
        ]

    def test_extracted_byte_cap_and_rebuild_abort(self) -> None:
        from dataclasses import replace

        from grain.ingest import EXTRACT_CAP_ERROR, Ingestor, RebuildAbortedError
        from grain.store import MANIFEST_STATUS_OK, open_store_for_write
        from tests.test_store import _FakeEmbeddings, _settings

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            doc = settings.raw_docs_dir / "manual.txt"
            doc.write_text("1\n", encoding="utf-8")
            store = open_store_for_write(settings)
            Ingestor(
                settings, reader=self._reader, embeddings=_FakeEmbeddings(), store=store
            ).run(rebuild=True)
            before = store.count()
            self.assertGreater(before, 0)
            capped = replace(settings, ingest_max_extracted_bytes=8)
            with self.assertRaises(RebuildAbortedError):
                Ingestor(
                    capped,
                    reader=self._reader,
                    embeddings=_FakeEmbeddings(),
                    store=store,
                ).run(rebuild=True)
            self.assertEqual(store.count(), before)
            entry = store.get_manifest(str(doc.resolve()))
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertEqual(entry.status, MANIFEST_STATUS_OK)
            self.assertNotIn(EXTRACT_CAP_ERROR, entry.error or "")
            store.close()


class _PersistProbe:
    id = "persist5b"
    extensions = frozenset({".txt"})
    isolated = True

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
        import os
        import time

        from grain.readers import MillDocument, MillItem

        path.with_suffix(".pid").write_text(str(os.getpid()), encoding="utf-8")
        text = path.read_text(encoding="utf-8")
        if text.startswith("fail"):
            raise ValueError("boom")
        if text.startswith("sleep"):
            time.sleep(2)
        if text.startswith("crash"):
            os._exit(1)
        if text.startswith("daemon"):
            import subprocess
            import sys

            marker = path.with_suffix(".gpid")
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import os, sys, time\n"
                    "pid = os.fork()\n"
                    "if pid == 0:\n"
                    "    open(sys.argv[1], 'w', encoding='utf-8').write(str(os.getpid()))\n"
                    "    time.sleep(30)\n"
                    "    os._exit(0)\n"
                    "os._exit(0)\n",
                    str(marker),
                ]
            )
            child.wait(timeout=5)
            deadline = time.time() + 2
            while time.time() < deadline and not marker.is_file():
                time.sleep(0.05)
        return MillDocument(
            source=str(path),
            reader_id=self.id,
            locator_type="page",
            items=(MillItem(kind="paragraph", text="ok", locator=1),),
        )


class PersistentWorkerTests(unittest.TestCase):
    def test_isolated_worker_is_reused_and_recycled_on_error(self) -> None:
        from grain.readers import register_reader, unregister_reader
        from grain.readers.timed import close_reader_workers, read_with_timeout

        register_reader(_PersistProbe())
        self.addCleanup(unregister_reader, "persist5b")
        self.addCleanup(close_reader_workers)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "a.txt"
            second = root / "b.txt"
            bad = root / "c.txt"
            first.write_text("one", encoding="utf-8")
            second.write_text("two", encoding="utf-8")
            bad.write_text("fail", encoding="utf-8")
            reader = _PersistProbe()
            read_with_timeout(reader, first, 0)
            pid_one = first.with_suffix(".pid").read_text(encoding="utf-8")
            read_with_timeout(reader, second, 0)
            self.assertEqual(second.with_suffix(".pid").read_text(encoding="utf-8"), pid_one)
            with self.assertRaises(RuntimeError):
                read_with_timeout(reader, bad, 0)
            read_with_timeout(reader, first, 0)
            self.assertNotEqual(first.with_suffix(".pid").read_text(encoding="utf-8"), pid_one)

    def test_isolated_worker_recycles_on_timeout_crash_and_rss(self) -> None:
        from unittest.mock import patch

        from grain.readers import register_reader, unregister_reader
        from grain.readers.timed import (
            READER_WORKER_RSS_BYTES,
            ReaderTimeout,
            close_reader_workers,
            read_with_timeout,
        )

        register_reader(_PersistProbe())
        self.addCleanup(unregister_reader, "persist5b")
        self.addCleanup(close_reader_workers)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "a.txt"
            slow = root / "slow.txt"
            crash = root / "crash.txt"
            first.write_text("one", encoding="utf-8")
            slow.write_text("sleep", encoding="utf-8")
            crash.write_text("crash", encoding="utf-8")
            reader = _PersistProbe()
            read_with_timeout(reader, first, 0)
            pid_one = first.with_suffix(".pid").read_text(encoding="utf-8")
            with self.assertRaises(ReaderTimeout):
                read_with_timeout(reader, slow, 0.2)
            read_with_timeout(reader, first, 0)
            pid_after_timeout = first.with_suffix(".pid").read_text(encoding="utf-8")
            self.assertNotEqual(pid_after_timeout, pid_one)
            with self.assertRaises(RuntimeError) as raised:
                read_with_timeout(reader, crash, 0)
            self.assertIn("worker exited with code", str(raised.exception))
            read_with_timeout(reader, first, 0)
            pid_after_crash = first.with_suffix(".pid").read_text(encoding="utf-8")
            self.assertNotEqual(pid_after_crash, pid_after_timeout)
            with patch(
                "grain.readers.timed._rss_bytes",
                return_value=READER_WORKER_RSS_BYTES + 1,
            ):
                read_with_timeout(reader, first, 0)
            pid_after_rss = first.with_suffix(".pid").read_text(encoding="utf-8")
            self.assertEqual(pid_after_rss, pid_after_crash)
            read_with_timeout(reader, first, 0)
            self.assertNotEqual(
                first.with_suffix(".pid").read_text(encoding="utf-8"), pid_after_rss
            )

    def test_corpus_scratch_closes_pooled_workers(self) -> None:
        from grain.readers import register_reader, unregister_reader
        from grain.readers.timed import close_reader_workers, corpus_scratch, read_with_timeout
        from grain.store.corpus import init_corpus
        from tests.test_store import _settings

        register_reader(_PersistProbe())
        self.addCleanup(unregister_reader, "persist5b")
        self.addCleanup(close_reader_workers)
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            init_corpus(settings)
            first = settings.raw_docs_dir / "a.txt"
            first.write_text("one", encoding="utf-8")
            reader = _PersistProbe()
            with corpus_scratch(settings) as scratch:
                read_with_timeout(reader, first, 0)
                pid_one = first.with_suffix(".pid").read_text(encoding="utf-8")
                self.assertTrue(any(scratch.glob("mill-reader-*")))
            leftover = [
                child
                for child in scratch.iterdir()
                if child.is_dir() and child.name.startswith("mill-reader-")
            ]
            self.assertEqual(leftover, [])
            with corpus_scratch(settings):
                read_with_timeout(reader, first, 0)
            self.assertNotEqual(
                first.with_suffix(".pid").read_text(encoding="utf-8"), pid_one
            )

    def test_new_reader_instances_reuse_one_worker(self) -> None:
        from grain.readers import register_reader, unregister_reader
        from grain.readers.timed import close_reader_workers, read_with_timeout

        register_reader(_PersistProbe())
        self.addCleanup(unregister_reader, "persist5b")
        self.addCleanup(close_reader_workers)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "a.txt"
            second = root / "b.txt"
            first.write_text("one", encoding="utf-8")
            second.write_text("two", encoding="utf-8")
            read_with_timeout(_PersistProbe(), first, 0)
            pid_one = first.with_suffix(".pid").read_text(encoding="utf-8")
            read_with_timeout(_PersistProbe(), second, 0)
            self.assertEqual(second.with_suffix(".pid").read_text(encoding="utf-8"), pid_one)

    def test_corpus_scratch_leaves_unrelated_workers(self) -> None:
        from grain.readers import register_reader, unregister_reader
        from grain.readers.timed import close_reader_workers, corpus_scratch, read_with_timeout
        from grain.store.corpus import init_corpus
        from tests.test_store import _settings

        register_reader(_PersistProbe())
        self.addCleanup(unregister_reader, "persist5b")
        self.addCleanup(close_reader_workers)
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            init_corpus(settings)
            first = settings.raw_docs_dir / "a.txt"
            first.write_text("one", encoding="utf-8")
            reader = _PersistProbe()
            read_with_timeout(reader, first, 0)
            pid_one = first.with_suffix(".pid").read_text(encoding="utf-8")
            with corpus_scratch(settings):
                pass
            read_with_timeout(reader, first, 0)
            self.assertEqual(first.with_suffix(".pid").read_text(encoding="utf-8"), pid_one)

    def test_double_fork_grandchild_is_killed_after_success(self) -> None:
        import time

        from grain.readers import register_reader, unregister_reader
        from grain.readers.timed import close_reader_workers, read_with_timeout

        register_reader(_PersistProbe())
        self.addCleanup(unregister_reader, "persist5b")
        self.addCleanup(close_reader_workers)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "daemon.txt"
            path.write_text("daemon", encoding="utf-8")
            read_with_timeout(_PersistProbe(), path, 0)
            marker = path.with_suffix(".gpid")
            self.assertTrue(marker.is_file())
            pid = int(marker.read_text(encoding="utf-8"))
            deadline = time.time() + 5
            while time.time() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                self.fail("double-fork grandchild outlived the read")


if __name__ == "__main__":
    unittest.main()
