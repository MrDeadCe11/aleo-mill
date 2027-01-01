"""Progress events, CLI bar formatting, and worker callbacks."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from grain.compare import compare_readers
from grain.ingest import Ingestor
from grain.readers import MillDocument, MillItem, register_reader, unregister_reader
from mill.progress import CliProgress, Progress, format_bar, notify
from tests.test_store import _FakeEmbeddings, _settings


class _ListStream(io.StringIO):
    def isatty(self) -> bool:
        return False


class ProgressTests(unittest.TestCase):
    def test_progress_label_and_bar(self) -> None:
        event = Progress(current=2, total=4, message="manual.pdf", stage="Ingest")
        self.assertEqual(event.percent, 50)
        self.assertIn("2/4", event.label())
        bar = format_bar(event, width=10)
        self.assertIn("50%", bar)
        self.assertIn("█", bar)

    def test_notify_prefers_progress_callback(self) -> None:
        statuses: list[str] = []
        events: list[Progress] = []
        notify(
            statuses.append,
            events.append,
            current=1,
            total=2,
            message="half",
            stage="Compare",
        )
        self.assertEqual(statuses, [])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].stage, "Compare")

    def test_cli_progress_non_tty_prints_labels(self) -> None:
        stream = _ListStream()
        bar = CliProgress(stream)
        bar.progress(Progress(1, 3, "alpha.pdf", "Ingest"))
        bar.close()
        self.assertIn("Ingest · 1/3 · alpha.pdf", stream.getvalue())

    def test_ingest_emits_progress(self) -> None:
        events: list[Progress] = []
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            settings.raw_docs_dir.mkdir(parents=True)
            (settings.raw_docs_dir / "note.txt").write_text(
                "OSHA 29 CFR 1910.147 requires lockout tagout.",
                encoding="utf-8",
            )
            Ingestor(
                settings, embeddings=_FakeEmbeddings(), store=None
            ).run(rebuild=True, on_progress=events.append)
        self.assertTrue(events)
        self.assertEqual(events[-1].stage, "Ingest")
        self.assertEqual(events[-1].current, events[-1].total)

    def test_compare_emits_progress(self) -> None:
        class _Stub:
            extensions = frozenset({".pdf"})
            id = "prog-cmp"

            def available(self) -> bool:
                return True

            def read(self, path: Path) -> MillDocument:
                return MillDocument(
                    source=str(path),
                    reader_id=self.id,
                    locator_type="page",
                    items=(MillItem(kind="paragraph", text="lockout " * 20),),
                )

        register_reader(_Stub())
        self.addCleanup(unregister_reader, "prog-cmp")
        events: list[Progress] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "a.pdf").write_bytes(b"%PDF-1.4\n")
            from tests.test_compare import _settings as compare_settings

            compare_readers(
                compare_settings(root),
                readers_raw=".pdf:prog-cmp",
                disable_raw="",
                report_path=root / "diff.jsonl",
                on_progress=events.append,
            )
        self.assertTrue(events)
        self.assertEqual(events[-1].current, events[-1].total)
        self.assertEqual(events[-1].stage, "Compare")

    def test_gui_progress_gate_keeps_latest_event_per_stage(self) -> None:
        from app.gui import ProgressGate

        scheduled: list[object] = []
        applied: list[Progress] = []
        gate = ProgressGate(scheduled.append, applied.append)
        for index in range(40):
            gate(Progress(index, 40, f"file-{index}", "Ingest"))
            gate(Progress(1, 2, "warmup", "Warmup"))
        self.assertEqual(len(scheduled), 1)
        scheduled[0]()
        self.assertEqual(len(applied), 2)
        by_stage = {event.stage: event for event in applied}
        self.assertEqual(by_stage["Ingest"].current, 39)
        self.assertEqual(by_stage["Warmup"].message, "warmup")
