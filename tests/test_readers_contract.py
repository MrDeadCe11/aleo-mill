"""Phase 0: MillDocument schema, DocumentReader registry, thin wrap round-trip."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from grain.readers import (
    BBOX_ORIGIN,
    MillDocument,
    MillItem,
    get_reader,
    list_readers,
    mill_document_to_pages,
    pages_to_document,
    read_document,
    read_mill_document,
    reader_for_path,
    register_reader,
    unregister_reader,
)
from grain.readers.base import BBox, FunctionReader
from grain.readers.optional import OptionalPdfReader
from mill.stamp import index_stamp_for
from mill.version import INDEX_VERSION
from mill.config import Settings


class ReaderContractTests(unittest.TestCase):
    def test_bbox_origin_is_top_left(self):
        self.assertEqual(BBOX_ORIGIN, "top-left")

    def test_index_version_is_shared(self):
        self.assertTrue(INDEX_VERSION)
        settings = Settings(
            openai_base_url="http://127.0.0.1:9/v1",
            openai_api_key="x",
            llm_model="dummy",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            raw_docs_dir=Path("/tmp"),
            collection_name="corpus",
            top_k=5,
            min_cosine=0.1,
            chunk_size=400,
            chunk_overlap=40,
            llm_temperature=0.0,
            llm_max_tokens=64,
            llm_thinking_budget=None,
            context_window=None,
            allow_external_calls=False,
            embedding_refresh=False,
        )
        self.assertEqual(index_stamp_for(settings)["index_version"], INDEX_VERSION)

    def test_thin_wrap_round_trip_preserves_page_text(self):
        pages = [
            {"path": "/tmp/a.txt", "page_number": 1, "content": "Alpha line\n\nBeta line"},
            {"path": "/tmp/a.txt", "page_number": 2, "content": "Gamma"},
        ]
        doc = pages_to_document("/tmp/a.txt", pages, reader_id="text", locator_type="page")
        self.assertEqual(doc.reader_id, "text")
        self.assertEqual(len(doc.items), 2)
        self.assertEqual(doc.items[0].kind, "paragraph")
        self.assertEqual(doc.items[0].headings, ())
        self.assertIsNone(doc.items[0].bbox)
        flat = mill_document_to_pages(doc)
        self.assertEqual([p["content"] for p in flat], [p["content"] for p in pages])
        self.assertEqual([p["page_number"] for p in flat], [1, 2])

    def test_mill_item_rejects_unknown_kind(self):
        with self.assertRaises(ValueError):
            MillItem(kind="chapter", text="x")

    def test_registry_lists_builtin_readers(self):
        ids = {r.id for r in list_readers()}
        for expected in ("pypdf", "epub", "text", "html", "docx", "pptx", "csv", "image"):
            self.assertIn(expected, ids)
        self.assertTrue(get_reader("pypdf").available())
        preferred_pdf = reader_for_path("manual.pdf")
        self.assertIn(".pdf", preferred_pdf.extensions)
        self.assertTrue(preferred_pdf.available())
        self.assertEqual(reader_for_path("notes.md").id, "text")

    def test_read_mill_document_txt_then_pages_match_read_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sop.txt"
            path.write_text("Wear gloves before service.", encoding="utf-8")
            doc = read_mill_document(path)
            pages = read_document(path)
        self.assertIsInstance(doc, MillDocument)
        self.assertEqual(doc.reader_id, "text")
        self.assertEqual(len(doc.items), 1)
        self.assertEqual(doc.items[0].headings, ())
        self.assertEqual(pages[0]["content"], "Wear gloves before service.")
        self.assertEqual(mill_document_to_pages(doc)[0]["content"], pages[0]["content"])

    def test_register_reader_overrides_lookup(self):
        class _Stub:
            id = "stub-phase0"
            extensions = frozenset({".stub0"})

            def available(self) -> bool:
                return True

            def read(self, path: Path) -> MillDocument:
                return MillDocument(
                    source=str(path),
                    reader_id=self.id,
                    locator_type="page",
                    items=(MillItem(kind="paragraph", text="stub"),),
                )

        register_reader(_Stub())
        self.addCleanup(unregister_reader, "stub-phase0")
        self.assertEqual(get_reader("stub-phase0").id, "stub-phase0")

    def test_index_stamp_has_structure_and_reader(self):
        settings = Settings(
            openai_base_url="http://127.0.0.1:9/v1",
            openai_api_key="x",
            llm_model="dummy",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            raw_docs_dir=Path("/tmp"),
            collection_name="corpus",
            top_k=5,
            min_cosine=0.1,
            chunk_size=400,
            chunk_overlap=40,
            llm_temperature=0.0,
            llm_max_tokens=64,
            llm_thinking_budget=None,
            context_window=None,
            allow_external_calls=False,
            embedding_refresh=False,
        )
        stamp = index_stamp_for(settings)
        self.assertEqual(stamp["index_version"], INDEX_VERSION)
        self.assertEqual(stamp["readers"], [])
        self.assertEqual(stamp["pdf_reader_fallback"], "pypdf")
        self.assertNotIn("structure_version", stamp)
        self.assertNotIn("hygiene_version", stamp)
        self.assertNotIn("normalizer_version", stamp)

    def test_bbox_fields_are_mill_only(self):
        box = BBox(x=1.0, y=2.0, w=3.0, h=4.0, page_w=612.0, page_h=792.0)
        item = MillItem(kind="figure", text="", locator=1, bbox=box)
        self.assertEqual(item.bbox.origin if hasattr(item.bbox, "origin") else BBOX_ORIGIN, "top-left")
        self.assertEqual(item.bbox.x, 1.0)

    def test_function_reader_emits_mill_document(self):
        def extract(path: Path) -> list[dict]:
            return [{"path": str(path), "page_number": 1, "content": "hello"}]

        reader = FunctionReader(
            id="fn",
            extensions=frozenset({".fn"}),
            locator_type="page",
            extract=extract,
        )
        doc = reader.read(Path("/tmp/x.fn"))
        self.assertEqual(doc.items[0].text, "hello")
        self.assertIsNone(doc.items[0].bbox)


_SECRETS = {
    "OPENAI_API_KEY": "sk-synthetic-parent",
    "HF_TOKEN": "hf_synthetic_parent",
    "AWS_SECRET_ACCESS_KEY": "synthetic-aws",
    "HTTP_PROXY": "http://127.0.0.1:9",
}
_SEEN = (
    *_SECRETS,
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "ALLOW_EXTERNAL_CALLS",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN",
    "TMPDIR",
    "PATH",
)


class _EnvProbeReader:
    """Records the worker environment; module-level so the worker can unpickle it."""

    id = "env-probe"
    extensions = frozenset({".pdf"})
    locator_type = "page"

    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
        import json
        import os
        import subprocess
        import sys
        import time

        seen = {key: os.environ.get(key) for key in _SEEN}
        path.with_suffix(".env.json").write_text(json.dumps(seen), encoding="utf-8")
        path.with_suffix(".pid").write_text(str(os.getpid()), encoding="utf-8")
        if self.mode in {"hang", "spawn_ok", "spawn_fail"}:
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            path.with_suffix(".child").write_text(str(child.pid), encoding="utf-8")
        if self.mode in {"fail", "spawn_fail"}:
            raise ValueError("boom")
        if self.mode == "hang":
            time.sleep(60)
        return MillDocument(
            source=str(path),
            reader_id=self.id,
            locator_type="page",
            items=(MillItem(kind="paragraph", text="probe", locator=1),),
        )


class _IsolatedProbe(_EnvProbeReader):
    id = "isolated-probe"
    isolated = True


class _ToolProbe(OptionalPdfReader):
    """Behaves like Docling: prepares, then launches a tool without passing `env=`."""

    id = "tool-probe"

    def available(self) -> bool:
        return True

    def read(self, path: Path) -> MillDocument:
        import json
        import os
        import subprocess
        import sys

        self.prepare()
        dump = (
            "import json, os, sys; "
            "json.dump({k: os.environ.get(k) for k in sys.argv[1:]}, sys.stdout)"
        )
        tool = subprocess.run(
            [sys.executable, "-c", dump, *_SEEN], capture_output=True, text=True, check=True
        )
        record = {
            "pid": os.getpid(),
            "worker": {key: os.environ.get(key) for key in _SEEN},
            "tool": json.loads(tool.stdout),
        }
        path.with_suffix(".tool.json").write_text(json.dumps(record), encoding="utf-8")
        return MillDocument(
            source=str(path),
            reader_id=self.id,
            locator_type="page",
            items=(MillItem(kind="paragraph", text="tool", locator=1),),
        )


def _alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        # Gone before the open, or reaped between the open and the read.
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


class WorkerIsolationTests(unittest.TestCase):
    """Timed reader workers start with an allowlisted environment."""

    def _read(
        self,
        mode: str,
        timeout_s: float,
        extra_env: dict[str, str] | None = None,
        **kwargs,
    ):
        import json
        import os
        from unittest.mock import patch

        from grain.readers.timed import read_with_timeout

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pdf = Path(tmp.name) / "probe.pdf"
        pdf.write_bytes(b"%PDF-1.4 stub")
        env = {**_SECRETS, **(extra_env or {})}
        outcome: object
        with patch.dict(os.environ, env):
            for key, value in (extra_env or {}).items():
                if value == "":
                    os.environ.pop(key)
            before = dict(os.environ)
            try:
                reader = kwargs.pop("reader", None) or _EnvProbeReader(mode)
                outcome = read_with_timeout(reader, pdf, timeout_s, **kwargs)
            except Exception as exc:
                outcome = exc
            self.assertEqual(dict(os.environ), before)
        record = pdf.with_suffix(".env.json")
        seen = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
        return outcome, seen, pdf

    def _assert_no_secrets(self, seen: dict) -> None:
        for key in _SECRETS:
            self.assertIsNone(seen[key], key)

    def test_success_worker_sees_no_parent_secrets(self):
        import os

        doc, seen, pdf = self._read("ok", 20)
        self.assertIsInstance(doc, MillDocument)
        self.assertEqual(doc.items[0].text, "probe")
        self._assert_no_secrets(seen)
        self.assertTrue(seen["PATH"])
        self.assertIn("mill-reader-", seen["TMPDIR"])
        self.assertEqual(seen["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")
        self.assertNotEqual(int(pdf.with_suffix(".pid").read_text()), os.getpid())

    def test_failure_worker_sees_no_parent_secrets(self):
        error, seen, _pdf = self._read("fail", 20)
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("ValueError: boom", str(error))
        self._assert_no_secrets(seen)

    def test_timeout_kills_worker_tree_and_keeps_parent_env(self):
        import time

        from grain.readers.timed import ReaderTimeout

        error, seen, pdf = self._read("hang", 4)
        self.assertIsInstance(error, ReaderTimeout)
        self._assert_no_secrets(seen)
        child = pdf.with_suffix(".child")
        self.assertTrue(child.exists(), "reader never spawned its grandchild")
        pids = [int(pdf.with_suffix(".pid").read_text()), int(child.read_text())]
        deadline = time.monotonic() + 5
        while any(_alive(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual([pid for pid in pids if _alive(pid)], [])

    def _assert_reaped(self, pdf: Path) -> None:
        import time

        child = pdf.with_suffix(".child")
        self.assertTrue(child.exists(), "reader never spawned its grandchild")
        pid = int(child.read_text())
        deadline = time.monotonic() + 5
        while _alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(_alive(pid), "grandchild outlived the worker")

    def test_worker_descendants_killed_after_success(self):
        doc, _seen, pdf = self._read("spawn_ok", 20)
        self.assertIsInstance(doc, MillDocument)
        self._assert_reaped(pdf)

    def test_alive_is_false_when_the_process_is_reaped_during_the_read(self):
        import os
        from unittest.mock import patch

        gone = ProcessLookupError(3, "No such process")
        with patch.object(Path, "read_text", side_effect=gone):
            self.assertFalse(_alive(1))
        self.assertTrue(_alive(os.getpid()))

    def test_worker_descendants_killed_after_failure(self):
        error, _seen, pdf = self._read("spawn_fail", 20)
        self.assertIsInstance(error, RuntimeError)
        self._assert_reaped(pdf)

    def test_isolated_reader_uses_worker_without_deadline(self):
        import os

        doc, seen, pdf = self._read("ok", 0, reader=_IsolatedProbe())
        self.assertIsInstance(doc, MillDocument)
        self._assert_no_secrets(seen)
        self.assertNotEqual(int(pdf.with_suffix(".pid").read_text()), os.getpid())

    def test_pinned_reader_worker_starts_offline_when_calls_are_allowed(self):
        clear = {"HF_HUB_OFFLINE": "", "TRANSFORMERS_OFFLINE": ""}
        for component, flag in (("some-models", "1"), (None, None)):
            reader = _EnvProbeReader()
            reader.component = component
            with self.subTest(component=component):
                _doc, seen, _pdf = self._read(
                    "ok", 20, clear, reader=reader, allow_external_calls=True
                )
                self.assertEqual(seen["HF_HUB_OFFLINE"], flag)
                self.assertEqual(seen["TRANSFORMERS_OFFLINE"], flag)
                self.assertEqual(seen["ALLOW_EXTERNAL_CALLS"], "true")

    def _tool_record(self, extra_env: dict[str, str], **kwargs) -> dict:
        import json

        doc, _seen, pdf = self._read("ok", 0, extra_env, reader=_ToolProbe(), **kwargs)
        self.assertIsInstance(doc, MillDocument, doc)
        return json.loads(pdf.with_suffix(".tool.json").read_text(encoding="utf-8"))

    def test_optional_reader_tools_get_no_parent_secrets_without_deadline(self):
        import os

        record = self._tool_record({})
        self.assertNotEqual(record["pid"], os.getpid())
        for scope in ("worker", "tool"):
            for key in _SECRETS:
                self.assertIsNone(record[scope][key], f"{scope}: {key}")
        self.assertEqual(record["tool"]["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")

    def test_optional_reader_follows_caller_setting_over_shell(self):
        clear = {"HF_HUB_OFFLINE": "", "TRANSFORMERS_OFFLINE": ""}
        online = self._tool_record(
            {**clear, "ALLOW_EXTERNAL_CALLS": "false"}, allow_external_calls=True
        )
        self.assertEqual(online["worker"]["ALLOW_EXTERNAL_CALLS"], "true")
        self.assertIsNone(online["worker"]["HF_HUB_OFFLINE"])
        offline = self._tool_record(
            {**clear, "ALLOW_EXTERNAL_CALLS": "true"}, allow_external_calls=False
        )
        self.assertEqual(offline["worker"]["ALLOW_EXTERNAL_CALLS"], "false")
        self.assertEqual(offline["worker"]["HF_HUB_OFFLINE"], "1")
        self.assertEqual(offline["tool"]["HF_HUB_OFFLINE"], "1")

    def test_every_optional_reader_runs_in_worker(self):
        from grain.readers.optional import OPTIONAL_PDF_READERS
        from grain.readers.timed import runs_in_worker

        for reader in OPTIONAL_PDF_READERS:
            self.assertTrue(runs_in_worker(reader, 0), reader.id)
        self.assertFalse(runs_in_worker(get_reader("pypdf"), 0))
        self.assertTrue(runs_in_worker(get_reader("pypdf"), 5))

    def test_worker_offline_flags_follow_allow_external_calls(self):
        clear = {"HF_HUB_OFFLINE": "", "TRANSFORMERS_OFFLINE": ""}
        _doc, offline_seen, _pdf = self._read(
            "ok", 20, {**clear, "ALLOW_EXTERNAL_CALLS": "false"}
        )
        self.assertEqual(offline_seen["HF_HUB_OFFLINE"], "1")
        self.assertEqual(offline_seen["TRANSFORMERS_OFFLINE"], "1")
        _doc, online_seen, _pdf = self._read("ok", 20, {**clear, "ALLOW_EXTERNAL_CALLS": "true"})
        self.assertIsNone(online_seen["HF_HUB_OFFLINE"])

    def test_caller_setting_overrides_shell_allow_external_calls(self):
        clear = {"HF_HUB_OFFLINE": "", "TRANSFORMERS_OFFLINE": ""}
        doc, seen, _pdf = self._read(
            "ok", 20, {**clear, "ALLOW_EXTERNAL_CALLS": "true"}, allow_external_calls=False
        )
        self.assertIsInstance(doc, MillDocument)
        self.assertEqual(seen["HF_HUB_OFFLINE"], "1")
        self.assertEqual(seen["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(seen["ALLOW_EXTERNAL_CALLS"], "false")

    def test_in_process_read_applies_caller_offline_setting(self):
        import os
        from unittest.mock import patch

        from grain.readers.timed import read_with_timeout

        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "probe.pdf"
            pdf.write_bytes(b"%PDF-1.4 stub")
            cleared = {k: v for k, v in os.environ.items() if not k.endswith("_OFFLINE")}
            with patch.dict(os.environ, {**cleared, "ALLOW_EXTERNAL_CALLS": "true"}, clear=True):
                read_with_timeout(_EnvProbeReader(), pdf, 0, allow_external_calls=False)
                seen_offline = os.environ.get("HF_HUB_OFFLINE")
        self.assertEqual(seen_offline, "1")

    def test_read_mill_document_forwards_caller_setting(self):
        from unittest.mock import patch

        from grain.readers.timed import read_with_timeout

        captured: list[object] = []

        def fake(reader, path, timeout_s, *, allow_external_calls=None):
            captured.append((timeout_s, allow_external_calls))
            return read_with_timeout(reader, path, 0)

        register_reader(_EnvProbeReader())
        self.addCleanup(unregister_reader, "env-probe")
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "probe.pdf"
            pdf.write_bytes(b"%PDF-1.4 stub")
            for timeout_s in (0, 5):
                with patch("grain.readers.timed.read_with_timeout", side_effect=fake):
                    read_mill_document(
                        pdf,
                        readers_raw="env-probe",
                        disable_raw="",
                        timeout_s=timeout_s,
                        allow_external_calls=False,
                    )
        self.assertEqual(captured, [(0, False), (5, False)])

    def test_main_module_reader_runs_in_worker(self):
        import subprocess
        import sys

        from grain.procenv import child_env

        script = (
            "import sys\n"
            "from pathlib import Path\n"
            "from grain.readers import FunctionReader, MillDocument, MillItem\n"
            "from grain.readers.timed import read_with_timeout\n"
            "\n"
            "def extract(path):\n"
            "    return [{'path': str(path), 'page_number': 1, 'content': 'from-main-fn'}]\n"
            "\n"
            "class MainReader:\n"
            "    id = 'main-reader'\n"
            "    extensions = frozenset({'.pdf'})\n"
            "    locator_type = 'page'\n"
            "    def available(self):\n"
            "        return True\n"
            "    def read(self, path):\n"
            "        return MillDocument(source=str(path), reader_id=self.id,\n"
            "            locator_type='page',\n"
            "            items=(MillItem(kind='paragraph', text='from-main', locator=1),))\n"
            "\n"
            "if __name__ == '__main__':\n"
            "    doc = read_with_timeout(MainReader(), Path(sys.argv[1]), 30)\n"
            "    print(doc.items[0].text)\n"
            "    fn = FunctionReader(id='main-fn', extensions=frozenset({'.pdf'}),\n"
            "        locator_type='page', extract=extract)\n"
            "    doc = read_with_timeout(fn, Path(sys.argv[1]), 30)\n"
            "    print(doc.items[0].text)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "main_reader.py"
            path.write_text(script, encoding="utf-8")
            pdf = Path(tmp) / "probe.pdf"
            pdf.write_bytes(b"%PDF-1.4 stub")
            result = subprocess.run(
                [sys.executable, str(path), str(pdf)],
                env=child_env("worker"),
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), ["from-main", "from-main-fn"])


class ChildEnvTests(unittest.TestCase):
    SOURCE = {
        "PATH": "/usr/bin",
        "HOME": "/home/u",
        "LC_ALL": "C.UTF-8",
        "XDG_CACHE_HOME": "/home/u/.cache",
        "PYTHONPATH": "/src",
        "PYTHONHOME": "/py",
        "VIRTUAL_ENV": "/venv",
        "LD_LIBRARY_PATH": "/venv/lib",
        "TESSDATA_PREFIX": "/tessdata",
        "HF_HOME": "/models",
        "DOCLING_ARTIFACTS_PATH": "/models/docling",
        "MILL_ISOLATION_SANDBOX": "/sandbox",
        "DISPLAY": ":0",
        "WAYLAND_DISPLAY": "wayland-1",
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
        **_SECRETS,
        "GITHUB_TOKEN": "ghp_synthetic",
        "ALL_PROXY": "socks5://127.0.0.1:9",
        "MILL_SECRET": "not-a-prefix-match",
    }
    BASE = ("PATH", "HOME", "LC_ALL", "XDG_CACHE_HOME")
    PYTHON_AND_MODELS = (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "HF_HOME",
        "DOCLING_ARTIFACTS_PATH",
        "MILL_ISOLATION_SANDBOX",
    )
    DESKTOP = ("DISPLAY", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS")
    NEVER = (*_SECRETS, "GITHUB_TOKEN", "ALL_PROXY", "MILL_SECRET")

    def _assert_profile(self, env, *, present, absent):
        for key in present:
            self.assertEqual(env.get(key), self.SOURCE[key], key)
        for key in (*absent, *self.NEVER):
            self.assertNotIn(key, env)

    def test_tool_profile_is_minimal(self):
        from grain.procenv import child_env

        self._assert_profile(
            child_env("tool", source=self.SOURCE),
            present=(*self.BASE, "LD_LIBRARY_PATH", "TESSDATA_PREFIX"),
            absent=(*self.PYTHON_AND_MODELS, *self.DESKTOP),
        )

    def test_worker_profile_carries_python_and_model_paths(self):
        from grain.procenv import child_env

        env = child_env("worker", source=self.SOURCE)
        self._assert_profile(
            env,
            present=(*self.BASE, *self.PYTHON_AND_MODELS, "LD_LIBRARY_PATH"),
            absent=self.DESKTOP,
        )
        self.assertEqual(env["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")
        for profile in ("tool", "desktop"):
            self.assertNotIn(
                "HF_HUB_DISABLE_IMPLICIT_TOKEN", child_env(profile, source=self.SOURCE)
            )

    def test_desktop_profile_gets_display_but_not_mill_runtime(self):
        from grain.procenv import child_env

        self._assert_profile(
            child_env("desktop", source=self.SOURCE),
            present=(*self.BASE, *self.DESKTOP),
            absent=(*self.PYTHON_AND_MODELS, "LD_LIBRARY_PATH", "TESSDATA_PREFIX"),
        )

    def test_offline_forces_flags(self):
        from grain.procenv import OFFLINE_ENV, child_env

        source = {**self.SOURCE, "ALLOW_EXTERNAL_CALLS": "true"}
        env = child_env("worker", source=source, offline=True)
        for key, value in OFFLINE_ENV.items():
            self.assertEqual(env[key], value)
        self.assertEqual(env["ALLOW_EXTERNAL_CALLS"], "false")

    def test_apply_offline_env_switches_imported_hub(self):
        import os
        from unittest.mock import patch

        import huggingface_hub.constants as hub_constants

        from grain.procenv import apply_offline_env

        cleared = {k: v for k, v in os.environ.items() if not k.endswith("_OFFLINE")}
        with (
            patch.dict(os.environ, cleared, clear=True),
            patch.object(hub_constants, "HF_HUB_OFFLINE", False),
            patch.object(hub_constants, "HF_HUB_DISABLE_TELEMETRY", False),
        ):
            apply_offline_env(True)
            self.assertNotIn("HF_HUB_OFFLINE", os.environ)
            self.assertFalse(hub_constants.is_offline_mode())
            # Telemetry is off whatever the setting.
            for key in ("HF_HUB_DISABLE_TELEMETRY", "ORT_DISABLE_TELEMETRY", "DO_NOT_TRACK"):
                self.assertEqual(os.environ[key], "1")
            self.assertTrue(hub_constants.HF_HUB_DISABLE_TELEMETRY)
            apply_offline_env(False)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
            self.assertTrue(hub_constants.is_offline_mode())
            self.assertTrue(hub_constants.HF_HUB_DISABLE_TELEMETRY)


if __name__ == "__main__":
    unittest.main()
