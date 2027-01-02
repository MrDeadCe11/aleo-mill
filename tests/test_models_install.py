"""Checkpoint 1C: pinned models install once, then load offline from the verified store."""

from __future__ import annotations

import hashlib
import http.client
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

import mill.models as models
from app.cli import app
from grain.readers import get_reader, reader_state
from mill.models import ModelError, hub, manifest as mf, store
from mill.stamp import index_stamp_for
from tests import _test_models as tm
from tests.helpers import settings as mill_settings
from tests.helpers import synthetic_pdf

REAL_DOWNLOAD = hub.http_download
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _manifest(repo_id: str, files: dict[str, bytes]) -> dict:
    return {
        "schema": mf.SCHEMA,
        "repos": [
            {
                "repo_id": repo_id,
                "upstream_ref": "main",
                "revision": COMMIT,
                "dest": repo_id.replace("/", "--"),
                "files": [
                    {"path": p, "size": len(d), "sha256": hashlib.sha256(d).hexdigest()}
                    for p, d in files.items()
                ],
            }
        ],
    }


def _entry(role: str, repo_id: str, files: dict[str, bytes], **extra) -> dict:
    return {
        "role": role,
        "optional": False,
        "model_ids": [] if role == "reader" else [repo_id],
        "license": "Test-1.0",
        "notice": "",
        "manifest": _manifest(repo_id, files),
        **extra,
    }


class _Hub:
    """Serves synthetic pinned files; counts requests."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.calls = 0
        self.fail_at: int | None = None

    def add(self, repo_id: str, files: dict[str, bytes]) -> None:
        for path, data in files.items():
            self.files[f"{mf.HF_BASE_URL}/{repo_id}/resolve/{COMMIT}/{path}"] = data

    def __call__(self, url: str):
        self.calls += 1
        if self.calls == self.fail_at:
            raise OSError("simulated interruption")
        yield self.files[url]


class _StoreCase(unittest.TestCase):
    """A temporary store and synthetic pins behind the real CLI and runtime code."""

    EMB = {"config.json": b'{"v": 1}', "model.safetensors": b"\x00weights" * 50}
    OPT = {"LICENSE": b"terms", "det.onnx": b"onnx" * 10}

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.store = self.tmp / "store"
        self.hub = _Hub()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(
            patch.object(models, "default_store_root", side_effect=lambda: self.store)
        )
        self.stack.enter_context(patch("mill.models.hub.http_download", self.hub))
        self.pins({"emb": ("embedding", "org/emb", self.EMB, {}),
                   "extra": ("reader", "org/extra", self.OPT, {"optional": True, "notice": "TERMS"})})

    def pins(self, spec: dict) -> dict[str, models.Component]:
        entries = {}
        for name, (role, repo_id, files, extra) in spec.items():
            self.hub.add(repo_id, files)
            entries[name] = _entry(role, repo_id, files, **extra)
        components = models.parse_components({"schema": mf.SCHEMA, "components": entries})
        self.stack.enter_context(patch.object(models, "load_components", return_value=components))
        return components

    def cli(self, *args: str, code: int = 0):
        result = CliRunner().invoke(app, ["models", *args])
        self.assertEqual(result.exit_code, code, result.output)
        return result

    def sets(self) -> list[str]:
        return store.published_sets(self.store)


class PackagedPinTests(unittest.TestCase):
    def test_docling_component_is_the_tested_set(self):
        docling = models.get_component("docling")
        self.assertEqual(docling.manifest, tm.load_manifest())
        self.assertEqual(docling.digest, tm.manifest_digest(tm.load_manifest()))

    def test_default_settings_are_served_by_required_components(self):
        from mill.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANKER_MODEL

        for model_id, role in (
            (DEFAULT_EMBEDDING_MODEL, "embedding"), (DEFAULT_RERANKER_MODEL, "reranker")
        ):
            component = models.component_for_model(model_id, role)
            self.assertIsNotNone(component, model_id)
            self.assertFalse(component.optional)

    def test_only_marker_is_optional_and_it_carries_its_terms(self):
        components = models.load_components()
        self.assertEqual([n for n, c in components.items() if c.optional], ["marker"])
        marker = components["marker"]
        self.assertIn("LICENSE", [f.path for f in mf.pinned_files(marker.manifest)])
        for term in ("$5M", "Datalab", "customer agreement"):
            self.assertIn(term, marker.notice)
        self.assertNotIn("pymupdf4llm", components)

    def test_marker_pins_match_the_installed_library(self):
        if importlib.util.find_spec("indra_ocr") is None:
            self.skipTest("marker not installed")
        from indra_ocr import models as indra

        [repo] = models.get_component("marker").manifest["repos"]
        self.assertEqual((repo["repo_id"], repo["upstream_ref"]), (indra.HF_REPO, indra.HF_REVISION))
        pinned = {entry["path"] for entry in repo["files"]}
        self.assertLessEqual({*indra.FILES, *indra.MATH_FILES, *indra.MATH_OPTIONAL}, pinned)

    def test_rejects_malformed_components(self):
        good = _entry("embedding", "org/emb", {"config.json": b"{}"})
        two = dict(good, manifest={
            "schema": 1,
            "repos": good["manifest"]["repos"] + _manifest("org/b", {"a.json": b"{}"})["repos"],
        })
        bad = {
            "role": dict(good, role="other"),
            "optional": dict(good, optional="no"),
            "ids": dict(good, model_ids="org/emb"),
            "license": dict(good, license=""),
            "manifest": dict(good, manifest=[]),
            "two_repos": two,
            "unknown_key": dict(good, token="x"),
        }
        for name, entry in bad.items():
            with self.subTest(name=name), self.assertRaises(ModelError):
                models.parse_components({"schema": 1, "components": {"c": entry}})


class InstallTests(_StoreCase):
    def test_installs_required_only_then_reuses(self):
        self.cli("install")
        self.assertEqual(self.sets(), [models.get_component("emb").digest])
        calls = self.hub.calls
        self.assertIn("already installed", self.cli("install").output)
        self.assertEqual(self.hub.calls, calls)
        path = models.model_path("org/emb", "embedding")
        self.assertEqual((path / "config.json").read_bytes(), self.EMB["config.json"])

    def test_optional_component_needs_naming_and_shows_terms(self):
        self.assertNotIn("TERMS", self.cli("install").output)
        with self.assertRaisesRegex(ModelError, "install --component extra"):
            models.component_path("extra")
        self.assertIn("TERMS", self.cli("install", "--component", "extra").output)
        self.assertTrue((models.component_path("extra") / "org--extra" / "LICENSE").is_file())
        self.cli("install", "--component", "nope", code=1)

    def test_interrupted_install_publishes_nothing_and_can_be_retried(self):
        self.hub.fail_at = 2
        self.cli("install", code=1)
        self.assertEqual(self.sets(), [])
        self.assertEqual(list((self.store / "staging").iterdir()), [])
        with self.assertRaises(ModelError):
            models.component_path("emb")
        self.cli("install")
        models.component_path("emb")

    def test_broken_http_response_is_reported_without_a_traceback(self):
        response = MagicMock()
        response.__enter__.return_value.read.side_effect = http.client.IncompleteRead(b"x", 9)
        for failure in ({"side_effect": http.client.BadStatusLine("x")},
                        {"return_value": response}):
            opener = MagicMock()
            opener.open.configure_mock(**failure)
            with (
                self.subTest(failure=failure),
                patch("mill.models.hub.http_download", REAL_DOWNLOAD),
                patch("mill.models.hub._opener", return_value=opener),
            ):
                result = self.cli("install", code=1)
                self.assertIn("broken response", result.output)
                self.assertIsInstance(result.exception, SystemExit)
                self.assertEqual(list((self.store / "staging").iterdir()), [])

    def test_wrong_bytes_are_not_published(self):
        url = next(u for u in self.hub.files if u.endswith("/emb/resolve/" + COMMIT + "/config.json"))
        self.hub.files[url] = b'{"v": 2}'
        self.cli("install", code=1)
        self.assertEqual(self.sets(), [])

    def test_corrupt_set_is_refused_everywhere_and_never_overwritten(self):
        self.cli("install")
        target = models.model_path("org/emb", "embedding") / "config.json"
        info = target.stat()
        target.write_bytes(b'{"v": 9}')
        os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))
        with self.assertRaisesRegex(ModelError, "sha256 mismatch"):
            models.component_path("emb")
        self.cli("verify", code=1)
        self.assertIn("by hand", self.cli("install", code=1).output)
        self.assertEqual(target.read_bytes(), b'{"v": 9}')

    def test_unpinned_file_in_a_set_is_refused(self):
        self.cli("install")
        (models.model_path("org/emb", "embedding") / "adapter_config.json").write_text("{}")
        with self.assertRaisesRegex(ModelError, "unexpected file"):
            models.component_path("emb")

    def test_unchanged_set_is_not_hashed_again(self):
        self.cli("install")
        with patch("mill.models.store.hashlib.file_digest", side_effect=AssertionError("hashed")):
            models.component_path("emb")
        for record in (self.store / "verified").iterdir():
            record.unlink()
        with patch(
            "mill.models.store.hashlib.file_digest", side_effect=hashlib.file_digest
        ) as digest:
            models.component_path("emb")
            self.assertEqual(digest.call_count, len(self.EMB))
            models.component_path("emb")
            self.assertEqual(digest.call_count, len(self.EMB))

    def test_update_rollback_and_prune(self):
        self.cli("install")
        old = models.get_component("emb").digest
        new_files = dict(self.EMB, **{"config.json": b'{"v": 2}'})
        # Same repo at the same commit would be a different file; use a new repo name.
        self.pins({"emb": ("embedding", "org/emb2", new_files, {})})
        with self.assertRaises(ModelError):
            models.component_path("emb")
        self.cli("install")
        new = models.get_component("emb").digest
        self.assertEqual(self.sets(), sorted([old, new]))

        calls = self.hub.calls
        self.pins({"emb": ("embedding", "org/emb", self.EMB, {})})
        self.assertEqual(models.component_path("emb").name, old)
        self.assertEqual(self.hub.calls, calls)

        self.assertIn(f"would remove {new}", self.cli("prune").output)
        self.assertEqual(self.sets(), sorted([old, new]))
        self.assertIn("not selected", self.cli("list").output)
        outside = self.tmp / "outside"
        outside.mkdir()
        (outside / "keep").write_text("x")
        (self.store / "staging" / "stray").write_text("x")
        (self.store / "staging" / "link").symlink_to(outside, target_is_directory=True)
        self.cli("prune", "--yes")
        self.assertTrue((outside / "keep").exists())
        self.assertEqual(self.sets(), [old])
        models.component_path("emb")
        self.assertEqual(list((self.store / "staging").iterdir()), [])
        self.assertIn("Nothing to remove", self.cli("prune", "--yes").output)

    def test_prune_and_list_without_a_store(self):
        self.assertIn("missing", self.cli("list").output)
        self.cli("prune", "--yes")
        self.assertFalse(self.store.exists())


class BundleTests(_StoreCase):
    def setUp(self) -> None:
        super().setUp()
        self.cli("install")
        self.cli("install", "--component", "extra")
        self.bundle = self.tmp / "bundle.tar"
        result = self.cli(
            "export", "--out", str(self.bundle), "--component", "emb", "--component", "extra"
        )
        self.assertIn("TERMS", result.output)
        self.calls = self.hub.calls
        self.store = self.tmp / "other-site"

    def test_default_export_excludes_installed_optional_files_and_pins(self):
        self.store = self.tmp / "store"
        bundle = self.tmp / "required.tar"
        result = self.cli("export", "--out", str(bundle))
        self.assertNotIn("TERMS", result.output)
        self.assertIn("extra: ok", self.cli("verify").output)
        required = models.get_component("emb")
        with tarfile.open(bundle) as archive:
            index = json.load(archive.extractfile(store.BUNDLE_INDEX))
            self.assertEqual(index["sets"], {required.digest: required.manifest})
            self.assertEqual(
                set(archive.getnames()),
                {store.BUNDLE_INDEX} | {
                    f"{required.digest}/{f.relpath}" for f in mf.pinned_files(required.manifest)
                },
            )
        self.store = self.tmp / "other-site"
        self.cli("import", str(bundle))
        self.assertEqual(self.sets(), [required.digest])

    def test_explicit_optional_export_includes_license_and_only_named_set(self):
        self.store = self.tmp / "store"
        bundle = self.tmp / "optional.tar"
        result = self.cli("export", "--component", "extra", "--out", str(bundle))
        self.assertIn("TERMS", result.output)
        self.store = self.tmp / "other-site"
        self.cli("import", str(bundle))
        self.assertEqual(self.sets(), [models.get_component("extra").digest])
        license_path = models.component_path("extra") / "org--extra" / "LICENSE"
        self.assertEqual(license_path.read_bytes(), self.OPT["LICENSE"])

    def _rewrite(self, change) -> Path:
        """Copy the bundle, passing each (TarInfo, data) through `change`."""
        out = self.tmp / "changed.tar"
        with tarfile.open(self.bundle) as src, tarfile.open(out, "w") as dst:
            for info in src:
                item = change(info, src.extractfile(info).read())
                if item is not None:
                    info, data = item
                    info.size = len(data)
                    dst.addfile(info, io.BytesIO(data))
        return out

    def test_round_trip_needs_no_network(self):
        output = self.cli("import", str(self.bundle)).output
        self.assertIn("TERMS", output)
        self.assertEqual(self.hub.calls, self.calls)
        self.assertEqual(len(self.sets()), 2)
        path = models.model_path("org/emb", "embedding")
        self.assertEqual((path / "model.safetensors").read_bytes(), self.EMB["model.safetensors"])
        self.assertIn("already installed", self.cli("import", str(self.bundle)).output)

    def test_export_never_replaces_a_file_or_exports_a_corrupt_set(self):
        before = self.bundle.read_bytes()
        self.store = self.tmp / "store"
        self.cli("export", "--out", str(self.bundle), code=1)
        self.assertEqual(self.bundle.read_bytes(), before)
        (models.component_path("extra") / "org--extra" / "LICENSE").write_bytes(b"TERMS")
        self.cli("export", "--component", "extra", "--out", str(self.tmp / "bad.tar"), code=1)
        self.assertFalse((self.tmp / "bad.tar").exists())

    def test_damaged_bundles_publish_nothing_from_the_damaged_set(self):
        def tamper(info, data):
            return info, (b"x" * len(data) if info.name.endswith("config.json") else data)

        def drop(info, data):
            return None if info.name.endswith("config.json") else (info, data)

        last = max(c.digest for c in models.load_components().values())

        def shorten(info, data):  # in the set that would be published last
            return info, (data[:-1] if info.name.startswith(last) else data)

        # Missing or resized entries are found before anything is published.
        for change in (drop, shorten):
            with self.subTest(change=change.__name__):
                self.cli("import", str(self._rewrite(change)), code=1)
                self.assertEqual(self.sets(), [])
        self.cli("import", str(self._rewrite(tamper)), code=1)
        self.assertNotIn(models.get_component("emb").digest, self.sets())
        truncated = self.tmp / "short.tar"
        truncated.write_bytes(self.bundle.read_bytes()[:3000])
        self.cli("import", str(truncated), code=1)
        self.cli("import", str(self.tmp / "absent.tar"), code=1)

    def test_bundle_cannot_bring_its_own_pins(self):
        self.pins({"emb": ("embedding", "org/emb2", self.EMB, {})})
        self.assertIn("does not pin", self.cli("import", str(self.bundle), code=1).output)
        self.assertEqual(self.sets(), [])

    def test_malformed_index_is_refused(self):
        emb = models.get_component("emb").digest

        def altered(top):
            top["sets"][emb]["repos"][0]["revision"] = "f" * 40

        changes = {
            "boolean schema": lambda top: top.update(schema=True),
            "no sets": lambda top: top.update(sets={}),
            "altered manifest": altered,
            "manifest type": lambda top: top["sets"].update({emb: None}),
            "unlisted files": lambda top: top["sets"].pop(emb),
        }
        for name, change in changes.items():
            def rewrite(info, data, change=change):
                if info.name == store.BUNDLE_INDEX:
                    top = json.loads(data)
                    change(top)
                    data = json.dumps(top).encode()
                return info, data

            with self.subTest(name=name):
                result = self.cli("import", str(self._rewrite(rewrite)), code=1)
                self.assertIsInstance(result.exception, SystemExit)
                self.assertEqual(self.sets(), [])

    def test_links_and_repeated_entries_are_refused(self):
        for kind in ("link", "repeat"):
            out = self.tmp / f"{kind}.tar"
            with tarfile.open(self.bundle) as src, tarfile.open(out, "w") as dst:
                for info in src:
                    dst.addfile(info, src.extractfile(info))
                extra = tarfile.TarInfo("evil" if kind == "link" else info.name)
                if kind == "link":
                    extra.type, extra.linkname = tarfile.SYMTYPE, "/etc/passwd"
                dst.addfile(extra)
            with self.subTest(kind=kind):
                self.assertIn("unexpected bundle entry", self.cli("import", str(out), code=1).output)
                self.assertEqual(self.sets(), [])


class OfflineLoadTests(_StoreCase):
    """Real Sentence Transformers loads of tiny random models, inside the network-less sandbox."""

    def test_parent_disables_telemetry_before_first_model_import(self):
        # Start cold: the test runner itself has already imported the model libraries.
        code = """
import os, sys
from unittest.mock import patch

keys = ("HF_HUB_DISABLE_TELEMETRY", "ORT_DISABLE_TELEMETRY", "DO_NOT_TRACK")
for key in keys:
    os.environ.pop(key, None)

class FirstImport:
    def find_spec(self, fullname, path, target=None):
        if fullname in ("sentence_transformers", "transformers", "onnxruntime", "huggingface_hub"):
            for key in keys:
                if os.environ.get(key) != "1":
                    raise SystemExit(f"{fullname} imported before {key} was set")
        if fullname == "sentence_transformers":
            raise SystemExit(0)

sys.meta_path.insert(0, FirstImport())
import app.cli
from grain.embeddings import load_embedding_model
from grain.rerank import load_reranker_model

load = load_embedding_model if sys.argv[1] == "embedding" else load_reranker_model
with patch("grain.embeddings.model_path", return_value="/store/model"):
    load("org/model", allow_external_calls=True, refresh=False)
raise SystemExit("model library import was not observed")
"""
        for role in ("embedding", "reranker"):
            with self.subTest(role=role):
                proc = subprocess.run(
                    [sys.executable, "-c", code, role], capture_output=True, text=True
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

    def _tiny(self, save_dir: Path, *, cross: bool) -> dict[str, bytes]:
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.models import Pooling, Transformer
        from tokenizers import Tokenizer
        from tokenizers.models import WordPiece
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import (
            BertConfig,
            BertForSequenceClassification,
            BertModel,
            PreTrainedTokenizerFast,
        )

        words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "lock", "out", "wash"]
        raw = Tokenizer(WordPiece({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
            sep_token="[SEP]", mask_token="[MASK]", model_max_length=16,
        )
        config = BertConfig(
            vocab_size=len(words), hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=16, max_position_embeddings=32, num_labels=1,
        )
        base = save_dir / "base"
        (BertForSequenceClassification if cross else BertModel)(config).save_pretrained(base)
        tokenizer.save_pretrained(base)
        out = base
        if not cross:
            out = save_dir / "st"
            body = Transformer(str(base))
            SentenceTransformer(modules=[body, Pooling(8)]).save(str(out))
        return {
            str(p.relative_to(out)): p.read_bytes()
            for p in out.rglob("*")
            if p.suffix in {".json", ".safetensors"} and p.stat().st_size
        }

    def test_embeddings_and_reranker_load_from_the_store(self):
        from grain.embeddings import LocalEmbeddings
        from grain.rerank import LocalReranker

        self.pins({
            "e": ("embedding", "org/tiny", self._tiny(self.tmp / "e", cross=False), {}),
            "r": ("reranker", "org/cross", self._tiny(self.tmp / "r", cross=True), {}),
        })
        settings = replace(
            mill_settings(self.tmp), embedding_model="org/tiny", reranker_model="org/cross"
        )
        for build in (LocalEmbeddings, LocalReranker):
            with self.assertRaisesRegex(ModelError, "models install"):
                build(settings)
        self.cli("install")
        self.assertEqual(len(LocalEmbeddings(settings).embed_query("lock out")), 8)
        self.assertEqual(len(LocalReranker(settings).score("lock", ["out", "wash"])), 2)


class ReaderModelTests(_StoreCase):
    def _env(self, **values: str):
        cleared = {k: v for k, v in os.environ.items() if not k.endswith("_OFFLINE")}
        cleared.pop("DOCLING_ARTIFACTS_PATH", None)
        return patch.dict(os.environ, {**cleared, **values}, clear=True)

    def test_unpinned_readers_refuse_to_run_offline(self):
        for reader_id in ("mineru", "unstructured", "pymupdf4llm"):
            with self.subTest(reader=reader_id), self._env(ALLOW_EXTERNAL_CALLS="false"):
                with self.assertRaisesRegex(RuntimeError, "no pinned models"):
                    get_reader(reader_id).read(self.tmp / "absent.pdf")
            with self.subTest(reader=reader_id), self._env(ALLOW_EXTERNAL_CALLS="true"):
                get_reader(reader_id).prepare()

    def test_pinned_readers_go_offline_even_when_calls_are_allowed(self):
        import huggingface_hub.constants as constants

        for reader_id in ("docling", "marker"):
            with (
                self.subTest(reader=reader_id),
                self._env(ALLOW_EXTERNAL_CALLS="true"),
                patch.object(constants, "HF_HUB_OFFLINE", False),
            ):
                get_reader(reader_id).prepare()
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertTrue(constants.HF_HUB_OFFLINE)

    def test_marker_is_unavailable_until_its_models_are_installed(self):
        marker = get_reader("marker")
        self.pins({"marker": ("reader", "datalab-to/indra-ocr", self.OPT, {"optional": True})})
        with patch("grain.readers.marker.module_available", return_value=True):
            self.assertEqual(reader_state(marker, disabled=set(), allow=None), "unavailable")
            self.cli("install", "--component", "marker")
            self.assertEqual(reader_state(marker, disabled=set(), allow=None), "active")

    def test_marker_loads_from_its_pinned_folder(self):
        self.pins({"marker": ("reader", "org/marker", self.OPT, {"optional": True})})
        self.cli("install", "--component", "marker")
        with (
            self._env(),
            patch("grain.readers.marker._use_pinned_models", side_effect=InterruptedError) as use,
            self.assertRaises(InterruptedError),
        ):
            get_reader("marker").read(self.tmp / "absent.pdf")
        use.assert_called_once_with(models.component_path("marker") / "org--marker")

    def test_marker_settings_leave_nothing_to_download_or_start(self):
        """Checked against the installed library, in a fresh interpreter as in the worker."""
        if importlib.util.find_spec("marker") is None:
            self.skipTest("marker not installed")
        folder = self.tmp / "indra"
        folder.mkdir()
        (folder / "LICENSE").write_text("terms")
        code = (
            "import sys, urllib.request\n"
            "from pathlib import Path\n"
            "from grain.readers.marker import _use_pinned_models\n"
            f"_use_pinned_models(Path({str(folder)!r}))\n"
            "import requests\n"
            "def refuse(*a, **k): raise SystemExit('network call')\n"
            "requests.get = urllib.request.urlopen = refuse\n"
            "from marker.util import download_font\n"
            "download_font()\n"
            "from surya.settings import settings\n"
            "assert settings.SURYA_INFERENCE_AUTOSTART is False\n"
            "import os\n"
            f"assert os.environ['INDRA_OCR_MODEL_DIR'] == {str(folder)!r}\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])

    def test_docling_override_must_hold_the_pinned_files(self):
        docling = get_reader("docling")
        self.pins({"docling": ("reader", "org/docling", self.EMB, {})})
        with self._env():
            with self.assertRaisesRegex(ModelError, "models install"):
                docling.models_path()
            self.cli("install")
            installed = docling.models_path()
        with self._env(DOCLING_ARTIFACTS_PATH=str(installed)):
            self.assertEqual(docling.models_path(), installed)
        with self._env(DOCLING_ARTIFACTS_PATH=str(self.tmp)), self.assertRaises(ModelError):
            docling.models_path()
        moved = self.tmp / "moved"
        shutil.copytree(installed, moved)
        with self._env(DOCLING_ARTIFACTS_PATH=str(moved)):
            self.assertEqual(docling.models_path(), moved)
            (moved / "org--docling" / "generation_config.json").write_text("{}")
            with self.assertRaisesRegex(ModelError, "unexpected file"):
                docling.models_path()

    def test_docling_version_must_match_its_pins(self):
        manifest = {**_manifest("org/docling", self.EMB), "docling_version": "1.0"}
        self.pins({"docling": ("reader", "org/docling", self.EMB, {"manifest": manifest})})
        self.cli("install")
        with self._env():
            with patch("mill.models.version", return_value="1.0"):
                get_reader("docling").models_path()
                self.cli("verify")
            with patch("mill.models.version", return_value="2.0"):
                with self.assertRaisesRegex(ModelError, "pinned for 1.0"):
                    get_reader("docling").models_path()
                self.assertIn("pinned for 1.0", self.cli("verify", code=1).output)

    def _corpus(self, *, installed: tuple[str, ...] = ()):
        """A one-document index, a new PDF, and both pinned reader libraries present."""
        from grain.store import open_store_for_write

        self.pins({"docling": ("reader", "org/docling", self.EMB, {}),
                   "marker": ("reader", "org/marker", self.OPT, {"optional": True})})
        for name in installed:
            self.cli("install", "--component", name)
        settings = mill_settings(self.tmp)
        settings.raw_docs_dir.mkdir(parents=True, exist_ok=True)
        (settings.raw_docs_dir / "a.txt").write_text("Isolate energy before service.")
        self.stack.enter_context(self._env())
        for name in ("docling", "marker"):
            self.stack.enter_context(
                patch(f"grain.readers.{name}.module_available", return_value=True)
            )
        store = open_store_for_write(settings)
        self._ingest(settings, store)
        self.assertGreater(store.count(), 0)
        synthetic_pdf(settings.raw_docs_dir / "b.pdf")
        return settings, store

    def _ingest(self, settings, store, **kwargs) -> int:
        from grain.ingest import ingest

        class Embeddings:
            def embed_documents(self, texts):
                return [[1.0, 0.0] for _ in texts]

        return ingest(settings, embeddings=Embeddings(), store=store, **kwargs)

    def test_missing_docling_models_stop_ingest_before_the_index_is_touched(self):
        settings, store = self._corpus()
        count = store.count()
        for rebuild in (False, True):
            with self.subTest(rebuild=rebuild):
                with self.assertRaisesRegex(ModelError, "models install"):
                    self._ingest(settings, store, rebuild=rebuild)
                self.assertEqual(store.count(), count)
        # A disabled reader needs no models, and neither does a corpus without PDFs.
        self._ingest(replace(settings, readers=("pypdf",)), store, rebuild=True)
        (settings.raw_docs_dir / "b.pdf").unlink()
        self._ingest(settings, store, rebuild=True)

    def test_explicitly_named_marker_is_required(self):
        from grain.readers.review import ReaderReview, load_review, save_review

        settings, store = self._corpus(installed=("docling",))
        pypdf = replace(settings, readers=("pypdf",))
        review = self.tmp / "readers.review.yaml"
        cases = {
            "allow-list": (replace(settings, readers=("marker",)), None),
            "fallback": (replace(pypdf, pdf_reader_fallback="marker"), None),
            "file": (pypdf, "files:\n  b.pdf:\n    prefer: marker\n"),
            "page": (pypdf, "files:\n  b.pdf:\n    pages:\n      2:\n        prefer: marker\n"),
        }
        for name, (case, text) in cases.items():
            with self.subTest(name=name):
                save_review(ReaderReview(), case)
                if text:
                    review.write_text(text)
                    save_review(load_review(review), case)
                with self.assertRaisesRegex(ModelError, "install --component marker"):
                    self._ingest(case, store, rebuild=True)
                self.assertGreater(store.count(), 0)
        review.write_text("files:\n  b.pdf:\n    prefer: marker\n    tags: [skip_index]\n")
        save_review(load_review(review), pypdf)
        self._ingest(pypdf, store, rebuild=True)
        save_review(ReaderReview(), pypdf)
        self._ingest(replace(pypdf, readers_disable=("marker",), pdf_reader_fallback="marker"),
                     store, rebuild=True)

    def test_offline_comparison_excludes_unpinned_readers_and_old_reports(self):
        from grain.compare import compare_readers
        from grain.readers import MillDocument, MillItem

        settings, _ = self._corpus(installed=("docling",))
        blocked = ("mineru", "unstructured", "pymupdf4llm")
        for name in blocked:
            self.stack.enter_context(patch.object(get_reader(name), "available", return_value=True))
        settings = replace(settings, readers=("docling", "pypdf", *blocked))
        out = self.tmp / "compare.jsonl"

        def read(reader, path, *args, **kwargs):
            if reader.id in blocked:
                raise RuntimeError("online reader failed")
            return MillDocument(
                source=str(path), reader_id=reader.id, locator_type="page",
                items=(MillItem(kind="paragraph", text="Same procedure."),),
            )

        online_settings = replace(
            settings, allow_external_calls=True, compare_all_readers=True
        )
        with patch("grain.compare.read_with_timeout", side_effect=read) as worker:
            online = compare_readers(online_settings, report_path=out)
            self.assertEqual(online.flagged_files, 1)
            self.assertEqual(worker.call_count, 5)
            worker.reset_mock()
            with self._env(ALLOW_EXTERNAL_CALLS="true"):
                offline = compare_readers(settings, report_path=out)
                worker.assert_not_called()
                called = [c.args[0].id for c in worker.call_args_list]
                for name in blocked:
                    self.assertNotIn(name, called)
                worker.reset_mock()
                fresh = compare_readers(settings, report_path=out, force=True)
            self.assertEqual([c.args[0].id for c in worker.call_args_list], ["docling", "pypdf"])
        for result in (offline, fresh):
            self.assertEqual(result.flagged_files, 0)
            skipped = {r["reader_id"]: r["state"] for r in result.rows[0]["skipped_readers"]}
            for name in blocked:
                self.assertEqual(skipped[name], "unavailable_offline")

    def test_offline_only_selection_stops_before_rebuild_or_fallback(self):
        from grain.compare import compare_readers

        settings, store = self._corpus()
        settings = replace(settings, readers=("mineru",))
        with patch.object(get_reader("mineru"), "available", return_value=True):
            with self.assertRaisesRegex(ModelError, "ALLOW_EXTERNAL_CALLS=false"):
                self._ingest(settings, store, rebuild=True)
            self.assertGreater(store.count(), 0)
            with self.assertRaisesRegex(ModelError, "ALLOW_EXTERNAL_CALLS=false"):
                compare_readers(settings, report_path=self.tmp / "report.jsonl")

    def test_offline_ingest_skips_blocked_workers_but_honors_explicit_overrides(self):
        from grain.readers import read_mill_document
        from grain.readers.timed import read_with_timeout

        settings, store = self._corpus()
        settings = replace(settings, readers=("mineru", "pypdf"))
        with (
            self._env(ALLOW_EXTERNAL_CALLS="true"),
            patch.object(get_reader("mineru"), "available", return_value=True),
            patch("grain.compare.compare_readers") as bakeoff,
            patch("grain.readers.timed.read_with_timeout", wraps=read_with_timeout) as worker,
        ):
            self._ingest(settings, store, rebuild=True)
            bakeoff.assert_not_called()
            self.assertEqual({c.args[0].id for c in worker.call_args_list}, {"text", "pypdf"})
            worker.reset_mock()
            for override in (
                {"prefer": "mineru"}, {"page_prefers": {1: "mineru"}}, {"fallback": "mineru"}
            ):
                with self.subTest(override=override), self.assertRaisesRegex(ModelError, "mineru"):
                    read_mill_document(
                        settings.raw_docs_dir / "b.pdf", readers_raw="pypdf",
                        allow_external_calls=False, **override,
                    )
            worker.assert_not_called()

    def test_explicit_missing_library_stops_before_rebuild_or_fallback(self):
        from grain.compare import compare_readers
        from grain.readers import read_mill_document

        settings, store = self._corpus(installed=("docling", "marker"))
        settings = replace(settings, readers=("marker",))
        with patch("grain.readers.marker.module_available", return_value=False):
            with self.assertRaisesRegex(ModelError, "marker.*package"):
                self._ingest(settings, store, rebuild=True)
            self.assertGreater(store.count(), 0)
            with self.assertRaisesRegex(ModelError, "marker.*package"):
                compare_readers(settings, report_path=self.tmp / "compare.jsonl")
            with self.assertRaisesRegex(ModelError, "marker.*package"):
                read_mill_document(settings.raw_docs_dir / "b.pdf", readers_raw="marker")

    def test_unnamed_marker_is_optional(self):
        from grain.readers import require_reader_models

        self._corpus(installed=("docling",))
        require_reader_models("", "")
        require_reader_models("marker", "marker")
        with self.assertRaisesRegex(ModelError, "install --component marker"):
            require_reader_models("marker", "")
        with patch("grain.readers.marker.module_available", return_value=False):
            require_reader_models("", "")
            require_reader_models("marker", "marker")
            with self.assertRaisesRegex(ModelError, "marker.*package"):
                require_reader_models("marker", "")
            with self.assertRaisesRegex(ModelError, "marker.*package"):
                require_reader_models("pypdf", "", named=("marker",))

    def test_compare_needs_models_unless_it_only_reads_sidecars(self):
        from grain.compare import compare_readers

        settings, _store = self._corpus()
        out = self.tmp / "report.jsonl"
        with self.assertRaisesRegex(ModelError, "models install"):
            compare_readers(settings, report_path=out)
        self.assertFalse(out.exists())
        compare_readers(settings, report_path=out, from_sidecars=True)

    def test_cli_reports_missing_models_without_a_traceback(self):
        from mill.runtime import Mill

        settings, store = self._corpus()
        mill = Mill(settings)
        mill._embeddings, mill._store = object(), store
        with (
            patch("app.cli.load_settings", return_value=settings),
            patch("app.cli.open_mill", return_value=(mill, None)),
        ):
            for command in (["ingest"], ["ingest", "--rebuild"], ["compare-readers"]):
                with self.subTest(command=command):
                    result = CliRunner().invoke(app, command)
                    self.assertEqual(result.exit_code, 1, result.output)
                    self.assertIsInstance(result.exception, SystemExit)
                    self.assertIn("models install", result.output)

    def test_worker_environment_disables_library_telemetry(self):
        from grain.procenv import child_env

        env = child_env("worker", source={"ORT_DISABLE_TELEMETRY": "0"})
        self.assertEqual(env["ORT_DISABLE_TELEMETRY"], "1")
        self.assertEqual(env["DO_NOT_TRACK"], "1")


class StampTests(unittest.TestCase):
    def _stamp(self, **changes) -> dict:
        from mill.config import DEFAULT_EMBEDDING_MODEL

        base = replace(mill_settings(Path("/tmp/x")), embedding_model=DEFAULT_EMBEDDING_MODEL)
        return index_stamp_for(replace(base, **changes))

    def _repinned(self, name: str):
        components = dict(models.load_components())
        changed = json.loads(json.dumps(components[name].manifest))
        changed["repos"][0]["revision"] = COMMIT
        components[name] = replace(components[name], manifest=changed)
        return patch("mill.stamp.load_components", return_value=components), patch.object(
            models, "load_components", return_value=components
        )

    def test_used_pins_are_always_stamped(self):
        pins = self._stamp()["model_pins"]
        self.assertIn("embedding-minilm", pins)
        self.assertIn("docling", pins)

    def test_fallback_pin_is_stamped_even_outside_the_allow_list(self):
        one, two = self._repinned("docling")
        with one, two:
            settings = dict(readers=("pypdf",), pdf_reader_fallback="docling")
            self.assertIn("docling", self._stamp(**settings)["model_pins"])
            self.assertNotIn("docling", self._stamp(**settings, readers_disable=("docling",))["model_pins"])

    def test_review_pin_change_blocks_full_and_targeted_ingest(self):
        from grain.ingest import Ingestor, StampMismatchError
        from grain.store import open_store_for_write

        for decision in ("prefer: docling", "pages: {1: {prefer: docling}}"):
            with self.subTest(decision=decision), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                settings = mill_settings(root, readers=("pypdf",))
                settings.raw_docs_dir.mkdir()
                synthetic_pdf(settings.raw_docs_dir / "manual.pdf")
                text = settings.raw_docs_dir / "other.txt"
                text.write_text("Unrelated document.")
                from grain.readers.review import load_review, save_review

                review_yaml = root / "readers.review.yaml"
                review_yaml.write_text(f"files:\n  manual.pdf:\n    {decision}\n")
                store = open_store_for_write(settings)
                save_review(load_review(review_yaml), settings)
                emb = MagicMock()
                emb.embed_documents.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]

                def read(reader, path, *args, **kwargs):
                    if reader.id == "docling":
                        return replace(get_reader("pypdf").read(path), reader_id="docling")
                    return reader.read(path)

                with (
                    patch("grain.readers.docling.module_available", return_value=True),
                    patch.object(get_reader("docling"), "models_path", return_value=root),
                    patch("grain.readers.timed.read_with_timeout", side_effect=read),
                ):
                    ingestor = Ingestor(settings, embeddings=emb, store=store)
                    ingestor.run()
                    self.assertGreater(store.count(), 0)
                    before = store.read_stamp()
                    one, two = self._repinned("docling")
                    with one, two:
                        targeted = Ingestor(settings, [text], embeddings=emb, store=store)
                        for run in (ingestor, targeted):
                            with self.assertRaises(StampMismatchError):
                                run.run()
                        self.assertEqual(store.read_stamp(), before)
                        ingestor.run(rebuild=True)
                        self.assertIn("docling", json.loads(store.read_stamp())["model_pins"])
                        self.assertEqual(targeted.run(), 0)

    def test_changed_model_changes_the_stamp_only_where_it_is_used(self):
        baseline = self._stamp()
        disabled_docling = self._stamp(readers_disable=("docling",))
        pypdf_only = self._stamp(readers=("pypdf",))
        for name in ("embedding-minilm", "docling", "marker"):
            one, two = self._repinned(name)
            with self.subTest(name=name), patch(
                "mill.stamp.is_installed", return_value=True
            ):
                before = self._stamp()
                with one, two:
                    stamp = self._stamp()
                    self.assertIn(name, stamp["model_pins"])
                    self.assertNotEqual(
                        stamp["model_pins"][name], before["model_pins"][name]
                    )
                    self.assertNotEqual(stamp, before)
        one, two = self._repinned("marker")
        with one, two, patch("mill.stamp.is_installed", return_value=False):
            stamp = self._stamp()
            self.assertNotIn("marker", stamp["model_pins"])
            self.assertEqual(
                stamp["model_pins"]["embedding-minilm"],
                baseline["model_pins"]["embedding-minilm"],
            )
            self.assertEqual(
                stamp["model_pins"]["docling"], baseline["model_pins"]["docling"]
            )
        one, two = self._repinned("docling")
        with one, two:
            disabled = self._stamp(readers_disable=("docling",))
            allow = self._stamp(readers=("pypdf",))
            self.assertNotIn("docling", disabled["model_pins"])
            self.assertNotIn("docling", allow["model_pins"])
            self.assertEqual(disabled, disabled_docling)
            self.assertEqual(allow, pypdf_only)
        one, two = self._repinned("reranker-minilm")
        with one, two:
            stamp = self._stamp()
            self.assertNotIn("reranker-minilm", stamp["model_pins"])
            self.assertEqual(stamp, baseline)


if __name__ == "__main__":
    unittest.main()
