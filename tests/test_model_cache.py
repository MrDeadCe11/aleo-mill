"""Checkpoint 0A: pinned offline test models are verified, staged and never fetched by tests."""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import fetch_test_models as fetch
from tests import _isolation
from tests import _test_models as tm

COMMIT = "0123456789abcdef0123456789abcdef01234567"
FILES = {
    "config.json": b'{"model_type": "tiny"}\n',
    "weights/model.safetensors": b"\x00\x01synthetic-weights" * 64,
}


def _manifest(files: dict[str, bytes] = FILES, repo_id: str = "example/tiny-model") -> dict:
    return {
        "schema": tm.SCHEMA,
        "docling_version": "0.0.0-test",
        "repos": [
            {
                "repo_id": repo_id,
                "upstream_ref": "main",
                "revision": COMMIT,
                "dest": repo_id.replace("/", "--"),
                "files": [
                    {
                        "path": path,
                        "size": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                    for path, data in files.items()
                ],
            }
        ],
    }


class _FakeHub:
    def __init__(self, files: dict[str, bytes] = FILES, repo_id: str = "example/tiny-model") -> None:
        self.files = {
            f"{tm.HF_BASE_URL}/{repo_id}/resolve/{COMMIT}/{path}": data
            for path, data in files.items()
        }
        self.calls: list[str] = []
        self.fail_after: int | None = None

    def __call__(self, url: str):
        self.calls.append(url)
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise OSError("simulated interruption")
        data = self.files[url]
        mid = len(data) // 2
        yield data[:mid]
        yield data[mid:]


def _refuse_download(url: str):
    raise AssertionError(f"unexpected download: {url}")
    yield b""  # pragma: no cover


def _child_model_env(queue) -> None:
    from tests import _test_models as child_tm

    queue.put(
        {
            "artifacts": os.environ.get(_isolation.ENV_DOCLING_ARTIFACTS),
            "store_forbidden": _isolation.is_forbidden(child_tm.default_store_root() / "probe"),
        }
    )


class ManifestValidationTests(unittest.TestCase):
    def test_valid_manifest_and_stable_digest(self) -> None:
        manifest = tm.validate_manifest(_manifest())
        reordered = copy.deepcopy(manifest)
        reordered["repos"][0] = dict(reversed(list(reordered["repos"][0].items())))
        self.assertEqual(tm.manifest_digest(manifest), tm.manifest_digest(reordered))
        self.assertEqual(tm.total_bytes(manifest), sum(len(v) for v in FILES.values()))

    def test_checked_in_pins_are_valid(self) -> None:
        manifest = tm.load_manifest()
        repos = {repo["repo_id"] for repo in manifest["repos"]}
        self.assertIn("docling-project/docling-layout-heron", repos)
        self.assertIn("docling-project/docling-models", repos)

    def test_rejects_unsafe_or_floating_entries(self) -> None:
        def mutate(fn) -> dict:
            manifest = _manifest()
            fn(manifest)
            return manifest

        def set_path(value: str):
            return lambda m: m["repos"][0]["files"][0].__setitem__("path", value)

        bad = {
            "traversal": set_path("../escape.json"),
            "absolute": set_path("/etc/passwd"),
            "dot": set_path("a/./b.json"),
            "backslash": set_path("a\\b.json"),
            "hidden": set_path(".hidden.json"),
            "pickle": set_path("pytorch_model.bin"),
            "code": set_path("modeling.py"),
            "unknown_type": set_path("model.tar"),
            "newline": set_path("config.json\n"),
            "duplicate_repo": lambda m: m["repos"].append(m["repos"][0]),
            "floating_revision": lambda m: m["repos"][0].__setitem__("revision", "main"),
            "short_revision": lambda m: m["repos"][0].__setitem__("revision", COMMIT[:12]),
            "bad_sha": lambda m: m["repos"][0]["files"][0].__setitem__("sha256", "0" * 63),
            "negative_size": lambda m: m["repos"][0]["files"][0].__setitem__("size", -1),
            "bad_dest": lambda m: m["repos"][0].__setitem__("dest", "../x"),
            "unknown_key": lambda m: m.__setitem__("token", "x"),
            "duplicate": lambda m: m["repos"][0]["files"].append(
                dict(m["repos"][0]["files"][0], path="CONFIG.json")
            ),
            "no_files": lambda m: m["repos"][0].__setitem__("files", []),
        }
        for name, fn in bad.items():
            with self.subTest(name=name), self.assertRaises(tm.ModelError):
                tm.validate_manifest(mutate(fn))

    def test_manifest_rejects_ambiguous_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text('{"schema": 1, ' + json.dumps(_manifest())[1:])
            with self.assertRaisesRegex(tm.ModelError, "duplicate"):
                tm.load_manifest(path)

    def test_proposal_never_downloads_unpinned_weights(self) -> None:
        metadata = json.dumps({
            "sha": COMMIT, "siblings": [{"rfilename": "model.safetensors"}],
        }).encode()
        with (
            patch.object(fetch, "PIN_SPEC", (("example/tiny", "main", ("model.safetensors",)),)),
            patch.object(fetch, "http_download", return_value=[metadata]) as download,
            self.assertRaisesRegex(tm.ModelError, "weight checksum"),
        ):
            fetch.propose_manifest("test")
        download.assert_called_once()

    def test_proposal_limits_metadata_and_redirects(self) -> None:
        with (
            patch.object(fetch, "MAX_METADATA_BYTES", 4),
            patch.object(fetch, "http_download", return_value=[b"123", b"45"]),
            self.assertRaisesRegex(tm.ModelError, "size limit"),
        ):
            fetch._metadata("https://huggingface.co/test")
        for url in ("http://huggingface.co", "https://example.org",
                    "https://user@huggingface.co", "https://huggingface.co:9000"):
            with self.subTest(url=url), self.assertRaises(tm.ModelError):
                fetch._check_url(url)


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.store = self.tmp / "store"
        self.manifest = _manifest()

    def _provision(self, manifest: dict | None = None, hub: _FakeHub | None = None):
        return tm.provision_set(self.store, manifest or self.manifest, hub or _FakeHub())

    def test_provision_stage_and_offline_reuse(self) -> None:
        path, reused = self._provision()
        self.assertFalse(reused)
        self.assertEqual(path, tm.set_dir(self.store, self.manifest))
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o700)
        for rel in FILES:
            mode = os.stat(path / "example--tiny-model" / rel).st_mode & 0o777
            self.assertEqual(mode, 0o600)
        again, reused = tm.provision_set(self.store, self.manifest, _refuse_download)
        self.assertTrue(reused)
        self.assertEqual(again, path)
        self.assertEqual(list((self.store / tm.STAGING_DIR).iterdir()), [])

        dest = self.tmp / "sandbox" / "models"
        staged = tm.stage_set(self.store, self.manifest, dest)
        self.assertEqual(staged, tm.total_bytes(self.manifest))
        for rel, data in FILES.items():
            src = path / "example--tiny-model" / rel
            copy_path = dest / "example--tiny-model" / rel
            self.assertEqual(copy_path.read_bytes(), data)
            self.assertNotEqual(os.stat(src).st_ino, os.stat(copy_path).st_ino)
            copy_path.write_bytes(b"sandbox overwrite")
            self.assertEqual(src.read_bytes(), data)
        tm.verify_set(self.store, self.manifest)

    def test_missing_store_or_file_fails(self) -> None:
        with self.assertRaises(tm.ModelError):
            tm.verify_set(self.store, self.manifest)
        with self.assertRaises(tm.ModelError):
            tm.stage_set(self.store, self.manifest, self.tmp / "dest")
        path, _ = self._provision()
        (path / "example--tiny-model" / "config.json").unlink()
        with self.assertRaises(tm.ModelError):
            tm.verify_set(self.store, self.manifest)
        with self.assertRaises(tm.ModelError):
            tm.stage_set(self.store, self.manifest, self.tmp / "dest2")
        self.assertFalse((self.tmp / "dest2").exists())

    def test_reflink_fallback_is_private_and_failure_cleans_up(self) -> None:
        self._provision()
        dest = self.tmp / "dest"
        with patch("fcntl.ioctl", side_effect=OSError(errno.EXDEV, "other filesystem")):
            tm.stage_set(self.store, self.manifest, dest)
        copy_path = dest / "example--tiny-model" / "config.json"
        self.assertEqual(copy_path.read_bytes(), FILES["config.json"])
        copy_path.write_bytes(b"private")
        tm.verify_set(self.store, self.manifest)
        failed = self.tmp / "failed"
        with (
            patch("fcntl.ioctl", side_effect=OSError(errno.ENOSPC, "disk full")),
            self.assertRaises(OSError),
        ):
            tm.stage_set(self.store, self.manifest, failed)
        self.assertFalse(failed.exists())

    def test_verifies_actual_staged_bytes(self) -> None:
        self._provision()
        dest = self.tmp / "dest"
        with patch.object(tm, "_snapshot", return_value=True), self.assertRaises(tm.ModelError):
            tm.stage_set(self.store, self.manifest, dest)
        self.assertFalse(dest.exists())

    def test_linked_store_directories_are_rejected_before_use(self) -> None:
        self._provision()
        for name in (tm.SETS_DIR, tm.STAGING_DIR):
            folder = self.store / name
            other = self.tmp / name
            folder.rename(other)
            folder.symlink_to(other, target_is_directory=True)
            with self.subTest(name=name), self.assertRaises(tm.ModelError):
                tm.provision_set(self.store, self.manifest, _refuse_download)
            if name == tm.SETS_DIR:
                with self.assertRaises(tm.ModelError):
                    tm.stage_set(self.store, self.manifest, self.tmp / "dest")
            folder.unlink()
            other.rename(folder)

    def test_fifo_rejected_without_waiting_for_a_writer(self) -> None:
        path, _ = self._provision()
        target = path / "example--tiny-model" / "config.json"
        target.unlink()
        os.mkfifo(target)
        with self.assertRaises(tm.ModelError):
            tm.verify_set(self.store, self.manifest)

    def test_corrupt_file_fails_and_is_never_overwritten(self) -> None:
        path, _ = self._provision()
        target = path / "example--tiny-model" / "config.json"
        original = target.read_bytes()
        target.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        with self.assertRaises(tm.ModelError):
            tm.verify_set(self.store, self.manifest)
        with self.assertRaises(tm.ModelError):
            tm.stage_set(self.store, self.manifest, self.tmp / "dest")
        with self.assertRaises(tm.ModelError):
            tm.provision_set(self.store, self.manifest, _refuse_download)
        self.assertNotEqual(target.read_bytes(), original)

    def test_rejects_symlinks_hardlinks_and_linked_parents(self) -> None:
        path, _ = self._provision()
        repo = path / "example--tiny-model"
        config = repo / "config.json"
        outside = self.tmp / "outside.json"
        outside.write_bytes(config.read_bytes())

        config.unlink()
        config.symlink_to(outside)
        with self.assertRaises(tm.ModelError):
            tm.verify_set(self.store, self.manifest)
        config.unlink()

        os.link(outside, config)
        with self.assertRaises(tm.ModelError):
            tm.stage_set(self.store, self.manifest, self.tmp / "dest")
        config.unlink()
        config.write_bytes(outside.read_bytes())
        tm.verify_set(self.store, self.manifest)

        weights = repo / "weights"
        moved = self.tmp / "weights-real"
        weights.rename(moved)
        weights.symlink_to(moved, target_is_directory=True)
        with self.assertRaises(tm.ModelError):
            tm.verify_set(self.store, self.manifest)

    def test_bad_download_is_not_published(self) -> None:
        hub = _FakeHub()
        hub.files[next(iter(hub.files))] = b'{"model_type": "evil"}\n'
        with self.assertRaises(tm.ModelError):
            self._provision(hub=hub)
        self.assertFalse(tm.set_dir(self.store, self.manifest).exists())
        self.assertEqual(list((self.store / tm.STAGING_DIR).iterdir()), [])

    def test_interrupted_update_keeps_previous_set_and_rollback_works(self) -> None:
        old_path, _ = self._provision()
        new_files = dict(FILES, **{"config.json": b'{"model_type": "tiny-v2"}\n'})
        new_manifest = _manifest(new_files)
        hub = _FakeHub(new_files)
        hub.fail_after = 1
        with self.assertRaises(OSError):
            self._provision(new_manifest, hub)
        self.assertFalse(tm.set_dir(self.store, new_manifest).exists())
        self.assertEqual(list((self.store / tm.STAGING_DIR).iterdir()), [])
        tm.verify_set(self.store, self.manifest)

        new_path, reused = self._provision(new_manifest, _FakeHub(new_files))
        self.assertFalse(reused)
        self.assertNotEqual(new_path, old_path)
        self.assertEqual(tm.verify_set(self.store, self.manifest), old_path)
        self.assertEqual(tm.verify_set(self.store, new_manifest), new_path)


class RunnerModelTests(unittest.TestCase):
    def test_only_docling_runs_need_models(self) -> None:
        self.assertTrue(_isolation.needs_models([], True))
        self.assertTrue(_isolation.needs_models(["test_readers_phase1"], True))
        self.assertTrue(_isolation.needs_models(["test_store", "test_readers_phase1"], True))
        self.assertFalse(_isolation.needs_models(["test_store", "test_model_cache"], True))
        self.assertFalse(_isolation.needs_models([], False))
        self.assertFalse(_isolation.needs_models(["test_readers_phase1"], False))

    def test_prepare_models_stages_without_provisioning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = root / "store"
            manifest = _manifest()
            tm.provision_set(store, manifest, _FakeHub())
            pins = root / "pins.json"
            pins.write_text(json.dumps(manifest), encoding="utf-8")
            sandbox = root / "sandbox"
            with (
                patch.object(tm, "provision_set", side_effect=AssertionError("provisioned")),
                patch.object(tm, "check_tesseract", return_value=None),
            ):
                env = _isolation.prepare_models(store, sandbox, pins)
            artifacts = Path(env[_isolation.ENV_DOCLING_ARTIFACTS])
            self.assertEqual(artifacts, sandbox / _isolation.MODEL_DIR)
            self.assertTrue((artifacts / "example--tiny-model" / "config.json").is_file())

    def test_prepare_models_fails_without_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pins = root / "pins.json"
            pins.write_text(json.dumps(_manifest()), encoding="utf-8")
            with (
                patch.object(tm, "check_tesseract", return_value=None),
                self.assertRaises(tm.ModelError),
            ):
                _isolation.prepare_models(root / "missing-store", root / "sandbox", pins)

    def test_missing_tesseract_is_a_prerequisite_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(tm, "check_tesseract", return_value="tesseract is not installed"),
                self.assertRaises(tm.ModelError),
            ):
                _isolation.prepare_models(Path(tmp), Path(tmp) / "sb", tm.PINS_PATH)


class WorkerModelPathTests(unittest.TestCase):
    """The real store stays unreachable; staged artifacts live in the sandbox."""

    def setUp(self) -> None:
        raw = os.environ.get(_isolation.ENV_SANDBOX, "")
        if not raw:
            raise AssertionError("run via `python -m tests._isolation`")
        self.sandbox = Path(raw).resolve()

    def test_store_is_forbidden_and_artifacts_are_sandboxed(self) -> None:
        store = tm.default_store_root()
        self.assertTrue(_isolation.is_forbidden(store / "probe"))
        with self.assertRaises(PermissionError):
            open(store / "probe-missing", encoding="utf-8")
        artifacts = os.environ.get(_isolation.ENV_DOCLING_ARTIFACTS)
        if artifacts is not None:
            self.assertEqual(Path(artifacts), self.sandbox / _isolation.MODEL_DIR)
            self.assertTrue(os.statvfs(artifacts).f_flag & os.ST_RDONLY)
        for key in ("HF_HOME", "HF_HUB_CACHE"):
            self.assertTrue(Path(os.environ[key]).is_relative_to(self.sandbox), key)

        ctx = multiprocessing.get_context("spawn")
        queue = ctx.Queue()
        proc = ctx.Process(target=_child_model_env, args=(queue,))
        proc.start()
        proc.join(60)
        self.assertEqual(proc.exitcode, 0)
        child = queue.get(timeout=5)
        self.assertEqual(child["artifacts"], artifacts)
        self.assertTrue(child["store_forbidden"])


if __name__ == "__main__":
    unittest.main()
