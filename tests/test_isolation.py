"""Checkpoint 0A: the guarded runner isolates tests from the live repo."""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from tests import _isolation


def _sandbox() -> Path:
    raw = os.environ.get(_isolation.ENV_SANDBOX, "")
    if not raw:
        raise AssertionError("run via `python -m tests._isolation`")
    return Path(raw).resolve()


def _inside(path: str | Path, root: Path) -> bool:
    resolved = Path(os.path.realpath(path))
    return resolved == root or root in resolved.parents


def _module_files() -> dict[str, str]:
    import app
    import grain
    import mill
    import mill.config

    return {
        "mill": mill.__file__,
        "grain": grain.__file__,
        "app": app.__file__,
        "root": str(mill.config.ROOT),
    }


def _spawn_child_modules(queue) -> None:
    queue.put(_module_files())


def _spawn_child_open(path: str, queue) -> None:
    try:
        with open(path, encoding="utf-8") as fh:
            fh.read()
    except PermissionError:
        queue.put("blocked")
    except OSError as exc:
        queue.put(f"oserror:{type(exc).__name__}")
    else:
        queue.put("read")


_PROBE = textwrap.dedent(
    """
    import json, multiprocessing, os, shutil, subprocess, sys
    from pathlib import Path

    from tests import _isolation
    from tests.test_isolation import _spawn_child_open

    forbidden = Path(sys.argv[1])
    scratch = Path(sys.argv[2])
    secret = forbidden / "secret.txt"
    results = {"guard": _isolation.GUARD_ACTIVE}

    def attempt(name, fn):
        try:
            fn()
        except PermissionError:
            results[name] = "blocked"
        except OSError as exc:
            results[name] = f"oserror:{type(exc).__name__}"
        else:
            results[name] = "allowed"

    attempt("parent_read", lambda: secret.read_text(encoding="utf-8"))
    attempt("parent_write", lambda: (forbidden / "new.txt").write_text("x"))
    attempt("parent_listdir", lambda: os.listdir(forbidden))
    attempt("parent_remove", lambda: os.remove(secret))
    attempt("parent_copy", lambda: shutil.copyfile(secret, scratch / "copy.txt"))
    attempt("parent_nonexistent", lambda: open(forbidden / "missing.txt"))

    os.chdir(forbidden.parent)
    attempt("relative_read", lambda: open(os.path.join(forbidden.name, "secret.txt")).read())
    attempt(
        "dotdot_read",
        lambda: open(os.path.join(scratch.name, "..", forbidden.name, "secret.txt")).read(),
    )
    os.chdir(scratch)

    attempt("symlink_create", lambda: (scratch / "new_link.txt").symlink_to(secret))
    link = scratch / "link.txt"
    attempt("symlink_file_read", lambda: link.read_text(encoding="utf-8"))
    dir_link = scratch / "link_dir"
    attempt("symlink_dir_read", lambda: (dir_link / "secret.txt").read_text(encoding="utf-8"))

    attempt("allowed_read", lambda: (forbidden / "allowed" / "ok.txt").read_text(encoding="utf-8"))
    attempt("scratch_write", lambda: (scratch / "ok.txt").write_text("ok", encoding="utf-8"))

    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_spawn_child_open, args=(str(secret), queue))
    proc.start()
    proc.join(60)
    results["spawn_child_read"] = queue.get(timeout=5) if proc.exitcode == 0 else f"exit:{proc.exitcode}"

    child = subprocess.run(
        [sys.executable, "-c", "import os; open(os.environ['PROBE_PATH']).read()"],
        capture_output=True,
        text=True,
        env={**os.environ, "PROBE_PATH": str(secret)},
        check=False,
    )
    results["subprocess_child_read"] = (
        "blocked" if child.returncode != 0 and "PermissionError" in child.stderr else "allowed"
    )
    attempt("subprocess_cwd", lambda: subprocess.run(["true"], cwd=forbidden, check=False))
    attempt("subprocess_argv", lambda: subprocess.run(["cat", str(secret)], check=False))
    print(json.dumps(results))
    """
)


class IsolationEnvironmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sandbox = _sandbox()

    def test_guard_is_active(self) -> None:
        self.assertTrue(_isolation.GUARD_ACTIVE)

    def test_os_isolation_survives_without_python_hooks(self) -> None:
        child = subprocess.run(
            [
                sys.executable, "-I", "-S", "-c",
                "import os, socket, sys; "
                "assert 'sitecustomize' not in sys.modules; "
                "assert [name for _, name in socket.if_nameindex()] == ['lo']; "
                "assert os.statvfs(sys.executable).f_flag & os.ST_RDONLY; "
                "assert os.listdir(os.environ['CHECKOUT']) == ['.venv']",
            ],
            env={"CHECKOUT": os.environ[_isolation.ENV_FORBIDDEN].split(os.pathsep)[0]},
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(child.returncode, 0, child.stderr)

    def test_no_fallback_without_os_isolation(self) -> None:
        with patch("shutil.which", return_value=None), self.assertRaises(RuntimeError):
            _isolation.isolated_command(self.sandbox, {}, [])

    def test_tree_copy_excludes_unlisted_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp) / "src", Path(tmp) / "dest"
            src.mkdir()
            for name in ("test_case.py", "private.yaml", "output.jsonl", "notes.txt"):
                (src / name).touch()
            self.assertEqual(_isolation._copy_tree(src, dest), 1)
            self.assertEqual(list(dest.iterdir()), [dest / "test_case.py"])
            (src / "link.py").symlink_to(src / "notes.txt")
            with self.assertRaises(RuntimeError):
                _isolation._copy_tree(src, dest)

    def test_imports_resolve_to_sandbox(self) -> None:
        for name, path in _module_files().items():
            self.assertTrue(_inside(path, self.sandbox), f"{name}: {path}")
        for entry in sys.path:
            if entry:
                self.assertFalse(_isolation.is_forbidden(entry), entry)

    def test_spawned_worker_imports_resolve_to_sandbox(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        queue = ctx.Queue()
        proc = ctx.Process(target=_spawn_child_modules, args=(queue,))
        proc.start()
        proc.join(60)
        self.assertEqual(proc.exitcode, 0)
        for name, path in queue.get(timeout=5).items():
            self.assertTrue(_inside(path, self.sandbox), f"child {name}: {path}")

    def test_config_paths_point_into_sandbox(self) -> None:
        from mill import config, runs

        self.assertEqual(Path(config.ROOT).resolve(), self.sandbox)
        self.assertTrue(_inside(config.default_dotenv_path(), self.sandbox))
        self.assertTrue(_inside(runs.RUNS_DIR, self.sandbox))
        dotenv = config.default_dotenv_path().read_text(encoding="utf-8")
        self.assertEqual(dotenv.strip(), "# synthetic isolation config")

    def test_environment_is_sanitized(self) -> None:
        from mill.config import CONFIG_SPECS

        leaked = sorted(s.env_key for s in CONFIG_SPECS if s.env_key in os.environ)
        self.assertEqual(leaked, [])
        for key in ("HOME", "XDG_CACHE_HOME", "HF_HOME", "TMPDIR"):
            self.assertTrue(_inside(os.environ[key], self.sandbox), key)
        self.assertTrue(_inside(tempfile.gettempdir(), self.sandbox))
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        for key in os.environ:
            self.assertFalse(key.upper().endswith("_PROXY"), key)

    def test_real_repo_paths_are_blocked(self) -> None:
        forbidden = os.environ[_isolation.ENV_FORBIDDEN].split(os.pathsep)
        real_root = Path(forbidden[0])
        self.assertFalse(_inside(real_root, self.sandbox))
        probe = real_root / "__isolation_probe_missing__"
        with self.assertRaises(PermissionError):
            open(probe, encoding="utf-8")
        with self.assertRaises(PermissionError):
            os.listdir(probe)

    def test_remote_network_is_blocked(self) -> None:
        import socket

        with self.assertRaises(PermissionError):
            socket.getaddrinfo("huggingface.co", 443)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(1)
            with self.assertRaises(PermissionError):
                sock.connect(("192.0.2.1", 9))
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            with self.assertRaises(PermissionError):
                sock.sendto(b"test", ("192.0.2.1", 9))

    def test_loopback_network_is_allowed(self) -> None:
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            with socket.create_connection(server.getsockname(), timeout=5):
                pass


class GuardBehaviourTests(unittest.TestCase):
    """Exercise the guard against a synthetic forbidden tree outside the sandbox."""

    def setUp(self) -> None:
        sandbox = _sandbox()
        self.forbidden = Path(
            tempfile.mkdtemp(prefix="mill-isolation-forbidden-", dir=sandbox.parent)
        ).resolve()
        self.addCleanup(shutil.rmtree, self.forbidden, True)
        self.assertFalse(_inside(self.forbidden, sandbox))
        (self.forbidden / "secret.txt").write_text("synthetic secret", encoding="utf-8")
        (self.forbidden / "allowed").mkdir()
        (self.forbidden / "allowed" / "ok.txt").write_text("ok", encoding="utf-8")
        scratch_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(scratch_tmp.cleanup)
        self.scratch = Path(scratch_tmp.name).resolve()
        (self.scratch / "link.txt").symlink_to(self.forbidden / "secret.txt")
        (self.scratch / "link_dir").symlink_to(self.forbidden, target_is_directory=True)

    def _run_probe(self) -> dict[str, object]:
        env = dict(os.environ)
        env[_isolation.ENV_FORBIDDEN] = os.pathsep.join(
            [str(self.forbidden), env[_isolation.ENV_FORBIDDEN]]
        )
        env[_isolation.ENV_ALLOWED] = os.pathsep.join(
            [str(self.forbidden / "allowed"), env.get(_isolation.ENV_ALLOWED, "")]
        )
        proc = subprocess.run(
            [sys.executable, "-c", _PROBE, str(self.forbidden), str(self.scratch)],
            capture_output=True,
            text=True,
            env=env,
            cwd=_sandbox(),
            timeout=180,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_guard_blocks_parent_child_symlink_and_relative_paths(self) -> None:
        results = self._run_probe()
        self.assertIs(results.pop("guard"), True)
        self.assertEqual(results.pop("allowed_read"), "allowed")
        self.assertEqual(results.pop("scratch_write"), "allowed")
        for name, outcome in results.items():
            self.assertEqual(outcome, "blocked", name)
        self.assertEqual(
            (self.forbidden / "secret.txt").read_text(encoding="utf-8"),
            "synthetic secret",
        )
        self.assertFalse((self.forbidden / "new.txt").exists())
        self.assertFalse((self.scratch / "copy.txt").exists())
        self.assertFalse((self.scratch / "new_link.txt").is_symlink())


class RunnerArgumentTests(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in (_isolation.ENV_INNER, _isolation.ENV_SANDBOX)
        }
        return subprocess.run(
            [sys.executable, "-m", "tests._isolation", *args],
            capture_output=True,
            text=True,
            env=env,
            cwd=_sandbox(),
            timeout=120,
            check=False,
        )

    def test_missing_module_fails(self) -> None:
        proc = self._run("test_does_not_exist")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("no such test module", proc.stderr)

    def test_invalid_stem_fails(self) -> None:
        proc = self._run("../etc")
        self.assertEqual(proc.returncode, 2)

    def test_bench_is_reserved(self) -> None:
        proc = self._run("--bench")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("0B", proc.stderr)

    def test_inner_refuses_without_outer(self) -> None:
        proc = self._run("--inner", "test_isolation")
        self.assertEqual(proc.returncode, 2)

    def test_empty_selection_fails(self) -> None:
        sandbox = _sandbox()
        empty = sandbox / "tests" / "test_zz_isolation_empty.py"
        empty.write_text('"""empty"""\n', encoding="utf-8")
        self.addCleanup(empty.unlink)
        for selection in ([empty.stem], ["test_model_cache", empty.stem]):
            proc = subprocess.run(
                _isolation.inner_command(selection),
                capture_output=True,
                text=True,
                env=dict(os.environ),
                cwd=sandbox,
                timeout=120,
                check=False,
            )
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn("no tests", proc.stderr)


if __name__ == "__main__":
    unittest.main()
