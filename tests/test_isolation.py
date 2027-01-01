"""Guarded runner: isolation from the live repo (0A) and the synthetic bench (0B)."""

from __future__ import annotations

import contextlib
import io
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
from unittest.mock import Mock, patch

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

        leaked = sorted(
            s.env_key
            for s in CONFIG_SPECS
            if s.env_key in os.environ and s.env_key != _isolation.ENV_DOCLING_ARTIFACTS
        )
        self.assertEqual(leaked, [])
        artifacts = os.environ.get(_isolation.ENV_DOCLING_ARTIFACTS)
        if artifacts:
            self.assertTrue(_inside(artifacts, self.sandbox), artifacts)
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

    def test_bench_takes_no_other_arguments(self) -> None:
        for args in (("--bench", "test_store"), ("test_store", "--bench"), ("--bench", "--bench")):
            proc = self._run(*args)
            self.assertEqual(proc.returncode, 2, args)
            self.assertIn("--bench takes no other arguments", proc.stderr)

    def test_inner_refuses_without_outer(self) -> None:
        for args in (("--inner", "test_isolation"), ("--inner", "--bench")):
            proc = self._run(*args)
            self.assertEqual(proc.returncode, 2, args)
            self.assertIn("started by the outer runner", proc.stderr)

    def test_bench_command_skips_display_and_models(self) -> None:
        from tests import _test_models as tm

        calls: list[tuple[list[str], dict[str, str]]] = []

        def fake_run(command, *, cwd, env, check):
            calls.append((command, env))
            return subprocess.CompletedProcess(command, 0)

        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        missing_store = Path(scratch.name) / "no-store"
        with (
            patch.dict(os.environ, {"DISPLAY": ":0"}),
            patch.object(tm, "default_store_root", return_value=missing_store),
            patch.object(_isolation, "prepare_models", side_effect=AssertionError("staged")),
            patch.object(_isolation.subprocess, "run", side_effect=fake_run),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(_isolation.outer_main(["--bench"]), 0)
        [(command, env)] = calls
        self.assertEqual(command[-1], "--bench")
        self.assertEqual(command[-len(_isolation.inner_command(["--bench"])):],
                         _isolation.inner_command(["--bench"]))
        self.assertNotIn(_isolation.ENV_DOCLING_ARTIFACTS, env)
        self.assertNotIn("DISPLAY", env)
        self.assertFalse(any(".X11-unix" in arg for arg in command))
        self.assertFalse(missing_store.exists())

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


class BenchLifecycleTests(unittest.TestCase):
    """Checkpoint 0B: the synthetic benchmark is deterministic and self-cleaning."""

    def test_bench_requires_isolation_before_spawn_or_workload(self) -> None:
        from scripts import bench_lifecycle as bench

        root = _sandbox() / "tmp" / "bench-refusal"
        with patch.object(bench.multiprocessing, "get_context") as spawn:
            for entry in (bench.run_bench, bench.run_workload):
                with self.subTest(entry=entry.__name__):
                    with patch.dict(os.environ, {_isolation.ENV_INNER: "0"}):
                        with self.assertRaisesRegex(RuntimeError, "isolated runner"):
                            entry(root, documents=6, cycles=1)
                    with patch.object(_isolation, "GUARD_ACTIVE", False):
                        with self.assertRaisesRegex(RuntimeError, "path guard"):
                            entry(root, documents=6, cycles=1)
                    with self.assertRaisesRegex(RuntimeError, "outside isolated scratch"):
                        entry(_sandbox() / "other", documents=6, cycles=1)
            spawn.assert_not_called()
        self.assertFalse(root.exists())

    def test_query_cycle_rejects_resolution_errors_duplicates_and_drift(self) -> None:
        from scripts import bench_lifecycle as bench

        mill = Mock()
        hit = {"id": "a", "cosine": 0.9}
        mill.retrieve.return_value = [hit]
        mill.resolve.return_value = []
        with self.assertRaisesRegex(RuntimeError, "resolution mismatch"):
            bench._query_cycle(mill, 1, None)
        mill.resolve.return_value = [hit]
        first = bench._query_cycle(mill, 1, None)
        mill.retrieve.return_value = [hit, hit]
        with self.assertRaisesRegex(ValueError, "duplicate retrieval ID"):
            bench._query_cycle(mill, 2, first)
        mill.retrieve.return_value = [{**hit, "cosine": 0.8}]
        with self.assertRaisesRegex(RuntimeError, "unstable retrieval results"):
            bench._query_cycle(mill, 2, first)

    def test_small_bench_is_deterministic(self) -> None:
        from scripts import bench_lifecycle as bench

        root = Path(tempfile.gettempdir()) / "bench-determinism"
        self.addCleanup(shutil.rmtree, root, True)
        first = bench.run_bench(root, documents=6, cycles=2)
        self.assertFalse(root.exists())
        second = bench.run_bench(root, documents=6, cycles=2)
        content, _storage = bench.compare_reports(first, second)
        self.assertEqual(content, [])

        phases = {p["name"]: p for p in first["phases"]}
        self.assertEqual(
            list(phases), ["cold_ingest", "noop_ingest", "one_file_edit", "query_reload"]
        )
        cold, noop, edit, query = (phases[n] for n in phases)
        self.assertEqual(cold["corpus"]["spans"], cold["written"])
        self.assertEqual(cold["embed_texts"], cold["written"])
        self.assertEqual((noop["written"], noop["embed_texts"]), (0, 0))
        self.assertEqual(noop["corpus"], cold["corpus"])
        self.assertGreater(edit["embed_texts"], 0)
        self.assertLess(edit["embed_texts"], cold["embed_texts"])
        self.assertNotEqual(edit["corpus"]["digest"], cold["corpus"]["digest"])
        self.assertTrue(query["stable_across_cycles"])
        self.assertEqual(query["query_embeds"], 2 * len(bench.QUERIES))
        self.assertTrue(any(query["results"].values()))
        for phase in first["phases"]:
            self.assertIn("spans", phase["tables"])
            self.assertGreater(phase["disk"]["apparent_bytes"], 0)
            self.assertGreater(phase["worker_rss"]["current_bytes"], 0)
        self.assertGreater(first["parent_rss"]["end_bytes"], 0)
        self.assertGreater(first["worker_peak_rss_bytes"], 0)
        self.assertIn("available", first["vram"])
        self.assertIn("cold_ingest", bench.summarize(first))

    def test_compare_flags_content_and_ignores_timing(self) -> None:
        from scripts import bench_lifecycle as bench

        phase = {
            "name": "cold_ingest",
            "wall_s": 1.0,
            "written": 3,
            "embed_texts": 3,
            "embed_batches": 1,
            "corpus": {"spans": 3, "manifest": 1, "needles": 0, "digest": "a"},
            "tables": {"corpus": {"version": 2, "versions_retained": 1, "rows": 3,
                                  "fragments": 1, "indices": 1}},
            "disk": {"apparent_bytes": 100, "allocated_bytes": 100, "files": 1},
            "worker_rss": {"current_bytes": 1024, "peak_bytes": 2048, "peak_scope": "phase"},
        }
        query_phase = {
            "name": "query_reload",
            "wall_s": 0.2,
            "cycles": 1,
            "queries_per_cycle": 1,
            "query_embeds": 1,
            "first_cycle_s": 0.2,
            "post_warmup_median_s": None,
            "rss_first_cycle_bytes": 1024,
            "rss_last_cycle_bytes": 1024,
            "results": {"q": [["a", "vector", 0.9, False]]},
            "stable_across_cycles": True,
            "corpus": {"spans": 3, "manifest": 1, "needles": 0, "digest": "a"},
            "tables": {"corpus": {"version": 2, "versions_retained": 1, "rows": 3,
                                  "fragments": 1, "indices": 1}},
            "disk": {"apparent_bytes": 100, "allocated_bytes": 100, "files": 1},
            "worker_rss": {"current_bytes": 1024, "peak_bytes": 2048, "peak_scope": "phase"},
        }
        report = {
            "schema": 1,
            "fixture": {"documents": 1, "bytes": 10, "queries": ["q"], "embedding": "toy"},
            "worker_import_s": 0.1,
            "total_wall_s": 1.3,
            "parent_rss": {"start_bytes": 1024, "end_bytes": 1024, "peak_bytes": 1024},
            "worker_peak_rss_bytes": 2048,
            "vram": {"available": False, "reason": "none"},
            "phases": [phase, query_phase],
        }
        summary = bench.summarize(report)
        self.assertIn("median=n/a", summary)

        slower = json.loads(json.dumps(report))
        slower["phases"][0]["wall_s"] = 9.0
        self.assertEqual(bench.compare_reports(report, slower), ([], []))
        rebatched = json.loads(json.dumps(report))
        rebatched["phases"][0]["embed_batches"] = 3
        self.assertEqual(
            bench.compare_reports(report, rebatched),
            (["phases.cold_ingest.embed_batches: 1 != 3"], []),
        )
        changed = json.loads(json.dumps(report))
        changed["phases"][0]["corpus"]["digest"] = "b"
        changed["phases"][0]["tables"]["corpus"]["version"] = 3
        content, storage = bench.compare_reports(report, changed)
        self.assertEqual(content, ["phases.cold_ingest.corpus.digest: 'a' != 'b'"])
        self.assertEqual(storage, ["cold_ingest.corpus.version: 2 != 3"])

        with tempfile.TemporaryDirectory() as tmp:
            p1, p2, p3 = (Path(tmp) / n for n in ("a.json", "b.json", "c.json"))
            p1.write_text(json.dumps(report), encoding="utf-8")
            p2.write_text(json.dumps(slower), encoding="utf-8")
            p3.write_text(json.dumps(changed), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(bench.main(["--compare", str(p1), str(p2)]), 0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(bench.main(["--compare", str(p1), str(p3)]), 1)
            self.assertIn("CONTENT DIFFERS", buf.getvalue())

            for field, value, reason in (
                ("stable_across_cycles", False, "unstable"),
                ("results", {"q": [["a", "vector", 0.9, False], ["a", "needle", None, True]]},
                 "duplicate retrieval ID"),
            ):
                with self.subTest(reason=reason):
                    invalid = json.loads(json.dumps(report))
                    invalid["phases"][1][field] = value
                    p3.write_text(json.dumps(invalid), encoding="utf-8")
                    with contextlib.redirect_stdout(io.StringIO()) as output:
                        self.assertEqual(bench.main(["--compare", str(p3), str(p3)]), 1)
                    self.assertIn(reason, output.getvalue())

    def test_result_groups_checks_scores_sizes_ids_and_needles(self) -> None:
        from scripts.bench_lifecycle import result_groups

        base = [
            ["a", "vector", 0.9, False], ["b", "vector", 0.8, False],
            ["c", "lexical", 5.0, False], ["d", "lexical", 5.0, False],
            ["e", "lexical", 4.0, True],
            ["n", "needle", None, True],
        ]
        # Equal-score ties can swap, but a needle upgrade must not duplicate a hit.
        equivalent = [
            ["a", "vector", 0.9, False], ["b", "vector", 0.8, False],
            ["d", "lexical", 5.0, False], ["c", "lexical", 5.0, False],
            ["e", "lexical", 4.0, True], ["n", "needle", None, True],
        ]
        self.assertEqual(result_groups(base), result_groups(equivalent))
        duplicate = [*base[:4], ["e", "lexical", 4.0, False], base[5], ["e", "needle", None, True]]
        with self.assertRaisesRegex(ValueError, "duplicate retrieval ID"):
            result_groups(duplicate)
        swapped_member = [list(h) for h in base]
        swapped_member[2][0] = "x"
        swapped_last = [list(h) for h in base]
        swapped_last[4][0] = "x"
        rescored = [list(h) for h in base]
        rescored[4][2] = 3.9
        dropped_lexical = [base[0], base[1], base[2], base[4], base[5]]
        fewer_vectors = [base[0], *base[2:]]
        swapped_vectors = [base[1], base[0], *base[2:]]
        lost_needle = base[:-1]
        for variant in (
            swapped_member, swapped_last, rescored, dropped_lexical,
            fewer_vectors, swapped_vectors, lost_needle,
        ):
            self.assertNotEqual(result_groups(base), result_groups(variant))

    def test_bench_refuses_existing_root(self) -> None:
        from scripts import bench_lifecycle as bench

        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            bench.run_bench(Path(tmp), documents=6, cycles=1)

    def test_bench_reports_hard_worker_crash(self) -> None:
        from scripts import bench_lifecycle as bench

        class _FakeConn:
            def poll(self, _timeout):
                return True

            def recv(self):
                raise EOFError

            def close(self):
                pass

        class _FakeProcess:
            pid = 12345
            exitcode = -9
            closed = False

            def start(self):
                pass

            def join(self, _timeout=None):
                pass

            def is_alive(self):
                return False

            def close(self):
                self.closed = True

        proc = _FakeProcess()

        class _FakeCtx:
            def Pipe(self, duplex=False):
                return _FakeConn(), _FakeConn()

            def Process(self, **_kw):
                return proc

        root = Path(tempfile.gettempdir()) / "bench-crash-test"
        with (
            patch.object(bench.multiprocessing, "get_context", return_value=_FakeCtx()),
            self.assertRaises(RuntimeError) as ctx,
        ):
            bench.run_bench(root, documents=6, cycles=1)
        self.assertIn("-9", str(ctx.exception))
        self.assertTrue(proc.closed)


if __name__ == "__main__":
    unittest.main()
