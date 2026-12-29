"""Guarded test runner: copies allowlisted code into a disposable sandbox.

Usage: ``uv run --no-sync python -m tests._isolation [module_stem ...]``
       ``uv run --no-sync python -m tests._isolation --bench``

Bubblewrap isolates native code and child processes on Linux. The stdlib-only
sitecustomize hook adds diagnostics for Python interpreters that load site.
"""

from __future__ import annotations

import ipaddress
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ENV_SANDBOX = "MILL_ISOLATION_SANDBOX"
ENV_FORBIDDEN = "MILL_ISOLATION_FORBIDDEN"
ENV_ALLOWED = "MILL_ISOLATION_ALLOWED"
ENV_INNER = "MILL_ISOLATION_INNER"
ENV_DOCLING_ARTIFACTS = "DOCLING_ARTIFACTS_PATH"

SITE_DIR = ".isolation_site"
MODEL_DIR = "models/docling"
# A fixed path keeps span ids comparable between runs. Bubblewrap gives each
# run a private /tmp, so this never touches the host's /tmp.
BENCH_ROOT = Path("/tmp/mill-bench")
MODEL_TEST_MODULES = frozenset({"test_readers_phase1"})
COPY_TREES = ("src", "tests", "evals", "scripts")
COPY_FILES = (
    "src/grain/packs/language/data/stopwords-iso.json",
    "src/mill/models/pins.json",
    "evals/corrections/step4-source-labels.json",
    "evals/questions.jsonl",
    "evals/seed-title-checks.json",
    "tests/model_pins.json",
    "config/context_windows.yaml",
    "config/thinking_budgets.yaml",
    "config/needles.example.yaml",
    "config/readers.review.example.yaml",
)
PASS_ENV = (
    "LANG",
    "LANGUAGE",
    "LC_ALL",
    "LC_CTYPE",
    "LC_MESSAGES",
    "TERM",
    "TZ",
)

_PATH_ARG_EVENTS: dict[str, tuple[int, ...]] = {
    "open": (0,),
    "os.listdir": (0,),
    "os.scandir": (0,),
    "os.mkdir": (0,),
    "os.remove": (0,),
    "os.rmdir": (0,),
    "os.rename": (0, 1),
    "os.replace": (0, 1),
    "os.link": (0, 1),
    "os.symlink": (0, 1),
    "os.chmod": (0,),
    "os.chown": (0,),
    "os.chdir": (0,),
    "os.truncate": (0,),
    "os.utime": (0,),
    "os.chflags": (0,),
    "os.lchflags": (0,),
    "os.setxattr": (0,),
    "os.removexattr": (0,),
    "os.listxattr": (0,),
    "os.getxattr": (0,),
    "glob.glob": (0,),
    "glob.glob/2": (0, 1),
    "shutil.copyfile": (0, 1),
    "shutil.copymode": (0, 1),
    "shutil.copystat": (0, 1),
    "shutil.copytree": (0, 1),
    "shutil.rmtree": (0,),
    "shutil.move": (0, 1),
    "shutil.make_archive": (0, 2),
    "shutil.unpack_archive": (0, 1),
    "os.exec": (0,),
    "os.posix_spawn": (0,),
    "os.spawn": (1,),
    "os.startfile": (0,),
}

GUARD_ACTIVE = False
_FORBIDDEN: tuple[str, ...] = ()
_ALLOWED: tuple[str, ...] = ()
_LOCAL = threading.local()


def _split_roots(raw: str) -> tuple[str, ...]:
    roots = []
    for part in raw.split(os.pathsep):
        if part.strip():
            roots.append(os.path.realpath(os.path.abspath(part)))
    return tuple(roots)


def _under(path: str, roots: tuple[str, ...]) -> bool:
    return any(path == root or path.startswith(root + os.sep) for root in roots)


def is_forbidden(path: object) -> bool:
    if path is None or isinstance(path, (int, bool)):
        return False
    try:
        text = os.fsdecode(os.fspath(path))  # type: ignore[arg-type]
    except TypeError:
        return False
    if not text or "\x00" in text:
        return False
    resolved = os.path.realpath(text)
    return _under(resolved, _FORBIDDEN) and not _under(resolved, _ALLOWED)


def _check(path: object, event: str) -> None:
    if is_forbidden(path):
        raise PermissionError(f"isolation guard blocked {event}: {path!r}")


def _is_local_host(host: object) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not isinstance(host, str):
        return False
    if host.lower() in ("localhost", "localhost.", ""):
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _check_network(event: str, args: tuple) -> None:
    if event in ("socket.connect", "socket.sendto"):
        sock, address = args[0], args[-1]
        if getattr(sock, "family", None) not in (socket.AF_INET, socket.AF_INET6):
            return
        host = address[0] if isinstance(address, tuple) and address else address
    else:
        host = args[0]
        if host is None:
            return
    if not _is_local_host(host):
        raise PermissionError(f"isolation guard blocked {event}: {host!r}")


def _audit_hook(event: str, args: tuple) -> None:
    if getattr(_LOCAL, "busy", False):
        return
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname"):
        _check_network(event, args)
        return
    if event == "subprocess.Popen":
        targets: list[object] = [args[0], args[2]]
        argv = args[1]
        if isinstance(argv, (list, tuple)):
            targets.extend(argv)
        elif argv is not None:
            targets.append(argv)
    else:
        idxs = _PATH_ARG_EVENTS.get(event)
        if idxs is None:
            return
        targets = [args[i] for i in idxs if i < len(args)]
    _LOCAL.busy = True
    try:
        for target in targets:
            _check(target, event)
    finally:
        _LOCAL.busy = False


def install_guard(forbidden: str, allowed: str = "") -> None:
    """Block filesystem access under ``forbidden`` roots except ``allowed`` ones."""
    global GUARD_ACTIVE, _FORBIDDEN, _ALLOWED
    _FORBIDDEN = _split_roots(forbidden)
    _ALLOWED = _split_roots(allowed)
    if not _FORBIDDEN:
        raise RuntimeError("isolation guard needs at least one forbidden root")
    sys.path[:] = [p for p in sys.path if not (p and is_forbidden(p))]
    if not GUARD_ACTIVE:
        sys.addaudithook(_audit_hook)
    GUARD_ACTIVE = True


def activate_from_env() -> None:
    """Entry point for the sandbox ``sitecustomize``."""
    install_guard(os.environ[ENV_FORBIDDEN], os.environ.get(ENV_ALLOWED, ""))


def _copy_tree(src: Path, dest: Path) -> int:
    if src.is_symlink():
        raise RuntimeError(f"linked source tree: {src.name}")
    copied = 0
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".")
            and d != "__pycache__"
            and not os.path.islink(os.path.join(dirpath, d))
        )
        rel = Path(dirpath).relative_to(src)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if name.startswith(".") or path.suffix != ".py":
                continue
            if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
                raise RuntimeError(f"not a plain source file: {name}")
            target = dest / rel / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            copied += 1
    return copied


def _sitecustomize_source() -> str:
    # site normally prints and ignores startup exceptions.
    return (
        "try:\n"
        "    from tests._isolation import activate_from_env\n"
        "    activate_from_env()\n"
        "except Exception as exc:\n"
        "    raise SystemExit('isolation guard unavailable') from exc\n"
    )


def build_sandbox(real_root: Path, sandbox: Path) -> None:
    for tree in COPY_TREES:
        src = real_root / tree
        if not src.is_dir():
            raise RuntimeError(f"missing allowlisted tree: {tree}")
        if _copy_tree(src, sandbox / tree) == 0:
            raise RuntimeError(f"allowlisted tree copied no files: {tree}")
    for rel in COPY_FILES:
        src = real_root / rel
        if src.resolve() != src or not src.is_file() or src.stat().st_nlink != 1:
            raise RuntimeError(f"missing allowlisted file: {rel}")
        target = sandbox / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    for name in ("home", "cache", "config_home", "data_home", "tmp"):
        (sandbox / name).mkdir()
    (sandbox / ".env").write_text("# synthetic isolation config\n", encoding="utf-8")
    site = sandbox / SITE_DIR
    site.mkdir()
    (site / "sitecustomize.py").write_text(_sitecustomize_source(), encoding="utf-8")


def sandbox_env(sandbox: Path, real_root: Path, model_store: Path) -> dict[str, str]:
    env = {key: os.environ[key] for key in PASS_ENV if key in os.environ}
    cache = sandbox / "cache"
    real_home = Path(os.path.expanduser("~")).resolve()
    forbidden = [str(real_root), str(real_home / ".cache"), str(model_store)]
    env.update(
        {
            ENV_SANDBOX: str(sandbox),
            ENV_FORBIDDEN: os.pathsep.join(forbidden),
            ENV_ALLOWED: str(real_root / ".venv"),
            ENV_INNER: "1",
            "PATH": os.pathsep.join([str(Path(sys.executable).parent), "/usr/bin", "/bin"]),
            "HOME": str(sandbox / "home"),
            "XDG_CACHE_HOME": str(cache),
            "XDG_CONFIG_HOME": str(sandbox / "config_home"),
            "XDG_DATA_HOME": str(sandbox / "data_home"),
            "HF_HOME": str(cache / "huggingface"),
            "HF_HUB_CACHE": str(cache / "huggingface" / "hub"),
            "TORCH_HOME": str(cache / "torch"),
            "MPLCONFIGDIR": str(cache / "matplotlib"),
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "DO_NOT_TRACK": "1",
            "TMPDIR": str(sandbox / "tmp"),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join(
                [str(sandbox / SITE_DIR), str(sandbox), str(sandbox / "src")]
            ),
        }
    )
    return env


def _usage_error(message: str) -> int:
    print(f"tests._isolation: {message}", file=sys.stderr)
    return 2


def _validate_stems(stems: list[str], tests_dir: Path) -> str | None:
    for stem in stems:
        if not stem or not stem.replace("_", "a").isalnum():
            return f"invalid test module stem: {stem!r}"
        if not (tests_dir / f"{stem}.py").is_file():
            return f"no such test module: tests/{stem}.py"
    return None


def inner_command(stems: list[str]) -> list[str]:
    """Run the inner runner from the module object ``sitecustomize`` armed."""
    code = (
        "import sys\n"
        "from tests._isolation import main\n"
        "sys.exit(main(['--inner', *sys.argv[1:]]))\n"
    )
    return [sys.executable, "-c", code, *stems]


def isolated_command(
    sandbox: Path, env: dict[str, str], stems: list[str], *, bench: bool = False
) -> list[str]:
    """Expose the workspace and runtime, not the host home, checkout or network."""
    bwrap = shutil.which("bwrap", path=os.defpath)
    if sys.platform != "linux" or not bwrap:
        raise RuntimeError("guarded tests require Linux with Bubblewrap and user namespaces")
    args = [
        bwrap, "--unshare-all", "--die-with-parent", "--new-session",
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
        "--ro-bind", "/usr", "/usr",
        "--bind", str(sandbox), str(sandbox), "--chdir", str(sandbox),
    ]
    for path in ("/bin", "/lib", "/lib64"):
        if os.path.islink(path):
            args.extend(["--symlink", os.readlink(path), path])
        elif os.path.isdir(path):
            args.extend(["--ro-bind", path, path])
    for path in ("/etc/passwd", "/etc/group", "/etc/fonts", "/etc/ld.so.cache"):
        args.extend(["--ro-bind-try", path, path])

    # uv's venv executable may point through a minor-version alias.
    for prefix in {Path(sys.prefix), Path(sys.base_prefix)}:
        if not prefix.is_relative_to("/usr"):
            if prefix == Path("/") or prefix.is_symlink():
                raise RuntimeError("expected an ordinary Python installation prefix")
            args.extend(["--ro-bind", str(prefix), str(prefix)])
    alias = Path(sys._base_executable).parent.parent
    if alias.is_symlink() and not alias.is_relative_to("/usr"):
        args.extend(["--symlink", str(alias.resolve()), str(alias)])

    # Only the Tk tests need a local display. Never forward a remote DISPLAY.
    display = os.environ.get("DISPLAY")
    if display and not bench and (not stems or "test_compare_view" in stems):
        match = re.fullmatch(r":(\d+)(?:\.\d+)?", display)
        if not match:
            raise RuntimeError("Tk tests require a local X display")
        sock = f"/tmp/.X11-unix/X{match[1]}"
        args.extend(["--ro-bind", sock, sock])
        env["DISPLAY"] = display
    artifacts = env.get(ENV_DOCLING_ARTIFACTS)
    if artifacts:
        args.extend(["--ro-bind", artifacts, artifacts])
    return [*args, "--", *inner_command(["--bench"] if bench else stems)]


def needs_models(stems: list[str], docling_installed: bool) -> bool:
    """Docling-enabled full runs and selections with the Docling test need models."""
    if not docling_installed:
        return False
    return not stems or bool(MODEL_TEST_MODULES.intersection(stems))


def prepare_models(store: Path, sandbox: Path, pins: Path) -> dict[str, str]:
    """Stage verified pinned models into the sandbox; raise ``ModelError`` if unusable."""
    from tests import _test_models as tm

    problem = tm.check_tesseract()
    if problem:
        raise tm.ModelError(problem)
    manifest = tm.load_manifest(pins)
    dest = sandbox / MODEL_DIR
    tm.stage_set(store, manifest, dest)
    print(f"test model set {tm.manifest_digest(manifest)}", file=sys.stderr, flush=True)
    return {ENV_DOCLING_ARTIFACTS: str(dest)}


def outer_main(argv: list[str]) -> int:
    import importlib.util

    bench = "--bench" in argv
    if bench and argv != ["--bench"]:
        return _usage_error("--bench takes no other arguments")
    flags = [a for a in argv if a.startswith("-") and a != "--bench"]
    if flags:
        return _usage_error(f"unknown option(s): {' '.join(flags)}")
    stems = [] if bench else argv
    real_root = Path(__file__).resolve().parents[1]
    err = _validate_stems(stems, real_root / "tests")
    if err:
        return _usage_error(err)
    from tests import _test_models as tm

    model_store = tm.default_store_root()
    stage = not bench and needs_models(stems, importlib.util.find_spec("docling") is not None)
    # /tmp is often tmpfs. Keep the disposable workspace on the home filesystem
    # for Docling so copy-on-write snapshots can share the model data blocks.
    parent = tm.user_home() if stage else Path("/tmp")
    try:
        if parent.resolve().is_relative_to(real_root):
            raise RuntimeError("sandbox must live outside the repo")
        with tempfile.TemporaryDirectory(prefix="mill-isolation-", dir=parent) as tmp:
            sandbox = Path(tmp).resolve()
            build_sandbox(real_root, sandbox)
            env = sandbox_env(sandbox, real_root, model_store)
            if stage:
                try:
                    env.update(prepare_models(model_store, sandbox, sandbox / "tests/model_pins.json"))
                except (tm.ModelError, OSError) as exc:
                    print(
                        f"tests._isolation: test model prerequisite failed: {exc}\n{tm.SETUP_HINT}",
                        file=sys.stderr,
                    )
                    return 4
            command = isolated_command(sandbox, env, stems, bench=bench)
            print(f"isolation sandbox: {sandbox}", file=sys.stderr, flush=True)
            return subprocess.run(command, cwd=sandbox, env=env, check=False).returncode
    except (OSError, RuntimeError) as exc:
        print(f"tests._isolation: isolation not established: {exc}", file=sys.stderr)
        return 3


def _verify_isolation(sandbox: Path) -> str | None:
    import importlib.metadata
    import importlib.util

    if not GUARD_ACTIVE:
        return "path guard not installed by sitecustomize"
    if [name for _, name in socket.if_nameindex()] != ["lo"]:
        return "expected an isolated loopback-only network namespace"
    if Path.cwd().resolve() != sandbox:
        return f"cwd is not the sandbox: {Path.cwd()}"
    if ENV_DOCLING_ARTIFACTS in os.environ:
        from tests import _test_models as tm

        if Path(os.environ[ENV_DOCLING_ARTIFACTS]) != sandbox / MODEL_DIR:
            return "expected sandbox-local Docling artifacts"
        expected = tm.load_manifest()["docling_version"]
        if importlib.metadata.version("docling") != expected:
            return f"Docling version differs from reviewed model pins ({expected})"
    for name in ("mill", "grain", "app", "tests", "evals", "scripts"):
        spec = importlib.util.find_spec(name)
        origin = (spec.origin if spec else None) or ""
        locations = list(spec.submodule_search_locations or []) if spec else []
        paths = [p for p in [origin, *locations] if p and p != "namespace"]
        if not paths:
            return f"cannot locate package {name}"
        for path in paths:
            if not _under(os.path.realpath(path), (str(sandbox),)):
                return f"package {name} resolves outside the sandbox: {path}"
    return None


def require_bench_isolation(root: Path) -> None:
    """Recheck the sandbox in both the benchmark parent and the spawned worker."""
    raw = os.environ.get(ENV_SANDBOX)
    if not raw or os.environ.get(ENV_INNER) != "1":
        raise RuntimeError("benchmark requires the isolated runner")
    sandbox = Path(raw).resolve()
    problem = _verify_isolation(sandbox)
    if problem:
        raise RuntimeError(f"benchmark isolation not established: {problem}")
    if not os.statvfs(sys.executable).f_flag & os.ST_RDONLY:
        raise RuntimeError("benchmark requires a read-only Python runtime")
    # Unit tests use a child of the sandbox's TMPDIR. Never allow cleanup of
    # arbitrary caller-supplied paths, even inside the namespace.
    if root != BENCH_ROOT and root.parent != sandbox / "tmp":
        raise RuntimeError("benchmark root outside isolated scratch")
    if root.resolve() != root:
        raise RuntimeError("benchmark root must not contain links or traversal")


def inner_bench() -> int:
    """Print the JSON report on stdout and a summary on stderr."""
    import json

    from scripts import bench_lifecycle

    report = bench_lifecycle.run_bench(BENCH_ROOT)
    print(bench_lifecycle.summarize(report), file=sys.stderr, flush=True)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


def inner_main(argv: list[str]) -> int:
    import unittest

    raw_sandbox = os.environ.get(ENV_SANDBOX, "")
    if not raw_sandbox or os.environ.get(ENV_INNER) != "1":
        return _usage_error("--inner must be started by the outer runner")
    sandbox = Path(raw_sandbox).resolve()
    problem = _verify_isolation(sandbox)
    if problem:
        print(f"tests._isolation: isolation not established: {problem}", file=sys.stderr)
        return 3
    if "--bench" in argv:
        if argv != ["--bench"]:
            return _usage_error("--bench takes no other arguments")
        return inner_bench()
    tests_dir = sandbox / "tests"
    err = _validate_stems(argv, tests_dir)
    if err:
        return _usage_error(err)
    loader = unittest.TestLoader()
    if argv:
        suite = unittest.TestSuite()
        for stem in argv:
            selected = loader.loadTestsFromName(f"tests.{stem}")
            if not selected.countTestCases():
                print(f"tests._isolation: {stem} contains no tests", file=sys.stderr)
                return 1
            suite.addTests(selected)
    else:
        suite = loader.discover(str(tests_dir), top_level_dir=str(sandbox))
    if suite.countTestCases() == 0:
        print("tests._isolation: selection contains no tests", file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--inner"]:
        return inner_main(args[1:])
    return outer_main(args)


if __name__ == "__main__":
    sys.exit(main())
