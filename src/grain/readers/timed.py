"""Isolate reader deadlines and third-party reader code from the caller process.

The worker is a fresh interpreter started with an allowlisted environment, so
credentials in the parent's environment never reach reader code or anything
it launches.
"""

from __future__ import annotations

import json
import os
import pickle
import select
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from mill.config import Settings

from grain.procenv import apply_offline_env, child_env
from grain.readers import DocumentReader, MillDocument, builtin_reader_id, get_reader
from grain.readers.codec import document_from_dict, document_to_dict
from grain.readers.optional import offline


class ReaderTimeout(TimeoutError):
    """Reader exceeded its configured deadline."""


_SCRATCH_ROOT: ContextVar[Path | None] = ContextVar("mill_scratch_root", default=None)
_OWNER_NAME = "owner.pid"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _scratch_owner_pid(child: Path) -> int:
    owner = child / _OWNER_NAME
    try:
        pid = int(owner.read_text(encoding="utf-8").strip() or "0")
        if pid:
            return pid
    except (OSError, ValueError):
        pass
    # Directory names are `{prefix}{pid}-{random}` so a sweep before owner.pid
    # is written still sees a live owner.
    name = child.name
    for prefix in ("mill-reader-", "mill-mineru-", "mill-ocr-"):
        if not name.startswith(prefix):
            continue
        rest = name[len(prefix) :]
        digits = rest.split("-", 1)[0]
        if digits.isdigit():
            return int(digits)
    return 0


def sweep_abandoned_scratch(root: Path) -> int:
    """Remove scratch dirs whose owner process is gone. Leave live workers alone."""
    if not root.is_dir():
        return 0
    removed = 0
    for child in list(root.iterdir()):
        if not child.is_dir():
            continue
        pid = _scratch_owner_pid(child)
        if pid and _pid_alive(pid):
            continue
        shutil.rmtree(child, ignore_errors=True)
        removed += 1
    return removed


def bind_corpus_scratch(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(root, 0o700)
    except OSError:
        pass
    return _SCRATCH_ROOT.set(root)


@contextmanager
def corpus_scratch(settings: Settings) -> Iterator[Path]:
    from grain.store.corpus import corpus_tmp_dir, ensure_corpus, ensure_corpus_dir

    corpus_id = ensure_corpus(settings)
    root = ensure_corpus_dir(corpus_tmp_dir(Path(settings.lance_dir), corpus_id))
    sweep_abandoned_scratch(root)
    token = bind_corpus_scratch(root)
    try:
        yield root
    finally:
        _SCRATCH_ROOT.reset(token)


@contextmanager
def scratch_directory(prefix: str) -> Iterator[Path]:
    root = _SCRATCH_ROOT.get()
    if root is None:
        with tempfile.TemporaryDirectory(prefix=prefix) as directory:
            yield Path(directory)
        return
    root.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(root, 0o700)
    except OSError:
        pass
    work = Path(tempfile.mkdtemp(prefix=f"{prefix}{os.getpid()}-", dir=str(root)))
    try:
        os.chmod(work, 0o700)
    except OSError:
        pass
    (work / _OWNER_NAME).write_text(str(os.getpid()), encoding="utf-8")
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


# Restore the parent's import path, and its __main__ when the request references
# it, before anything is unpickled, as multiprocessing spawn does.
_BOOT = (
    "import json, sys\n"
    "work = sys.argv[1]\n"
    "with open(work + '/boot.json', encoding='utf-8') as f:\n"
    "    boot = json.load(f)\n"
    "sys.path[:] = boot['sys_path']\n"
    "from grain.readers.timed import _restore_main, _worker_main\n"
    "_restore_main(boot['main_path'])\n"
    "_worker_main(work)\n"
)


def runs_in_worker(reader: DocumentReader, timeout_s: float) -> bool:
    """True when `reader` reads in a separate worker: it has a deadline or is `isolated`."""
    return timeout_s > 0 or bool(getattr(reader, "isolated", False))


class _RequestPickler(pickle.Pickler):
    """Notes whether anything pickled lives in `__main__` (a reader class or its functions)."""

    def __init__(self, file) -> None:
        super().__init__(file)
        self.uses_main = False

    def persistent_id(self, obj: object) -> None:
        if not self.uses_main:
            try:
                self.uses_main = getattr(obj, "__module__", None) == "__main__"
            except Exception:
                pass
        return None


def _write_request(work: Path, reader: DocumentReader, path: Path) -> None:
    with (work / "request.pickle").open("wb") as file:
        pickler = _RequestPickler(file)
        pickler.dump({"reader": builtin_reader_id(reader) or reader, "path": str(path)})
    main_path = None
    if pickler.uses_main:
        main_path = getattr(sys.modules.get("__main__"), "__file__", None)
        if not main_path:
            raise RuntimeError(
                f"{reader.id} is defined in an interactive session; "
                "define it in a module or script to read it in a worker"
            )
    boot = {"sys_path": sys.path, "main_path": main_path}
    (work / "boot.json").write_text(json.dumps(boot), encoding="utf-8")


def _restore_main(main_path: str | None) -> None:
    if not main_path:
        return
    import runpy
    import types

    namespace = runpy.run_path(main_path, run_name="__mp_main__")
    module = types.ModuleType("__mp_main__")
    module.__dict__.update(namespace)
    sys.modules["__main__"] = sys.modules["__mp_main__"] = module


def _worker_main(work: str) -> None:
    directory = Path(work)
    # Keep reader-created temporary directories inside the parent's cleanup
    # scope even if the worker has to be killed rather than unwound.
    tempfile.tempdir = str(directory)
    try:
        with (directory / "request.pickle").open("rb") as file:
            request = pickle.load(file)
        reader = request["reader"]
        instance = get_reader(reader) if isinstance(reader, str) else reader
        result = {"document": document_to_dict(instance.read(Path(request["path"])))}
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    with (directory / "result.json").open("w", encoding="utf-8") as file:
        json.dump(result, file)


def _wait_exit(process: subprocess.Popen, timeout_s: float | None) -> bool:
    """Wait for `process` to exit without reaping it.

    An unreaped worker keeps its PID, and so its process-group ID, reserved
    until the group has been killed.
    """
    try:
        fd = os.pidfd_open(process.pid)
    except (AttributeError, OSError):
        try:
            process.wait(timeout_s)
        except subprocess.TimeoutExpired:
            return False
        return True
    try:
        ready, _, _ = select.select([fd], [], [], timeout_s)
    finally:
        os.close(fd)
    return bool(ready)


def _stop_worker(process: subprocess.Popen) -> None:
    # start_new_session makes the worker its own process-group leader before
    # exec, so its group never includes the caller.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def read_with_timeout(
    reader: DocumentReader,
    path: Path,
    timeout_s: float,
    *,
    allow_external_calls: bool | None = None,
) -> MillDocument:
    """Read `path`, in a killable worker when `runs_in_worker` says so.

    `timeout_s <= 0` means no deadline. `allow_external_calls` is the caller's
    setting; None falls back to the shell and `.env` value. When off, Hugging
    Face is forced offline for the read.
    """
    allow = (not offline()) if allow_external_calls is None else allow_external_calls
    if not runs_in_worker(reader, timeout_s):
        apply_offline_env(allow)
        return reader.read(path)
    with scratch_directory("mill-reader-") as work:
        _write_request(work, reader, path)
        # Readers with pinned models never need the network, so they start offline too.
        pinned = bool(getattr(reader, "component", None))
        env = child_env("worker", offline=pinned or not allow)
        env["ALLOW_EXTERNAL_CALLS"] = "true" if allow else "false"
        env["TMPDIR"] = str(work)
        # A fresh interpreter rather than fork: Tk, Torch, and Lance may already own threads.
        worker = subprocess.Popen(
            [sys.executable, "-c", _BOOT, str(work)],
            env=env,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            exited = _wait_exit(worker, timeout_s if timeout_s > 0 else None)
        finally:
            # Also reaps anything the reader left running after it returned or failed.
            _stop_worker(worker)
            worker.wait()
        if not exited:
            raise ReaderTimeout(f"{reader.id} exceeded {timeout_s:g} s")
        if worker.returncode != 0:
            raise RuntimeError(f"{reader.id} worker exited with code {worker.returncode}")
        with (work / "result.json").open(encoding="utf-8") as file:
            result = json.load(file)
        if "error" in result:
            raise RuntimeError(result["error"])
        return document_from_dict(result["document"])
