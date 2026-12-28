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
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from grain.procenv import apply_offline_env, child_env
from grain.readers import DocumentReader, MillDocument, builtin_reader_id, get_reader
from grain.readers.codec import document_from_dict, document_to_dict
from grain.readers.optional import offline


class ReaderTimeout(TimeoutError):
    """Reader exceeded its configured deadline."""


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
    with tempfile.TemporaryDirectory(prefix="mill-reader-") as directory:
        work = Path(directory)
        _write_request(work, reader, path)
        # Readers with pinned models never need the network, so they start offline too.
        pinned = bool(getattr(reader, "component", None))
        env = child_env("worker", offline=pinned or not allow)
        env["ALLOW_EXTERNAL_CALLS"] = "true" if allow else "false"
        env["TMPDIR"] = directory
        # A fresh interpreter rather than fork: Tk, Torch, and Lance may already own threads.
        worker = subprocess.Popen(
            [sys.executable, "-c", _BOOT, directory],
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
