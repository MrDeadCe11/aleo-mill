"""Isolate optional reader deadlines from caller threads and native code."""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import tempfile
from pathlib import Path

from grain.readers import DocumentReader, MillDocument, builtin_reader_id, get_reader
from grain.readers.codec import document_from_dict, document_to_dict


class ReaderTimeout(TimeoutError):
    """Reader exceeded its configured deadline."""


def _read_worker(reader: str | DocumentReader, path: Path, output: Path) -> None:
    if hasattr(os, "setsid"):
        os.setsid()
    # Keep reader-created temporary directories inside the parent's cleanup
    # scope even if the worker has to be killed rather than unwound.
    tempfile.tempdir = str(output.parent)
    os.environ["TMPDIR"] = str(output.parent)
    try:
        instance = get_reader(reader) if isinstance(reader, str) else reader
        result = {"document": document_to_dict(instance.read(path))}
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    with output.open("w", encoding="utf-8") as file:
        json.dump(result, file)


def _stop_worker(process: multiprocessing.Process) -> None:
    pid = process.pid
    if pid is not None and hasattr(os, "killpg"):
        try:
            # The worker may be killed before setsid() ran. Never signal the
            # caller's process group in that startup race.
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGKILL)
                return
        except ProcessLookupError:
            return
    process.kill()


def read_with_timeout(reader: DocumentReader, path: Path, timeout_s: float) -> MillDocument:
    if timeout_s <= 0:
        return reader.read(path)
    # Spawn rather than fork: Tk, Torch, and Lance may already own threads.
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="mill-reader-") as directory:
        output = Path(directory) / "result.json"
        worker = ctx.Process(
            target=_read_worker,
            args=(builtin_reader_id(reader) or reader, path, output),
        )
        try:
            worker.start()
            worker.join(timeout_s)
            if worker.exitcode is None:
                raise ReaderTimeout(f"{reader.id} exceeded {timeout_s:g} s")
            if worker.exitcode != 0:
                raise RuntimeError(f"{reader.id} worker exited with code {worker.exitcode}")
            with output.open(encoding="utf-8") as file:
                result = json.load(file)
            if "error" in result:
                raise RuntimeError(result["error"])
            return document_from_dict(result["document"])
        finally:
            if worker.pid is not None:
                if worker.exitcode is None:
                    _stop_worker(worker)
                worker.join()
                worker.close()
