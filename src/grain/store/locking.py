"""Exclusive corpus writer lock.

One `fcntl.flock` at `corpora/<id>/writer.lock` serializes ingest, rebuild,
needle apply, and maintenance writers. Readers do not take this lock.
"""

from __future__ import annotations

import fcntl
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

WRITER_LOCK_NAME = "writer.lock"
_LOCK_MODE = 0o600

_registry_guard = threading.Lock()
_process_locks: dict[str, threading.Lock] = {}
_process_owners: dict[str, int] = {}


class WriterBusyError(RuntimeError):
    """Another writer already holds this corpus lock."""


def writer_lock_path(corpus_root: Path) -> Path:
    return Path(corpus_root) / WRITER_LOCK_NAME


def _lock_key(corpus_root: Path) -> str:
    return str(Path(corpus_root).resolve())


def _process_lock(key: str) -> threading.Lock:
    with _registry_guard:
        lock = _process_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _process_locks[key] = lock
        return lock


@contextmanager
def corpus_writer_lock(corpus_root: Path, *, wait: bool = False) -> Iterator[None]:
    """Hold the corpus writer lock for the duration of a write.

    Contention raises `WriterBusyError` unless `wait` is true. The in-process
    lock is not reentrant. `flock` covers other processes.
    """
    root = Path(corpus_root)
    path = writer_lock_path(root)
    if path.is_symlink():
        raise WriterBusyError("corpus writer lock is a symlink")
    key = _lock_key(root)
    held = _process_lock(key)
    if not held.acquire(blocking=False):
        if wait and _process_owners.get(key) != threading.get_ident():
            held.acquire()
        else:
            raise WriterBusyError("corpus writer is busy")
    _process_owners[key] = threading.get_ident()
    fd = -1
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, _LOCK_MODE)
        os.chmod(path, _LOCK_MODE)
        flags = fcntl.LOCK_EX if wait else (fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            fcntl.flock(fd, flags)
        except BlockingIOError as exc:
            raise WriterBusyError("corpus writer is busy") from exc
        yield
    finally:
        if fd >= 0:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(fd)
        _process_owners.pop(key, None)
        held.release()
