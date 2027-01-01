"""Isolate reader deadlines and third-party reader code from the caller process.

The worker is a fresh interpreter started with an allowlisted environment, so
credentials in the parent's environment never reach reader code or anything
it launches.
"""

from __future__ import annotations

import atexit
import json
import os
import pickle
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from mill.config import Settings

from grain.procenv import apply_offline_env, child_env
from grain.readers import DocumentReader, MillDocument, builtin_reader_id, get_reader
from grain.readers.codec import document_from_dict, document_to_dict
from grain.readers.optional import (
    READER_KNOB_KEYS,
    offline,
    overlay_reader_knobs,
    worker_reader_knobs,
)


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
        close_reader_workers(str(root))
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
    "fd = int(sys.argv[2])\n"
    "with open(work + '/boot.json', encoding='utf-8') as f:\n"
    "    boot = json.load(f)\n"
    "sys.path[:] = boot['sys_path']\n"
    "from grain.readers.timed import _restore_main, _worker_loop\n"
    "_restore_main(boot['main_path'])\n"
    "_worker_loop(work, fd)\n"
)

# Recycle a persistent isolated worker once its resident set crosses this cap.
READER_WORKER_RSS_BYTES = 2 * 1024 * 1024 * 1024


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


def _reader_payload(reader: DocumentReader) -> object:
    return builtin_reader_id(reader) or reader


def _main_path_for(reader: DocumentReader) -> str | None:
    if builtin_reader_id(reader) is not None:
        return None
    pickler = _RequestPickler(_NullWriter())
    pickler.dump(reader)
    if not pickler.uses_main:
        return None
    main_path = getattr(sys.modules.get("__main__"), "__file__", None)
    if not main_path:
        raise RuntimeError(
            f"{reader.id} is defined in an interactive session; "
            "define it in a module or script to read it in a worker"
        )
    return main_path


class _NullWriter:
    def write(self, data: bytes) -> int:
        return len(data)


def _write_boot(work: Path, main_path: str | None) -> None:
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


def _deadline(timeout_s: float) -> float | None:
    if timeout_s <= 0:
        return None
    return time.monotonic() + timeout_s


def _arm_timeout(sock: socket.socket, deadline: float | None) -> None:
    if deadline is None:
        sock.settimeout(None)
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ReaderTimeout("reader worker exceeded its deadline")
    sock.settimeout(remaining)


def _send_msg(
    sock: socket.socket, payload: object, deadline: float | None = None
) -> None:
    blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    _arm_timeout(sock, deadline)
    try:
        sock.sendall(len(blob).to_bytes(4, "big") + blob)
    except socket.timeout as exc:
        raise ReaderTimeout("reader worker exceeded its deadline") from exc


def _recv_exact(
    sock: socket.socket, size: int, deadline: float | None = None
) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        _arm_timeout(sock, deadline)
        try:
            chunk = sock.recv(size - len(buf))
        except socket.timeout as exc:
            raise ReaderTimeout("reader worker exceeded its deadline") from exc
        if not chunk:
            raise EOFError("reader worker closed the socket")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket, deadline: float | None = None) -> object:
    size = int.from_bytes(_recv_exact(sock, 4, deadline), "big")
    if size <= 0 or size > 512 * 1024 * 1024:
        raise RuntimeError("reader worker sent an invalid message")
    return pickle.loads(_recv_exact(sock, size, deadline))


def _worker_loop(work: str, fd: int) -> None:
    directory = Path(work)
    # Keep reader-created temporary directories inside the parent's cleanup
    # scope even if the worker has to be killed rather than unwound.
    tempfile.tempdir = str(directory)
    sock = socket.socket(fileno=fd)
    loaded: dict[str, DocumentReader] = {}
    try:
        while True:
            request = _recv_msg(sock)
            if not isinstance(request, dict) or request.get("op") == "stop":
                break
            try:
                reader = request["reader"]
                if isinstance(reader, str):
                    instance = loaded.get(reader) or get_reader(reader)
                    loaded[reader] = instance
                else:
                    instance = reader
                result = {
                    "document": document_to_dict(instance.read(Path(request["path"])))
                }
            except Exception as exc:
                result = {"error": f"{type(exc).__name__}: {exc}"}
            _reap_descendants()
            _send_msg(sock, result)
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _proc_table() -> list[tuple[int, int, int]]:
    """Return `(pid, ppid, pgid)` for visible processes."""
    rows: list[tuple[int, int, int]] = []
    proc = Path("/proc")
    if proc.is_dir():
        try:
            entries = list(proc.iterdir())
        except OSError:
            entries = []
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text(encoding="utf-8")
                fields = stat.rsplit(")", 1)[1].split()
                rows.append((int(entry.name), int(fields[1]), int(fields[2])))
            except (OSError, IndexError, ValueError):
                continue
        return rows
    try:
        listed = subprocess.check_output(
            ["ps", "-ax", "-o", "pid=,ppid=,pgid="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return rows
    for line in listed.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
        except ValueError:
            continue
    return rows


def _reap_descendants(pid: int | None = None) -> None:
    """Kill leftover reader children without stopping a persistent worker."""
    root = os.getpid() if pid is None else pid
    try:
        root_pgid = os.getpgid(root)
    except ProcessLookupError:
        root_pgid = root
    table = _proc_table()
    by_parent: dict[int, list[int]] = {}
    seen: set[int] = set()
    for child, parent, pgid in table:
        by_parent.setdefault(parent, []).append(child)
        if pgid == root_pgid and child != root:
            seen.add(child)
    stack = list(by_parent.get(root, []))
    walked: set[int] = set()
    while stack:
        child = stack.pop()
        if child == root or child in walked:
            continue
        walked.add(child)
        seen.add(child)
        stack.extend(by_parent.get(child, []))
    for child in seen:
        try:
            os.kill(child, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    for child in seen:
        try:
            os.waitpid(child, os.WNOHANG)
        except ChildProcessError:
            pass


def _rss_bytes(pid: int) -> int:
    status = Path(f"/proc/{pid}/status")
    if status.is_file():
        try:
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return 0
        return 0
    try:
        listed = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return int(listed.strip() or "0") * 1024
    except (OSError, ValueError, subprocess.CalledProcessError):
        return 0


def _stop_worker(process: subprocess.Popen) -> None:
    # start_new_session makes the worker its own process-group leader before
    # exec, so its group never includes the caller.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class _PersistentWorker:
    """One isolated interpreter reused across reads of the same reader."""

    def __init__(
        self,
        reader: DocumentReader,
        *,
        allow: bool,
        pinned: bool,
    ) -> None:
        self.read_lock = threading.Lock()
        self.scratch = str(_SCRATCH_ROOT.get() or "")
        self._owned_root: Path | None = None
        self.work: Path | None = None
        self.sock: socket.socket | None = None
        self.process: subprocess.Popen | None = None
        parent_sock: socket.socket | None = None
        child_sock: socket.socket | None = None
        try:
            root = _SCRATCH_ROOT.get()
            if root is None:
                self._owned_root = Path(tempfile.mkdtemp(prefix="mill-reader-pool-"))
                root = self._owned_root
            else:
                root.mkdir(parents=True, exist_ok=True)
            self.work = Path(
                tempfile.mkdtemp(prefix=f"mill-reader-{os.getpid()}-", dir=str(root))
            )
            try:
                os.chmod(self.work, 0o700)
            except OSError:
                pass
            (self.work / _OWNER_NAME).write_text(str(os.getpid()), encoding="utf-8")
            _write_boot(self.work, _main_path_for(reader))
            parent_sock, child_sock = socket.socketpair()
            child_sock.set_inheritable(True)
            env = child_env("worker", offline=pinned or not allow)
            overlay_reader_knobs(env)
            env["ALLOW_EXTERNAL_CALLS"] = "true" if allow else "false"
            env["TMPDIR"] = str(self.work)
            # A fresh interpreter rather than fork: Tk, Torch, and Lance may already own threads.
            self.process = subprocess.Popen(
                [sys.executable, "-c", _BOOT, str(self.work), str(child_sock.fileno())],
                env=env,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                pass_fds=(child_sock.fileno(),),
            )
            child_sock.close()
            child_sock = None
            self.sock = parent_sock
            parent_sock = None
            self.reader_id = reader.id
        except Exception:
            if child_sock is not None:
                child_sock.close()
            if parent_sock is not None:
                parent_sock.close()
            if self.process is not None:
                _stop_worker(self.process)
                try:
                    self.process.wait(timeout=2)
                except Exception:
                    pass
            if self.work is not None:
                shutil.rmtree(self.work, ignore_errors=True)
            if self._owned_root is not None:
                shutil.rmtree(self._owned_root, ignore_errors=True)
            raise

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def read(self, reader: DocumentReader, path: Path, timeout_s: float) -> MillDocument:
        if not self.alive() or self.sock is None or self.process is None:
            code = None if self.process is None else self.process.returncode
            raise RuntimeError(f"{reader.id} worker exited with code {code}")
        deadline = _deadline(timeout_s)
        try:
            _send_msg(
                self.sock,
                {"reader": _reader_payload(reader), "path": str(path)},
                deadline,
            )
            result = _recv_msg(self.sock, deadline)
        except ReaderTimeout as exc:
            raise ReaderTimeout(f"{reader.id} exceeded {timeout_s:g} s") from exc
        except (EOFError, OSError) as exc:
            code = None
            if self.process is not None:
                try:
                    code = self.process.wait(timeout=0.5)
                except Exception:
                    code = self.process.poll()
            raise RuntimeError(f"{reader.id} worker exited with code {code}") from exc
        if not isinstance(result, dict):
            raise RuntimeError(f"{reader.id} worker returned an invalid result")
        if "error" in result:
            raise RuntimeError(str(result["error"]))
        return document_from_dict(result["document"])

    def close(self) -> None:
        try:
            if self.alive() and self.sock is not None:
                try:
                    _send_msg(self.sock, {"op": "stop"}, _deadline(0.2))
                except (OSError, ReaderTimeout):
                    pass
        finally:
            if self.process is not None:
                _stop_worker(self.process)
                try:
                    self.process.wait(timeout=2)
                except Exception:
                    pass
            if self.sock is not None:
                try:
                    self.sock.close()
                except OSError:
                    pass
            if self.work is not None:
                shutil.rmtree(self.work, ignore_errors=True)
            if self._owned_root is not None:
                shutil.rmtree(self._owned_root, ignore_errors=True)


_POOL_LOCK = threading.Lock()
_POOL: dict[tuple[object, ...], _PersistentWorker] = {}


def _pool_key(
    reader: DocumentReader, allow: bool, pinned: bool
) -> tuple[object, ...]:
    identity: object = builtin_reader_id(reader) or (
        type(reader).__module__,
        type(reader).__qualname__,
    )
    active = worker_reader_knobs()
    knobs = tuple(active[key] for key in READER_KNOB_KEYS)
    return (
        reader.id,
        identity,
        allow,
        pinned,
        str(_SCRATCH_ROOT.get() or ""),
        _main_path_for(reader),
        knobs,
    )


def close_reader_workers(scratch: str | None = None) -> None:
    """Stop persistent isolated reader workers, optionally only for one scratch root."""
    with _POOL_LOCK:
        if scratch is None:
            workers = list(_POOL.values())
            _POOL.clear()
        else:
            keys = [key for key, worker in _POOL.items() if worker.scratch == scratch]
            workers = [_POOL.pop(key) for key in keys]
    for worker in workers:
        worker.close()


atexit.register(close_reader_workers)


def _drop_worker(key: tuple[object, ...], worker: _PersistentWorker) -> None:
    with _POOL_LOCK:
        if _POOL.get(key) is worker:
            _POOL.pop(key, None)
    worker.close()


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
    Face is forced offline for the read. Isolated readers reuse one worker
    until a timeout, crash, reader error, or RSS cap recycles it.
    """
    allow = (not offline()) if allow_external_calls is None else allow_external_calls
    if not runs_in_worker(reader, timeout_s):
        apply_offline_env(allow)
        return reader.read(path)
    pinned = bool(getattr(reader, "component", None))
    key = _pool_key(reader, allow, pinned)
    while True:
        stale = None
        with _POOL_LOCK:
            worker = _POOL.get(key)
            if worker is None or not worker.alive():
                stale = worker
                worker = _PersistentWorker(reader, allow=allow, pinned=pinned)
                _POOL[key] = worker
        if stale is not None:
            stale.close()
        with worker.read_lock:
            with _POOL_LOCK:
                current = _POOL.get(key)
            if current is not worker or not worker.alive():
                continue
            try:
                document = worker.read(reader, path, timeout_s)
            except Exception:
                _drop_worker(key, worker)
                raise
            if (
                worker.process is not None
                and _rss_bytes(worker.process.pid) > READER_WORKER_RSS_BYTES
            ):
                _drop_worker(key, worker)
            return document
