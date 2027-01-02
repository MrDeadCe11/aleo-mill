"""Polling-first corpus monitor.

Periodic stat scans are the source of truth. Optional inotify hints run only
on confirmed local filesystems. Settled changes are coalesced into
`ChangeBatch`es and applied through `Mill.ingest_changes`.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import signal
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from grain.changes import (
    ChangeBatch,
    ChangeOp,
    _scan_root,
    batch_from_reconciliation,
    plan_reconciliation,
)
from grain.store.corpus import (
    CorpusError,
    chmod_owner_only,
    corpus_dir,
    open_corpus_store,
    parse_source_key,
    recorded_root_rows,
    resolve_corpus_id,
    root_identity,
)
from grain.store.manifest import MANIFEST_STATUS_DUPLICATE, MANIFEST_STATUS_OK
from mill.config import NETWORK_FILESYSTEMS, Settings, filesystem_type

WATCH_STATUS_NAME = "watch_status.json"
WATCH_STATUS_SCHEMA = 1
_BACKOFF_MAX_S = 60.0
_FLUSH_BACKOFF_MAX_S = 5.0
_ERROR_BACKOFF_MAX_S = 60.0
_STAGING_PREFIXES = (".ingest-", ".previous-", ".tmp", ".import-")
_INOTIFY_EVENT = struct.Struct("iIII")
_IN_MODIFY = 0x00000002
_IN_ATTRIB = 0x00000004
_IN_CLOSE_WRITE = 0x00000008
_IN_MOVED_FROM = 0x00000040
_IN_MOVED_TO = 0x00000080
_IN_CREATE = 0x00000100
_IN_DELETE = 0x00000200
_IN_DELETE_SELF = 0x00000400
_IN_MOVE_SELF = 0x00000800
_IN_Q_OVERFLOW = 0x00004000
_IN_ISDIR = 0x40000000
_IN_MASK = (
    _IN_MODIFY
    | _IN_ATTRIB
    | _IN_CLOSE_WRITE
    | _IN_MOVED_FROM
    | _IN_MOVED_TO
    | _IN_CREATE
    | _IN_DELETE
    | _IN_DELETE_SELF
    | _IN_MOVE_SELF
)
_LIVE_STATUSES = frozenset({MANIFEST_STATUS_OK, MANIFEST_STATUS_DUPLICATE})


def watch_status_path(settings: Settings, corpus_id: str | None = None) -> Path:
    bound = corpus_id or resolve_corpus_id(settings)
    return corpus_dir(settings.lance_dir, bound) / WATCH_STATUS_NAME


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _is_local_filesystem(path: Path) -> bool:
    kind = filesystem_type(path).lower()
    if not kind:
        return False
    return kind not in NETWORK_FILESYSTEMS and not kind.startswith("nfs")


def _is_staging_name(name: str) -> bool:
    return name.startswith(_STAGING_PREFIXES) or name.endswith((".part", ".tmp"))


def snapshot_root(root: Path) -> tuple[dict[str, tuple[int, float]], str]:
    """Return `{rel: (size, mtime)}` for a verified root, or uncertainty."""
    rels, uncertainty = _scan_root(root)
    if uncertainty:
        return {}, uncertainty
    stats: dict[str, tuple[int, float]] = {}
    for rel in rels:
        name = Path(rel).name
        if _is_staging_name(name):
            continue
        path = Path(root) / rel
        try:
            info = path.stat()
        except OSError:
            return {}, "partial_scan"
        stats[rel] = (int(info.st_size), float(info.st_mtime))
    return stats, ""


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


def read_watch_status(settings: Settings) -> dict[str, object]:
    """Read the last monitor snapshot. Missing or invalid files return idle."""
    idle = {
        "schema_version": WATCH_STATUS_SCHEMA,
        "running": False,
        "pid": 0,
        "updated_utc": "",
        "queued_ops": 0,
        "roots": {},
    }
    try:
        corpus_id = resolve_corpus_id(settings)
    except Exception:
        return idle
    path = watch_status_path(settings, corpus_id)
    if path.is_symlink() or not path.is_file():
        return idle
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return idle
    if not isinstance(payload, dict):
        return idle
    if int(payload.get("schema_version") or 0) != WATCH_STATUS_SCHEMA:
        return idle
    roots = payload.get("roots")
    if not isinstance(roots, dict):
        roots = {}
    clean_roots: dict[str, dict[str, object]] = {}
    for root_id, row in roots.items():
        if not isinstance(row, dict):
            continue
        clean_roots[str(root_id)] = {
            "status": str(row.get("status") or ""),
            "uncertainty": str(row.get("uncertainty") or ""),
            "backoff_s": float(row.get("backoff_s") or 0.0),
        }
    pid = int(payload.get("pid") or 0)
    running = bool(payload.get("running")) and _pid_alive(pid)
    return {
        "schema_version": WATCH_STATUS_SCHEMA,
        "running": running,
        "pid": pid if running else 0,
        "updated_utc": str(payload.get("updated_utc") or ""),
        "queued_ops": int(payload.get("queued_ops") or 0),
        "roots": clean_roots,
    }


def _previously_populated(store, root_id: str) -> bool:
    prefix = f"{root_id}:"
    return any(
        str(row["source_key"]).startswith(prefix) for row in store.list_document_index()
    )


def _check_root_mount(root_id: str, root: Path, store) -> str:
    """Return 7A uncertainty for a bound root, or '' when the mount looks live."""
    recorded = store.recorded_root_identity(root_id)
    current = root_identity(root)
    if recorded is not None and current is not None and current != recorded:
        return "changed_identity"
    if recorded is not None and current is None:
        return "missing_mount"
    recorded_row = recorded_root_rows(store._con).get(root_id) or {}
    sentinel = str(recorded_row.get("mount_sentinel") or "")
    if sentinel and not Path(sentinel).exists():
        return "missing_mount"
    try:
        if not root.exists() or not root.is_dir():
            return "missing_mount"
        with os.scandir(root) as entries:
            empty = next(entries, None) is None
    except PermissionError:
        return "permission_error"
    except OSError:
        return "missing_mount"
    if empty and _previously_populated(store, root_id) and os.path.ismount(root):
        return "empty_mount"
    return ""


def probe_root_health(settings: Settings) -> dict[str, dict[str, str]]:
    """Live per-root health without document names or file contents."""
    try:
        store = open_corpus_store(settings, require_roots=False)
    except Exception:
        return {}
    try:
        health: dict[str, dict[str, str]] = {}
        for root_id, root in store._roots.items():
            uncertainty = _check_root_mount(str(root_id), Path(root), store)
            health[str(root_id)] = {
                "status": "unavailable" if uncertainty else "ok",
                "uncertainty": uncertainty,
            }
        return health
    finally:
        store.close()


def format_monitor_status(settings: Settings) -> str:
    """Human-readable monitor and root health. No document content."""
    snapshot = read_watch_status(settings)
    live = probe_root_health(settings)
    running = "running" if snapshot.get("running") else "idle"
    parts = [f"watch: {running}"]
    queued = int(snapshot.get("queued_ops") or 0)
    if queued:
        parts.append(f"queued {queued}")
    roots = dict(snapshot.get("roots") or {})
    for root_id, row in live.items():
        merged = dict(roots.get(root_id) or {})
        merged.update(row)
        roots[root_id] = merged
    for root_id in sorted(roots):
        row = roots[root_id] if isinstance(roots[root_id], dict) else {}
        status = str(row.get("status") or "unknown")
        uncertainty = str(row.get("uncertainty") or "")
        label = f"{root_id} {status}"
        if uncertainty:
            label = f"{label} ({uncertainty})"
        parts.append(label)
    return " · ".join(parts)


def _write_status(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    body = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp, flags, 0o600)
    try:
        os.write(fd, body)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    chmod_owner_only(path)


class _InotifyHints:
    """Optional Linux inotify wakeups. Polling remains the source of truth."""

    def __init__(self) -> None:
        self._fd = -1
        self._watches: dict[int, tuple[str, Path]] = {}
        self._roots: dict[str, Path] = {}
        self._libc = None

    def available(self) -> bool:
        return self._fd >= 0

    def start(self, roots: dict[str, Path]) -> None:
        if os.name != "posix":
            return
        local = {
            root_id: Path(path)
            for root_id, path in roots.items()
            if _is_local_filesystem(Path(path))
        }
        if not local:
            return
        try:
            libc_name = ctypes.util.find_library("c")
            if not libc_name:
                return
            libc = ctypes.CDLL(libc_name, use_errno=True)
            init1 = libc.inotify_init1
            init1.argtypes = [ctypes.c_int]
            init1.restype = ctypes.c_int
            flags = getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
            fd = int(init1(flags))
            if fd < 0:
                return
            self._libc = libc
            self._fd = fd
            self.sync_roots(local)
        except Exception:
            self.close()

    def sync_roots(self, roots: dict[str, Path]) -> None:
        if self._fd < 0:
            return
        local = {
            str(root_id): Path(path)
            for root_id, path in roots.items()
            if _is_local_filesystem(Path(path))
        }
        stale = [wd for wd, (root_id, _path) in self._watches.items() if root_id not in local]
        for wd in stale:
            self._watches.pop(wd, None)
        self._roots = local
        for root_id, path in local.items():
            self._watch_tree(root_id, path)

    def _watch_tree(self, root_id: str, root: Path) -> None:
        if self._fd < 0 or self._libc is None:
            return
        add = self._libc.inotify_add_watch
        add.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        add.restype = ctypes.c_int
        try:
            resolved = root.resolve(strict=True)
        except OSError:
            return
        for directory, subdirs, _names in os.walk(resolved):
            current = Path(directory)
            kept: list[str] = []
            for name in subdirs:
                if name.startswith(".") or name.startswith(_STAGING_PREFIXES):
                    continue
                kept.append(name)
            subdirs[:] = kept
            try:
                wd = int(add(self._fd, os.fsencode(current), _IN_MASK))
            except Exception:
                continue
            if wd >= 0:
                self._watches[wd] = (root_id, current)

    def drain(self) -> set[str]:
        if self._fd < 0:
            return set()
        hinted: set[str] = set()
        saw_dir = False
        while True:
            try:
                chunk = os.read(self._fd, 4096)
            except BlockingIOError:
                break
            except OSError:
                break
            if not chunk:
                break
            offset = 0
            while offset + _INOTIFY_EVENT.size <= len(chunk):
                wd, mask, _cookie, length = _INOTIFY_EVENT.unpack_from(chunk, offset)
                offset += _INOTIFY_EVENT.size + int(length)
                if mask & _IN_Q_OVERFLOW:
                    hinted.add("*")
                    continue
                mapped = self._watches.get(int(wd))
                if mapped is None:
                    hinted.add("*")
                    continue
                root_id, _path = mapped
                hinted.add(root_id)
                if mask & _IN_ISDIR and mask & (_IN_CREATE | _IN_MOVED_TO):
                    saw_dir = True
        if saw_dir:
            for root_id, path in self._roots.items():
                self._watch_tree(root_id, path)
        return hinted

    def close(self) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
        self._fd = -1
        self._watches.clear()
        self._roots.clear()
        self._libc = None


@dataclass
class _RootWatch:
    snapshot: dict[str, tuple[int, float]] = field(default_factory=dict)
    pending: dict[str, tuple[int, float, float]] = field(default_factory=dict)
    needs_reconcile: bool = True
    next_poll: float = 0.0
    backoff_s: float = 0.0
    status: str = "ok"
    uncertainty: str = ""
    primed: bool = False


def _op_keys(op: ChangeOp) -> set[str]:
    keys = {op.source_key}
    if op.new_key:
        keys.add(op.new_key)
    return keys


def _op_root(op: ChangeOp) -> str:
    return parse_source_key(op.source_key)[0]


class CorpusWatcher:
    """Single-process poller that submits settled ChangeBatches."""

    def __init__(
        self,
        mill,
        *,
        on_status: Callable[[str], None] | None = None,
        stop: threading.Event | None = None,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self.mill = mill
        self.settings: Settings = mill.settings
        self.on_status = on_status
        self.stop = stop or threading.Event()
        self.clock = clock or time.monotonic
        self.sleeper = sleeper or time.sleep
        self._roots: dict[str, _RootWatch] = {}
        self._queued: list[ChangeOp] = []
        self._queued_at: float | None = None
        self._corpus_id = ""
        self._hints = _InotifyHints()
        self._hinted_roots: set[str] = set()
        self._prev_handlers: dict[int, object] = {}
        self._flush_retry_at = 0.0
        self._flush_backoff_s = 0.0
        self._once = False

    def run(self, *, once: bool = False) -> None:
        self._once = once
        self._install_signals()
        try:
            self._boot()
            deadline = None
            if once:
                settle = float(self.settings.watch_settle_s or 0.0)
                wait = float(self.settings.watch_batch_max_wait_s or 0.0)
                poll = float(self.settings.watch_poll_interval_s or 5.0)
                deadline = self.clock() + settle + wait + poll + 1.0
            while not self.stop.is_set():
                idle = self.cycle(force_flush=once)
                if once and idle:
                    break
                if once and deadline is not None and self.clock() >= deadline:
                    self.cycle(force_flush=True)
                    break
                self._sleep_until_next()
        finally:
            self._shutdown()
            self._restore_signals()

    def cycle(self, *, force_flush: bool = False) -> bool:
        """Poll due roots, settle, and maybe flush. Return True when idle."""
        now = self.clock()
        hinted = self._hints.drain() | self._hinted_roots
        self._hinted_roots = set()
        store = open_corpus_store(self.settings, require_roots=False)
        try:
            self._corpus_id = store.corpus_id
            bound = dict(store._roots)
            self._drop_removed_roots(bound)
            self._hints.sync_roots(bound)
            for root_id, root in bound.items():
                state = self._roots.setdefault(root_id, _RootWatch())
                hinted_root = "*" in hinted or root_id in hinted
                due = now >= state.next_poll
                if state.status != "ok":
                    if due:
                        self._poll_root(root_id, Path(root), state, now, store)
                    continue
                if due or hinted_root:
                    self._poll_root(root_id, Path(root), state, now, store)
                if state.status == "ok":
                    self._recheck_pending(root_id, Path(root), state, now)
            self._collect_settled(bound, now, store)
        finally:
            store.close()
        flushed = self._maybe_flush(now, force=force_flush or self._once)
        self._publish(running=True)
        return self._idle(flushed)

    def _idle(self, flushed: bool) -> bool:
        healthy_pending = False
        healthy_reconcile = False
        for state in self._roots.values():
            if state.status != "ok":
                continue
            if state.pending:
                healthy_pending = True
            if state.needs_reconcile:
                healthy_reconcile = True
        healthy_queued = any(
            self._root_healthy(_op_root(op)) for op in self._queued
        )
        if self._once:
            return (
                not healthy_pending
                and not healthy_reconcile
                and not healthy_queued
                and not flushed
            )
        backing_off = any(state.backoff_s > 0 for state in self._roots.values())
        return (
            not healthy_pending
            and not healthy_reconcile
            and not self._queued
            and not backing_off
            and not flushed
        )

    def _root_healthy(self, root_id: str) -> bool:
        state = self._roots.get(root_id)
        return state is not None and state.status == "ok"

    def _boot(self) -> None:
        store = open_corpus_store(self.settings, require_roots=False)
        try:
            self._corpus_id = store.corpus_id
            roots = dict(store._roots)
        finally:
            store.close()
        self._hints.start(roots)
        self._publish(running=True)

    def _drop_removed_roots(self, bound: dict[str, Path]) -> None:
        for root_id in [key for key in self._roots if key not in bound]:
            self._roots.pop(root_id, None)
            self._drop_root_ops(root_id)

    def _drop_root_ops(self, root_id: str) -> None:
        self._queued = [op for op in self._queued if _op_root(op) != root_id]
        if not self._queued:
            self._queued_at = None

    def _mark_unavailable(
        self, root_id: str, state: _RootWatch, uncertainty: str, now: float
    ) -> None:
        poll = float(self.settings.watch_poll_interval_s or 5.0)
        state.status = "unavailable"
        state.uncertainty = uncertainty
        state.backoff_s = (
            poll if state.backoff_s <= 0 else min(state.backoff_s * 2.0, _BACKOFF_MAX_S)
        )
        state.next_poll = now + state.backoff_s
        state.needs_reconcile = False
        state.pending.clear()
        self._drop_root_ops(root_id)
        self._note(f"root {root_id} unavailable: {uncertainty}")

    def _seed_snapshot(self, root_id: str, stats: dict[str, tuple[int, float]], store) -> dict[str, tuple[int, float]]:
        seeded: dict[str, tuple[int, float]] = {}
        prefix = f"{root_id}:"
        for row in store.list_document_index():
            key = str(row["source_key"])
            if not key.startswith(prefix) or str(row["status"]) not in _LIVE_STATUSES:
                continue
            try:
                rel = parse_source_key(key)[1]
            except CorpusError:
                continue
            current = stats.get(rel)
            if current is None:
                continue
            stored = store.document_row(key)
            if stored is None:
                continue
            recorded = (int(stored.get("size") or 0), float(stored.get("mtime") or 0.0))
            if recorded == current:
                seeded[rel] = current
        return seeded

    def _poll_root(
        self, root_id: str, root: Path, state: _RootWatch, now: float, store
    ) -> None:
        poll = float(self.settings.watch_poll_interval_s or 5.0)
        settle = float(self.settings.watch_settle_s or 0.0)
        uncertainty = _check_root_mount(root_id, root, store)
        stats: dict[str, tuple[int, float]] = {}
        if not uncertainty:
            stats, uncertainty = snapshot_root(root)
        if not uncertainty and not stats and _previously_populated(store, root_id):
            if os.path.ismount(root):
                uncertainty = "empty_mount"
        if uncertainty:
            self._mark_unavailable(root_id, state, uncertainty, now)
            return
        state.status = "ok"
        state.uncertainty = ""
        state.backoff_s = 0.0
        state.next_poll = now + poll
        if not state.primed:
            state.snapshot = self._seed_snapshot(root_id, stats, store)
            state.primed = True
            state.needs_reconcile = True
        known = set(state.snapshot) | set(state.pending)
        for rel in list(known):
            if rel not in stats:
                state.snapshot.pop(rel, None)
                state.pending.pop(rel, None)
                state.needs_reconcile = True
        for rel, current in stats.items():
            pending = state.pending.get(rel)
            settled = state.snapshot.get(rel)
            if pending is not None:
                if (pending[0], pending[1]) != current:
                    state.pending[rel] = (current[0], current[1], now)
                continue
            if settled == current:
                continue
            if settle <= 0:
                state.snapshot[rel] = current
                state.needs_reconcile = True
            else:
                state.pending[rel] = (current[0], current[1], now)

    def _recheck_pending(
        self, root_id: str, root: Path, state: _RootWatch, now: float
    ) -> None:
        settle = float(self.settings.watch_settle_s or 0.0)
        if settle <= 0 or not state.pending:
            return
        for rel, (size, mtime, stable_since) in list(state.pending.items()):
            if now < stable_since + settle:
                continue
            path = Path(root) / rel
            try:
                info = path.stat()
            except FileNotFoundError:
                state.pending.pop(rel, None)
                if rel in state.snapshot:
                    state.snapshot.pop(rel, None)
                    state.needs_reconcile = True
                continue
            except OSError:
                self._mark_unavailable(root_id, state, "partial_scan", now)
                return
            current = (int(info.st_size), float(info.st_mtime))
            if current != (size, mtime):
                state.pending[rel] = (current[0], current[1], now)
                continue
            state.snapshot[rel] = current
            state.pending.pop(rel, None)
            state.needs_reconcile = True

    def _collect_settled(self, bound: dict[str, Path], now: float, store) -> None:
        for root_id, state in self._roots.items():
            if root_id not in bound or not state.needs_reconcile or state.status != "ok":
                continue
            plan = plan_reconciliation(self.settings, root_id=root_id, store=store)
            if plan.uncertainty:
                self._mark_unavailable(root_id, state, plan.uncertainty, now)
                continue
            if plan.mass_delete_paused:
                self._note(f"prune paused for {root_id}: too many deletions")
            planned = batch_from_reconciliation(self.settings, store, plan)
            pending_keys = {f"{root_id}:{rel}" for rel in state.pending}
            ops = tuple(
                op
                for op in planned.ops
                if not (_op_keys(op) & pending_keys)
            )
            if ops:
                self._enqueue(ops, now)
            state.needs_reconcile = False

    def _enqueue(self, ops: tuple[ChangeOp, ...], now: float) -> None:
        incoming_keys: set[str] = set()
        for op in ops:
            incoming_keys |= _op_keys(op)
        if incoming_keys:
            self._queued = [
                old for old in self._queued if not (_op_keys(old) & incoming_keys)
            ]
        seen = {(op.kind, op.source_key, op.new_key) for op in self._queued}
        for op in ops:
            key = (op.kind, op.source_key, op.new_key)
            if key in seen:
                continue
            self._queued.append(op)
            seen.add(key)
        if self._queued and self._queued_at is None:
            self._queued_at = now

    def _healthy_queued(self) -> list[ChangeOp]:
        return [op for op in self._queued if self._root_healthy(_op_root(op))]

    def _defer_flush(self, now: float, *, busy: bool) -> None:
        poll = float(self.settings.watch_poll_interval_s or 5.0)
        if busy:
            base = max(min(poll * 0.25, 0.5), 0.1)
            self._flush_backoff_s = (
                base
                if self._flush_backoff_s <= 0
                else min(self._flush_backoff_s * 2.0, _FLUSH_BACKOFF_MAX_S)
            )
        else:
            self._flush_backoff_s = (
                max(poll, 0.1)
                if self._flush_backoff_s <= 0
                else min(self._flush_backoff_s * 2.0, _ERROR_BACKOFF_MAX_S)
            )
        self._flush_retry_at = now + self._flush_backoff_s

    def _maybe_flush(self, now: float, *, force: bool) -> bool:
        if now < self._flush_retry_at:
            return False
        healthy = self._healthy_queued()
        if not healthy:
            return False
        max_ops = int(self.settings.watch_batch_max_ops or 1)
        max_wait = float(self.settings.watch_batch_max_wait_s or 0.0)
        waited = (
            0.0
            if self._queued_at is None
            else max(0.0, now - self._queued_at)
        )
        if not force and len(healthy) < max_ops and waited < max_wait:
            return False
        batch_ops = tuple(healthy[:max_ops])
        batch = ChangeBatch(
            corpus_id=self._corpus_id, root_id="*", ops=batch_ops
        )
        try:
            self.mill.ingest_changes(batch, reconcile=True)
        except CorpusError as exc:
            message = str(exc)
            if message == "corpus writer is busy":
                self._note("writer busy; retrying")
                self._defer_flush(now, busy=True)
                return False
            if "unavailable" in message:
                self._note("watch ingest deferred")
                self._flush_retry_at = now + max(
                    min(float(self.settings.watch_poll_interval_s or 5.0) * 0.25, 0.5),
                    0.1,
                )
                return False
            self._note("watch ingest failed")
            self._defer_flush(now, busy=False)
            return False
        except Exception:
            self._note("watch ingest failed")
            self._defer_flush(now, busy=False)
            return False
        flushed_ids = {(op.kind, op.source_key, op.new_key) for op in batch_ops}
        self._queued = [
            op
            for op in self._queued
            if (op.kind, op.source_key, op.new_key) not in flushed_ids
        ]
        self._queued_at = now if self._queued else None
        self._flush_backoff_s = 0.0
        self._flush_retry_at = 0.0
        return True

    def _sleep_until_next(self) -> None:
        poll = float(self.settings.watch_poll_interval_s or 5.0)
        settle = float(self.settings.watch_settle_s or 0.0)
        now = self.clock()
        wake = now + poll
        for state in self._roots.values():
            if state.next_poll:
                wake = min(wake, state.next_poll)
            for _size, _mtime, stable_since in state.pending.values():
                wake = min(wake, stable_since + settle)
        if self._flush_retry_at > now:
            wake = min(wake, self._flush_retry_at)
        elif self._queued_at is not None and self._healthy_queued():
            wait = float(self.settings.watch_batch_max_wait_s or 0.0)
            wake = min(wake, self._queued_at + wait)
        timeout = max(0.0, wake - now)
        if timeout <= 0:
            return
        end = now + timeout
        while not self.stop.is_set() and self.clock() < end:
            hinted = self._hints.drain()
            if hinted:
                self._hinted_roots |= hinted
                return
            remaining = end - self.clock()
            self.sleeper(min(0.2, max(remaining, 0.0)))

    def _publish(self, *, running: bool) -> None:
        if not self._corpus_id:
            return
        payload = {
            "schema_version": WATCH_STATUS_SCHEMA,
            "running": running,
            "pid": os.getpid() if running else 0,
            "updated_utc": _utc_now(),
            "queued_ops": len(self._queued),
            "roots": {
                root_id: {
                    "status": state.status,
                    "uncertainty": state.uncertainty,
                    "backoff_s": state.backoff_s,
                }
                for root_id, state in sorted(self._roots.items())
            },
        }
        try:
            _write_status(watch_status_path(self.settings, self._corpus_id), payload)
        except OSError:
            pass

    def _shutdown(self) -> None:
        if self._queued and not self.stop.is_set():
            try:
                self._maybe_flush(self.clock(), force=True)
            except Exception:
                pass
        self._hints.close()
        self._publish(running=False)

    def _note(self, message: str) -> None:
        if self.on_status is not None:
            self.on_status(message)

    def _install_signals(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return

        def _handle(signum, _frame) -> None:
            self.stop.set()

        for signum in (signal.SIGINT, signal.SIGTERM):
            try:
                self._prev_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, _handle)
            except (ValueError, OSError):
                pass

    def _restore_signals(self) -> None:
        for signum, handler in self._prev_handlers.items():
            try:
                signal.signal(signum, handler)
            except (ValueError, OSError):
                pass
        self._prev_handlers.clear()
