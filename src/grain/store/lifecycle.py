"""Span generation layout, rebuild preflight, fsync, and retired cleanup."""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

REBUILD_BATCH_SIZE = 2048
REBUILD_SIZE_FACTOR = 1.2
DEFAULT_REBUILD_HEADROOM_BYTES = 64 * 1024 * 1024
DEFAULT_CLEANUP_GRACE_MIN = 10
_GEN_DIR_RE = re.compile(r"^spans_g([1-9][0-9]*)$")
_PRIVATE_DIR = 0o700
RETIREMENT_LOG = "retired_versions.json"


class RebuildError(RuntimeError):
    """Rebuild cannot stage or publish a new span generation."""


def generations_dir(corpus_root: Path) -> Path:
    return Path(corpus_root) / "generations"


def generation_root(corpus_root: Path, gen: int) -> Path:
    return generations_dir(corpus_root) / f"spans_g{int(gen)}"


def spans_generation_dir(corpus_root: Path, gen: int) -> Path:
    return generation_root(corpus_root, gen) / "lance"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, _PRIVATE_DIR)
    return path


def ensure_generation(corpus_root: Path, gen: int) -> Path:
    """Create `generations/spans_g<N>/lance` with owner-only modes."""
    ensure_dir(generations_dir(corpus_root))
    ensure_dir(generation_root(corpus_root, gen))
    return ensure_dir(spans_generation_dir(corpus_root, gen))


def list_generations(corpus_root: Path) -> list[int]:
    root = generations_dir(corpus_root)
    if not root.is_dir() or root.is_symlink():
        return []
    found: list[int] = []
    for child in root.iterdir():
        if child.is_symlink() or not child.is_dir():
            continue
        match = _GEN_DIR_RE.fullmatch(child.name)
        if match:
            found.append(int(match.group(1)))
    return sorted(found)


def tree_size(path: Path) -> int:
    """Return the byte size of regular files under `path`. Skip symlinks."""
    root = Path(path)
    if root.is_symlink() or not root.exists():
        return 0
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [
            name for name in dirnames if not (Path(dirpath) / name).is_symlink()
        ]
        for name in filenames:
            child = Path(dirpath) / name
            if child.is_symlink():
                continue
            try:
                total += child.stat().st_size
            except OSError:
                continue
    return total


def disk_preflight(
    corpus_root: Path,
    current_gen: int,
    *,
    headroom_bytes: int = DEFAULT_REBUILD_HEADROOM_BYTES,
) -> None:
    """Require 1.2× the live generation plus headroom before staging a rebuild."""
    live = generation_root(corpus_root, current_gen)
    needed = int(tree_size(live) * REBUILD_SIZE_FACTOR) + max(0, int(headroom_bytes))
    usage = shutil.disk_usage(corpus_root)
    if int(usage.free) < needed:
        raise RebuildError("insufficient disk space for rebuild")


def is_disk_full(error: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OSError) and current.errno in {errno.ENOSPC, errno.EDQUOT}:
            return True
        text = str(current).lower()
        if "no space left" in text or "disk quota exceeded" in text or "enospc" in text:
            return True
        current = current.__cause__ or current.__context__
    return False


def _sync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_tree(path: Path) -> None:
    """Fsync every file under `path` and each directory that contains them."""

    def fail(error: OSError) -> None:
        raise error

    root = Path(path)
    directories: list[Path] = []
    for directory, _children, files in root.walk(on_error=fail):
        directories.append(directory)
        for name in files:
            target = directory / name
            if target.is_symlink():
                raise OSError(f"refusing to fsync symlink {target}")
            _sync_path(target)
    for directory in reversed(directories):
        _sync_path(directory)
    parent = root.parent
    if parent.exists() and not parent.is_symlink():
        _sync_path(parent)


def mark_retired(corpus_root: Path, gen: int) -> None:
    """Start the cleanup grace clock when a generation stops being live."""
    start_retirement_clock(corpus_root, gen)


def start_retirement_clock(corpus_root: Path, gen: int) -> None:
    """Stamp `gen` with the current time; grace is measured from this stamp."""
    root = generation_root(corpus_root, gen)
    if root.is_dir() and not root.is_symlink():
        now = time.time()
        os.utime(root, (now, now), follow_symlinks=False)


def _generation_age_s(corpus_root: Path, gen: int) -> float:
    root = generation_root(corpus_root, gen)
    try:
        return max(0.0, time.time() - root.stat().st_mtime)
    except OSError:
        return 0.0


def sweep_generations(
    corpus_root: Path,
    active_gen: int,
    *,
    grace_min: int = DEFAULT_CLEANUP_GRACE_MIN,
    immediate: bool = False,
) -> list[int]:
    """Delete abandoned future generations and expired retired generations."""
    removed: list[int] = []
    grace_s = 0.0 if immediate else max(0, int(grace_min)) * 60
    active = int(active_gen)
    for gen in list_generations(corpus_root):
        if gen == active:
            continue
        abandoned = gen > active
        expired = gen < active and (immediate or _generation_age_s(corpus_root, gen) >= grace_s)
        if not abandoned and not expired:
            continue
        target = generation_root(corpus_root, gen)
        if target.is_symlink():
            continue
        shutil.rmtree(target)
        removed.append(gen)
    return removed


def drop_generation(corpus_root: Path, gen: int) -> None:
    target = generation_root(corpus_root, gen)
    if target.exists() and not target.is_symlink():
        shutil.rmtree(target)


# Each entry `(below, at)` says every Lance version < `below` stopped being
# live no later than epoch second `at`. Entries ascend by `below`.


def read_retirements(gen_root: Path) -> list[tuple[int, float]]:
    """Return recorded retirements. An unreadable log restarts the grace clock."""
    path = Path(gen_root) / RETIREMENT_LOG
    if path.is_symlink():
        raise OSError("retirement log is a symlink")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except ValueError:
        return []
    try:
        entries = [(int(below), float(at)) for below, at in raw["retired"]]
    except (KeyError, TypeError, ValueError):
        return []
    return sorted(entries)


def write_retirements(gen_root: Path, entries: list[tuple[int, float]]) -> None:
    path = Path(gen_root) / RETIREMENT_LOG
    if not entries:
        path.unlink(missing_ok=True)
        return
    fd, tmp_name = tempfile.mkstemp(prefix=".retired.", suffix=".tmp", dir=gen_root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"retired": [[below, at] for below, at in entries]}, handle)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def record_retirement(gen_root: Path, head: int, *, now: float | None = None) -> list[tuple[int, float]]:
    """Start the grace clock for every version older than the published `head`."""
    entries = read_retirements(gen_root)
    if entries and entries[-1][0] >= head:
        return entries
    at = time.time() if now is None else now
    if entries:
        at = max(at, entries[-1][1])
    entries.append((int(head), at))
    write_retirements(gen_root, entries)
    return entries


def retired_at(entries: list[tuple[int, float]], version: int) -> float | None:
    for below, at in entries:
        if version < below:
            return at
    return None
