"""Per-user model store: verify, publish, prune, export and import pinned sets. Stdlib only.

    ~/.local/share/aleo-mill/models/
      sets/<manifest sha256>/       published sets, never modified
      verified/<manifest sha256>.json  file metadata from the last full hash
      staging/                      work in progress; nothing here is ever loaded
      lock                          serializes install, import and prune
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import pwd
import re
import shutil
import stat
import tarfile
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from mill.models.manifest import (
    ModelError,
    PinnedFile,
    check_keys,
    manifest_digest,
    parse_json,
    pinned_files,
    validate_manifest,
)

CHUNK = 1 << 20
SETS_DIR = "sets"
STAGING_DIR = "staging"
VERIFIED_DIR = "verified"
LOCK_NAME = "lock"
SET_PINS = "pins.json"
BUNDLE_INDEX = "bundle.json"
BUNDLE_SCHEMA = 1
MAX_BUNDLE_INDEX_BYTES = 4 << 20

_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")

Downloader = Callable[[str], Iterable[bytes]]
FileState = dict[str, list[int]]


def user_home() -> Path:
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def default_store_root() -> Path:
    """Fixed per-user store, independent of HOME, XDG and Hugging Face variables."""
    return user_home() / ".local" / "share" / "aleo-mill" / "models"


def set_dir(store_root: Path, manifest: dict) -> Path:
    return store_root / SETS_DIR / manifest_digest(manifest)


@contextmanager
def open_directory(path: Path, *, create: bool = False) -> Iterator[int]:
    """Walk each component without following links, including sets/ and staging/."""
    if not path.is_absolute() or ".." in path.parts:
        raise ModelError(f"expected absolute model path: {path}")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in path.parts[1:]:
            try:
                if create:
                    try:
                        os.mkdir(part, 0o700, dir_fd=fd)
                    except FileExistsError:
                        pass
                child = os.open(part, flags, dir_fd=fd)
            except OSError as exc:
                raise ModelError(f"cannot open plain directory {path}: {exc}") from exc
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


@contextmanager
def open_pinned(root: Path, pinned: PinnedFile) -> Iterator[BinaryIO]:
    path = root / pinned.relpath
    with open_directory(path.parent) as parent:
        try:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        except OSError as exc:
            raise ModelError(f"cannot open model file {path}: {exc}") from exc
    with os.fdopen(fd, "rb") as fh:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ModelError(f"{path}: expected a regular, unlinked file")
        if info.st_size != pinned.size:
            raise ModelError(f"{path}: size {info.st_size} != pinned {pinned.size}")
        yield fh


def _state(fh: BinaryIO) -> list[int]:
    info = os.fstat(fh.fileno())
    return [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino]


def file_state(root: Path, manifest: dict) -> FileState:
    """Cheap identity of every pinned file. Raises if one is missing, linked or resized."""
    state: FileState = {}
    for pinned in pinned_files(manifest):
        with open_pinned(root, pinned) as fh:
            state[str(pinned.relpath)] = _state(fh)
    return state


def verify_files(root: Path, manifest: dict) -> FileState:
    """Hash every pinned file under `root`; return the state that was hashed."""
    state: FileState = {}
    for pinned in pinned_files(manifest):
        with open_pinned(root, pinned) as fh:
            before = _state(fh)
            if hashlib.file_digest(fh, "sha256").hexdigest() != pinned.sha256:
                raise ModelError(f"{pinned.relpath}: sha256 mismatch")
            if _state(fh) != before:
                raise ModelError(f"{pinned.relpath}: changed during verification")
            state[str(pinned.relpath)] = before
    return state


def _reject_unpinned(root: Path, manifest: dict) -> None:
    """A loader may pick up extra config files, so a set holds pinned files only."""
    allowed = {str(pinned.relpath) for pinned in pinned_files(manifest)} | {SET_PINS}
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath)
        links = [name for name in dirnames if (base / name).is_symlink()]
        for name in [*filenames, *links]:
            rel = str((base / name).relative_to(root))
            if rel not in allowed:
                raise ModelError(f"unexpected file in model set: {root / rel}")


def verify_folder(root: Path, manifest: dict) -> FileState:
    """Hash every pinned file under `root` and refuse anything else in it."""
    state = verify_files(root, manifest)
    _reject_unpinned(root, manifest)
    return state


def _record_path(store_root: Path, manifest: dict) -> Path:
    return store_root / VERIFIED_DIR / f"{manifest_digest(manifest)}.json"


def _write_record(store_root: Path, manifest: dict, state: FileState) -> None:
    """Best effort: without a record the next use hashes the set again."""
    path = _record_path(store_root, manifest)
    try:
        with open_directory(path.parent, create=True):
            pass
        fd, tmp = tempfile.mkstemp(prefix=f"{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(state, fh, sort_keys=True)
            os.replace(tmp, path)
        except BaseException:
            os.unlink(tmp)
            raise
    except (OSError, ModelError):
        pass


def _read_record(store_root: Path, manifest: dict) -> object:
    try:
        return json.loads(_record_path(store_root, manifest).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def verify_set(store_root: Path, manifest: dict) -> Path:
    """Hash the whole published set and remember the file metadata that passed."""
    root = set_dir(store_root, validate_manifest(manifest))
    state = verify_folder(root, manifest)
    _write_record(store_root, manifest, state)
    return root


def verified_set(store_root: Path, manifest: dict) -> Path:
    """Published set for `manifest`, hashed only when its files changed since the last hash."""
    root = set_dir(store_root, validate_manifest(manifest))
    state = file_state(root, manifest)
    if _read_record(store_root, manifest) != state:
        return verify_set(store_root, manifest)
    _reject_unpinned(root, manifest)
    return root


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _locked_store(store_root: Path) -> Iterator[None]:
    """Owner-only store directories, held exclusively for a write."""
    for path in (store_root, store_root / SETS_DIR, store_root / STAGING_DIR):
        with open_directory(path, create=True) as fd:
            info = os.fstat(fd)
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ModelError(f"expected owner-only model directory: {path}")
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
    lock = os.open(store_root / LOCK_NAME, flags, 0o600)
    old_umask = os.umask(0o077)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
    finally:
        os.umask(old_umask)
        os.close(lock)


def provision_set(store_root: Path, manifest: dict, download: Downloader) -> tuple[Path, bool]:
    """Download, verify and atomically publish a set. Returns ``(set_dir, reused)``.

    An existing verified set is reused without downloading. An existing set that
    fails verification is never overwritten.
    """
    validate_manifest(manifest)
    final = set_dir(store_root, manifest)
    with _locked_store(store_root):
        if final.exists() or final.is_symlink():
            try:
                return verify_set(store_root, manifest), True
            except ModelError as exc:
                raise ModelError(f"{exc}; delete {final} by hand and install again") from exc
        staging = Path(
            tempfile.mkdtemp(prefix=f"{final.name}.", dir=store_root / STAGING_DIR)
        )
        try:
            for pinned in pinned_files(manifest):
                dest = staging / pinned.relpath
                dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                digest = hashlib.sha256()
                size = 0
                fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as fh:
                    for chunk in download(pinned.url):
                        size += len(chunk)
                        if size > pinned.size:
                            raise ModelError(f"{pinned.url}: larger than pinned size")
                        digest.update(chunk)
                        fh.write(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())
                if size != pinned.size or digest.hexdigest() != pinned.sha256:
                    raise ModelError(f"{pinned.url}: downloaded bytes do not match pin")
            (staging / SET_PINS).write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            state = verify_files(staging, manifest)
            os.rename(staging, final)
            _fsync_dir(final.parent)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        _write_record(store_root, manifest, state)
    return final, False


def published_sets(store_root: Path) -> list[str]:
    """Digests of published sets, whether or not a manifest selects them."""
    try:
        with open_directory(store_root / SETS_DIR) as fd:
            names = os.listdir(fd)
    except ModelError:
        return []
    return sorted(name for name in names if _DIGEST_RE.fullmatch(name))


def prune_sets(store_root: Path, keep: set[str]) -> list[str]:
    """Remove published sets not in `keep`, and leftovers of killed installs."""
    if not store_root.is_dir():
        return []
    with _locked_store(store_root):
        staging = store_root / STAGING_DIR
        removed = [name for name in published_sets(store_root) if name not in keep]
        for name in removed:
            # Unpublish first, so an interrupted prune never leaves a partial set.
            os.rename(
                store_root / SETS_DIR / name,
                Path(tempfile.mkdtemp(prefix="prune.", dir=staging)) / name,
            )
            (store_root / VERIFIED_DIR / f"{name}.json").unlink(missing_ok=True)
        for leftover in staging.iterdir():
            if leftover.is_dir() and not leftover.is_symlink():
                shutil.rmtree(leftover)
            else:
                leftover.unlink()
    return removed


def export_bundle(store_root: Path, manifests: Iterable[dict], out: Path) -> Path:
    """Write verified sets with their manifests to one uncompressed tar file."""
    selected = {manifest_digest(m): m for m in manifests}
    if not selected:
        raise ModelError("nothing to export")
    out = out.absolute()
    if out.exists() or out.is_symlink():
        raise ModelError(f"{out} already exists")
    roots = {digest: verify_set(store_root, m) for digest, m in selected.items()}
    index = json.dumps({"schema": BUNDLE_SCHEMA, "sets": selected}, indent=2, sort_keys=True)
    # Never replaces a file. Created in place because removable media may lack hard links.
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as raw:
            with tarfile.open(fileobj=raw, mode="w") as tar:
                data = index.encode("utf-8")
                tar.addfile(_member(BUNDLE_INDEX, len(data)), io.BytesIO(data))
                for digest, manifest in selected.items():
                    for pinned in pinned_files(manifest):
                        with open_pinned(roots[digest], pinned) as fh:
                            tar.addfile(_member(f"{digest}/{pinned.relpath}", pinned.size), fh)
            raw.flush()
            os.fsync(raw.fileno())
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    return out


def _member(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = size
    info.mode = 0o600
    return info


def import_bundle(
    store_root: Path, bundle: Path, selected: Mapping[str, dict]
) -> list[tuple[str, Path, bool]]:
    """Publish a bundle's sets. Returns ``(digest, set_dir, reused)`` for each.

    `selected` maps the digests this installation's pins select to their manifests.
    A bundle cannot introduce its own pins: any other set is refused. Nothing is
    extracted by name; bytes go through the same checks as a download.
    """
    try:
        with tarfile.open(bundle, mode="r:") as tar:
            members: dict[str, tarfile.TarInfo] = {}
            for info in tar:
                if not info.isreg() or info.name in members:
                    raise ModelError(f"unexpected bundle entry: {info.name!r}")
                members[info.name] = info
            index = members.get(BUNDLE_INDEX)
            if index is None or index.size > MAX_BUNDLE_INDEX_BYTES:
                raise ModelError("not a model bundle: missing or oversized index")
            top = check_keys(
                parse_json(tar.extractfile(index).read()), {"schema", "sets"}, "bundle"
            )
            if type(top["schema"]) is not int or top["schema"] != BUNDLE_SCHEMA:
                raise ModelError(f"unsupported model bundle schema {top['schema']!r}")
            if not isinstance(top["sets"], dict) or not top["sets"]:
                raise ModelError("model bundle holds no sets")
            unknown = sorted(set(top["sets"]) - set(selected))
            if unknown:
                raise ModelError(
                    f"bundle holds sets this version of Mill does not pin: {', '.join(unknown)}"
                )
            # Check the whole bundle before publishing any of it.
            expected = {BUNDLE_INDEX: index.size}
            for digest, manifest in top["sets"].items():
                if not isinstance(manifest, dict) or manifest_digest(manifest) != digest:
                    raise ModelError(f"bundle manifest does not match its digest: {digest}")
                for pinned in pinned_files(selected[digest]):
                    expected[f"{digest}/{pinned.relpath}"] = pinned.size
            for name in sorted(expected.keys() | members.keys()):
                if name not in members:
                    raise ModelError(f"bundle lacks {name}")
                if name not in expected:
                    raise ModelError(f"unexpected bundle entry: {name!r}")
                if members[name].size != expected[name]:
                    raise ModelError(f"bundle entry has the wrong size: {name}")
            published = []
            for digest in top["sets"]:
                manifest = selected[digest]
                names = {p.url: f"{digest}/{p.relpath}" for p in pinned_files(manifest)}

                def read(url: str) -> Iterator[bytes]:
                    with tar.extractfile(members[names[url]]) as fh:
                        while chunk := fh.read(CHUNK):
                            yield chunk

                published.append((digest, *provision_set(store_root, manifest, read)))
            return published
    except (tarfile.TarError, ValueError) as exc:
        raise ModelError(f"unreadable model bundle {bundle}: {exc}") from exc
