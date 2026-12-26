"""Pinned offline test models: manifest validation, store verification and staging.

Stdlib only. The outer isolation runner uses this module to copy verified model
files from the dedicated test-model store into a disposable sandbox. Only
``scripts/fetch_test_models.py --fetch`` downloads, and only when run by hand.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import pwd
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, NoReturn

PINS_PATH = Path(__file__).with_name("model_pins.json")
SCHEMA = 1
CHUNK = 1 << 20
SETS_DIR = "sets"
STAGING_DIR = "staging"
HF_BASE_URL = "https://huggingface.co"
SETUP_HINT = (
    "provision the pinned test models by hand (see docs/TEST_MODELS.md):\n"
    "  uv run --no-sync python scripts/fetch_test_models.py --fetch\n"
    "  uv run --no-sync python scripts/fetch_test_models.py --verify"
)

_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_ALLOWED_SUFFIXES = {".json", ".safetensors"}
_TOP_KEYS = {"schema", "docling_version", "repos"}
_REPO_KEYS = {"repo_id", "upstream_ref", "revision", "dest", "files"}
_FILE_KEYS = {"path", "size", "sha256"}

Downloader = Callable[[str], Iterable[bytes]]


class ModelError(RuntimeError):
    """The pinned model set is invalid, missing or failed verification."""


@dataclass(frozen=True)
class PinnedFile:
    repo_id: str
    revision: str
    dest: str
    path: str
    size: int
    sha256: str

    @property
    def relpath(self) -> PurePosixPath:
        return PurePosixPath(self.dest) / self.path

    @property
    def url(self) -> str:
        return f"{HF_BASE_URL}/{self.repo_id}/resolve/{self.revision}/{self.path}"


def user_home() -> Path:
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def default_store_root() -> Path:
    """Fixed per-user store, independent of HOME, XDG and Hugging Face variables."""
    return user_home() / ".local" / "share" / "aleo-mill" / "models"


def _fail(message: str) -> NoReturn:
    raise ModelError(message)


def _check_keys(obj: object, allowed: set[str], where: str) -> dict:
    if not isinstance(obj, dict):
        _fail(f"{where}: expected an object")
    unknown = set(obj) - allowed
    missing = allowed - set(obj)
    if unknown:
        _fail(f"{where}: unknown keys {sorted(unknown)}")
    if missing:
        _fail(f"{where}: missing keys {sorted(missing)}")
    return obj


def _check_relpath(raw: object, where: str) -> str:
    if not isinstance(raw, str) or not raw:
        _fail(f"{where}: path must be a non-empty string")
    if "\\" in raw or raw.startswith("/") or raw.endswith("/"):
        _fail(f"{where}: unsafe path {raw!r}")
    parts = raw.split("/")
    for part in parts:
        if not _PART_RE.fullmatch(part):
            _fail(f"{where}: unsafe path {raw!r}")
    if PurePosixPath(raw).suffix not in _ALLOWED_SUFFIXES:
        _fail(f"{where}: expected JSON or safetensors: {raw!r}")
    return raw


def validate_manifest(manifest: object) -> dict:
    top = _check_keys(manifest, _TOP_KEYS, "manifest")
    if type(top["schema"]) is not int or top["schema"] != SCHEMA:
        _fail(f"manifest: unsupported schema {top['schema']!r}")
    if not isinstance(top["docling_version"], str) or not top["docling_version"]:
        _fail("manifest: docling_version must be a non-empty string")
    repos = top["repos"]
    if not isinstance(repos, list) or not repos:
        _fail("manifest: repos must be a non-empty list")
    seen: set[str] = set()
    destinations: set[str] = set()
    for i, repo in enumerate(repos):
        where = f"repos[{i}]"
        repo = _check_keys(repo, _REPO_KEYS, where)
        repo_id = repo["repo_id"]
        if not isinstance(repo_id, str) or not _REPO_RE.fullmatch(repo_id) or ".." in repo_id:
            _fail(f"{where}: invalid repo_id {repo_id!r}")
        if not isinstance(repo["upstream_ref"], str) or not repo["upstream_ref"]:
            _fail(f"{where}: upstream_ref must be a non-empty string")
        if not isinstance(repo["revision"], str) or not _COMMIT_RE.fullmatch(repo["revision"]):
            _fail(f"{where}: revision must be a full 40-character commit SHA")
        if repo["dest"] != repo_id.replace("/", "--"):
            _fail(f"{where}: dest must be {repo_id.replace('/', '--')!r}")
        if repo["dest"].lower() in destinations:
            _fail(f"{where}: duplicate repository destination")
        destinations.add(repo["dest"].lower())
        files = repo["files"]
        if not isinstance(files, list) or not files:
            _fail(f"{where}: files must be a non-empty list")
        for j, entry in enumerate(files):
            fwhere = f"{where}.files[{j}]"
            entry = _check_keys(entry, _FILE_KEYS, fwhere)
            path = _check_relpath(entry["path"], fwhere)
            size = entry["size"]
            if type(size) is not int or size <= 0:
                _fail(f"{fwhere}: size must be a positive integer")
            if not isinstance(entry["sha256"], str) or not _SHA256_RE.fullmatch(entry["sha256"]):
                _fail(f"{fwhere}: sha256 must be 64 lowercase hex characters")
            key = f"{repo['dest']}/{path}".lower()
            if key in seen:
                _fail(f"{fwhere}: duplicate destination {key!r}")
            seen.add(key)
    return top


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ModelError("duplicate JSON key in manifest")
    return obj


def load_manifest(path: Path = PINS_PATH) -> dict:
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise ModelError(f"missing or linked pin manifest: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    except FileNotFoundError:
        raise ModelError(f"missing pin manifest: {path}") from None
    except (OSError, ValueError) as exc:
        raise ModelError(f"unreadable pin manifest {path}: {exc}") from None
    return validate_manifest(raw)


def manifest_digest(manifest: dict) -> str:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def pinned_files(manifest: dict) -> list[PinnedFile]:
    return [
        PinnedFile(
            repo_id=repo["repo_id"],
            revision=repo["revision"],
            dest=repo["dest"],
            path=entry["path"],
            size=entry["size"],
            sha256=entry["sha256"],
        )
        for repo in manifest["repos"]
        for entry in repo["files"]
    ]


def total_bytes(manifest: dict) -> int:
    return sum(f.size for f in pinned_files(manifest))


def set_dir(store_root: Path, manifest: dict) -> Path:
    return store_root / SETS_DIR / manifest_digest(manifest)


@contextmanager
def _directory(path: Path, *, create: bool = False) -> Iterator[int]:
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
def _source(root: Path, pinned: PinnedFile) -> Iterator[BinaryIO]:
    path = root / pinned.relpath
    with _directory(path.parent) as parent:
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


def _verify_files(root: Path, manifest: dict) -> None:
    for pinned in pinned_files(manifest):
        with _source(root, pinned) as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != pinned.sha256:
                raise ModelError(f"{pinned.relpath}: sha256 mismatch")


def verify_set(store_root: Path, manifest: dict) -> Path:
    root = set_dir(store_root, validate_manifest(manifest))
    _verify_files(root, manifest)
    return root


def _snapshot(src: BinaryIO, dest: BinaryIO) -> bool:
    """Clone into a new inode where supported; otherwise stream a private copy."""
    if hasattr(fcntl, "FICLONE"):
        try:
            fcntl.ioctl(dest.fileno(), fcntl.FICLONE, src.fileno())
            return True
        except OSError as exc:
            if exc.errno not in (errno.EOPNOTSUPP, errno.EXDEV, errno.ENOTTY, errno.EINVAL):
                raise
    shutil.copyfileobj(src, dest, length=CHUNK)
    return False


def stage_set(store_root: Path, manifest: dict, dest_root: Path) -> int:
    """Verify the snapshot itself, never the source followed by an unchecked copy."""
    root = set_dir(store_root, validate_manifest(manifest))
    cloned = 0
    with _directory(dest_root.parent, create=True) as parent:
        os.mkdir(dest_root.name, 0o700, dir_fd=parent)
    try:
        for pinned in pinned_files(manifest):
            dest = dest_root / pinned.relpath
            with _source(root, pinned) as src, _directory(dest.parent, create=True) as directory:
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                with os.fdopen(os.open(dest.name, flags, 0o600, dir_fd=directory), "wb") as out:
                    if _snapshot(src, out):
                        cloned += pinned.size
        _verify_files(dest_root, manifest)
    except BaseException:
        shutil.rmtree(dest_root)
        raise
    staged = total_bytes(manifest)
    print(f"staged {staged} bytes ({cloned} bytes reflinked)", file=sys.stderr)
    return staged


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def provision_set(store_root: Path, manifest: dict, download: Downloader) -> tuple[Path, bool]:
    """Download, verify and atomically publish a set. Returns ``(set_dir, reused)``.

    An existing verified set is reused without downloading. An existing set that
    fails verification is never overwritten.
    """
    validate_manifest(manifest)
    final = set_dir(store_root, manifest)
    for path in (store_root, final.parent, store_root / STAGING_DIR):
        with _directory(path, create=True) as fd:
            info = os.fstat(fd)
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ModelError(f"expected owner-only model directory: {path}")
    if final.exists() or final.is_symlink():
        return verify_set(store_root, manifest), True
    old_umask = os.umask(0o077)
    try:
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
            (staging / "pins.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            _verify_files(staging, manifest)
            os.rename(staging, final)
            _fsync_dir(final.parent)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    finally:
        os.umask(old_umask)
    return final, False


def check_tesseract() -> str | None:
    """Docling's configured OCR needs local Tesseract with English data."""
    exe = shutil.which("tesseract", path=os.defpath)
    if not exe:
        return "tesseract is not installed (install it with your system package manager)"
    try:
        out = subprocess.run(
            [exe, "--list-langs"], capture_output=True, text=True, timeout=30, check=False,
            env={"PATH": os.defpath}, cwd="/",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"tesseract --list-langs failed: {exc}"
    langs = {line.strip() for line in (out.stdout + out.stderr).splitlines()}
    if out.returncode or "eng" not in langs:
        return "tesseract English language data (eng) is not installed"
    return None
