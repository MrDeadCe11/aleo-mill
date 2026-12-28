"""Pin manifests: exact public model files by commit, size and SHA-256. Stdlib only."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NoReturn

SCHEMA = 1
HF_BASE_URL = "https://huggingface.co"

_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# Data formats only: no pickles and no code. NumPy refuses pickled `.npz` content by default.
_ALLOWED_SUFFIXES = {".json", ".safetensors", ".onnx", ".npz"}
_ALLOWED_NAMES = {"LICENSE"}
_TOP_KEYS = {"schema", "repos"}
_TOP_OPTIONAL = {"docling_version"}
_REPO_KEYS = {"repo_id", "upstream_ref", "revision", "dest", "files"}
_FILE_KEYS = {"path", "size", "sha256"}


class ModelError(RuntimeError):
    """A pinned model set is invalid, missing or failed verification."""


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


def _fail(message: str) -> NoReturn:
    raise ModelError(message)


def check_keys(
    obj: object, required: set[str], where: str, *, optional: set[str] = frozenset()
) -> dict:
    if not isinstance(obj, dict):
        _fail(f"{where}: expected an object")
    unknown = set(obj) - required - optional
    missing = required - set(obj)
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
    for part in raw.split("/"):
        if not _PART_RE.fullmatch(part):
            _fail(f"{where}: unsafe path {raw!r}")
    path = PurePosixPath(raw)
    if path.suffix not in _ALLOWED_SUFFIXES and path.name not in _ALLOWED_NAMES:
        _fail(f"{where}: file type not allowed: {raw!r}")
    return raw


def validate_manifest(manifest: object) -> dict:
    top = check_keys(manifest, _TOP_KEYS, "manifest", optional=_TOP_OPTIONAL)
    if type(top["schema"]) is not int or top["schema"] != SCHEMA:
        _fail(f"manifest: unsupported schema {top['schema']!r}")
    if "docling_version" in top and (
        not isinstance(top["docling_version"], str) or not top["docling_version"]
    ):
        _fail("manifest: docling_version must be a non-empty string")
    repos = top["repos"]
    if not isinstance(repos, list) or not repos:
        _fail("manifest: repos must be a non-empty list")
    seen: set[str] = set()
    destinations: set[str] = set()
    for i, repo in enumerate(repos):
        where = f"repos[{i}]"
        repo = check_keys(repo, _REPO_KEYS, where)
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
            entry = check_keys(entry, _FILE_KEYS, fwhere)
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


def parse_json(text: str | bytes) -> object:
    """JSON with duplicate keys rejected."""
    return json.loads(text, object_pairs_hook=_unique_keys)


def read_pin_file(path: Path) -> object:
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise ModelError(f"missing or linked pin manifest: {path}")
        return parse_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ModelError(f"missing pin manifest: {path}") from None
    except (OSError, ValueError) as exc:
        raise ModelError(f"unreadable pin manifest {path}: {exc}") from None


def load_manifest(path: Path) -> dict:
    return validate_manifest(read_pin_file(path))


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
