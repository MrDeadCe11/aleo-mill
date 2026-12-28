"""Pinned offline test models: staging into the disposable sandbox.

Manifest validation, store verification and provisioning live in `mill.models`;
this module adds what only the guarded runner needs. Stdlib only, because the
outer runner uses it before the sandbox exists. Only
``scripts/fetch_test_models.py --fetch`` downloads, and only when run by hand.
"""

from __future__ import annotations

import errno
import fcntl
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import BinaryIO

from mill.models import manifest as _manifest
from mill.models.manifest import (  # noqa: F401
    HF_BASE_URL,
    SCHEMA,
    ModelError,
    PinnedFile,
    manifest_digest,
    pinned_files,
    total_bytes,
    validate_manifest,
)
from mill.models.store import (  # noqa: F401
    CHUNK,
    SETS_DIR,
    STAGING_DIR,
    default_store_root,
    open_directory,
    open_pinned,
    provision_set,
    set_dir,
    user_home,
    verify_files,
    verify_set,
)

PINS_PATH = Path(__file__).with_name("model_pins.json")
SETUP_HINT = (
    "provision the pinned test models by hand (see docs/TEST_MODELS.md):\n"
    "  uv run --no-sync python scripts/fetch_test_models.py --fetch\n"
    "  uv run --no-sync python scripts/fetch_test_models.py --verify"
)


def load_manifest(path: Path = PINS_PATH) -> dict:
    manifest = _manifest.load_manifest(path)
    if "docling_version" not in manifest:
        raise ModelError(f"{path}: docling_version is required")
    return manifest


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
    with open_directory(dest_root.parent, create=True) as parent:
        os.mkdir(dest_root.name, 0o700, dir_fd=parent)
    try:
        for pinned in pinned_files(manifest):
            dest = dest_root / pinned.relpath
            with (
                open_pinned(root, pinned) as src,
                open_directory(dest.parent, create=True) as directory,
            ):
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                with os.fdopen(os.open(dest.name, flags, 0o600, dir_fd=directory), "wb") as out:
                    if _snapshot(src, out):
                        cloned += pinned.size
        verify_files(dest_root, manifest)
    except BaseException:
        shutil.rmtree(dest_root)
        raise
    staged = total_bytes(manifest)
    print(f"staged {staged} bytes ({cloned} bytes reflinked)", file=sys.stderr)
    return staged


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
