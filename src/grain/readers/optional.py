"""Shared helpers for optional PDF reader modules."""

from __future__ import annotations

import gc
import importlib.util
from pathlib import Path
import sys

from grain.readers.base import MillDocument


def release_memory() -> None:
    """Reclaim Python objects and idle CUDA cache after unloading a heavy reader."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        cuda = getattr(torch, "cuda", None)
        if cuda is not None:
            try:
                if cuda.is_available():
                    cuda.empty_cache()
            except Exception:
                pass


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def reader_setting(key: str, default: str = "") -> str:
    """Shell value, else `.env` value, else `default`. An empty value is kept as set."""
    from mill.config import env_value

    raw = env_value(key)
    return default if raw is None else raw


def offline() -> bool:
    flag = reader_setting("ALLOW_EXTERNAL_CALLS", "false").strip().lower()
    return flag not in {"1", "true", "yes", "on"}


def enforce_offline_env() -> None:
    """Fail closed on hub downloads when external calls are disabled."""
    from grain.procenv import apply_offline_env

    apply_offline_env(not offline())


class OptionalPdfReader:
    """Base for optional PDF modules."""

    id: str
    extensions = frozenset({".pdf"})
    locator_type = "page"
    # Third-party code launches its own subprocesses (Docling runs Tesseract) without
    # an explicit environment, so it always runs in the allowlisted reader worker.
    isolated = True
    # Pinned model component this reader loads from (see `mill.models`).
    component: str | None = None
    # The library may fetch files Mill has not pinned, some outside Hugging Face
    # where its offline flags do not apply.
    unpinned_downloads = False

    def available(self) -> bool:
        raise NotImplementedError

    def library_installed(self) -> bool:
        """The reader's package is importable, whether or not its models are installed."""
        return self.available()

    def prepare(self) -> None:
        """Call before importing reader libraries. Readers with pinned models never go online."""
        from grain.procenv import apply_offline_env

        if self.component is not None:
            apply_offline_env(False)
            return
        if self.unpinned_downloads and offline():
            raise RuntimeError(
                f"{self.id} has no pinned models, so it does not run while "
                "ALLOW_EXTERNAL_CALLS=false"
            )
        enforce_offline_env()

    def models_path(self) -> Path:
        """Verified folder of this reader's pinned models. Raises if missing or changed."""
        from mill.models import component_path

        if self.component is None:
            raise RuntimeError(f"{self.id} has no pinned models")
        return component_path(self.component)

    def unload(self) -> None:
        """Drop cached vendor models. Phase 2 compare can call this between readers."""
        return None

    def read(self, path: Path) -> MillDocument:
        raise NotImplementedError


def optional_pdf_readers() -> tuple[OptionalPdfReader, ...]:
    from grain.readers.docling import DoclingReader
    from grain.readers.marker import MarkerReader
    from grain.readers.mineru import MineruReader
    from grain.readers.pymupdf4llm import Pymupdf4llmReader
    from grain.readers.unstructured import UnstructuredReader

    return (
        Pymupdf4llmReader(),
        DoclingReader(),
        UnstructuredReader(),
        MarkerReader(),
        MineruReader(),
    )


# Built at import so register_reader can attach each module.
OPTIONAL_PDF_READERS = optional_pdf_readers()
