"""Shared helpers for optional PDF reader modules."""

from __future__ import annotations

import gc
import importlib.util
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import sys

from grain.readers.base import MillDocument

_READER_SETTINGS: ContextVar[object | None] = ContextVar(
    "mill_reader_settings", default=None
)
_READER_SETTING_ATTRS: dict[str, tuple[str, str]] = {
    "OCR_LANGUAGES": ("ocr_languages", "str"),
    "OCR_DPI": ("ocr_dpi", "int"),
    "DOCLING_ARTIFACTS_PATH": ("docling_artifacts_path", "str"),
    "UNSTRUCTURED_STRATEGY": ("unstructured_strategy", "str"),
    "UNSTRUCTURED_LANGUAGES": ("unstructured_languages", "str"),
    "MINERU_TIER": ("mineru_tier", "str"),
    "MINERU_OCR_MODE": ("mineru_ocr_mode", "str"),
    "MINERU_IMAGE_DIR": ("mineru_image_dir", "str"),
    "ALLOW_EXTERNAL_CALLS": ("allow_external_calls", "bool"),
    "READERS": ("readers", "csv"),
    "READERS_DISABLE": ("readers_disable", "csv"),
    "PDF_READER_FALLBACK": ("pdf_reader_fallback", "str"),
    "READER_TIMEOUT_S": ("reader_timeout_s", "int"),
}
READER_KNOB_KEYS = (
    "OCR_LANGUAGES",
    "OCR_DPI",
    "DOCLING_ARTIFACTS_PATH",
    "UNSTRUCTURED_STRATEGY",
    "UNSTRUCTURED_LANGUAGES",
    "MINERU_TIER",
    "MINERU_OCR_MODE",
    "MINERU_IMAGE_DIR",
    "ALLOW_EXTERNAL_CALLS",
    "READERS",
    "READERS_DISABLE",
    "PDF_READER_FALLBACK",
)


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


def _format_reader_setting(value: object, kind: str) -> str:
    if kind == "bool":
        return "true" if value else "false"
    if kind == "int":
        return str(int(value or 0))
    if kind == "csv":
        if isinstance(value, (tuple, list)):
            return ",".join(str(item) for item in value)
        return str(value or "")
    return "" if value is None else str(value)


def bound_reader_settings() -> object | None:
    return _READER_SETTINGS.get()


@contextmanager
def reader_settings_scope(settings: object) -> Iterator[None]:
    """Bind `settings` so reader knobs follow this snapshot, not process env."""
    token = _READER_SETTINGS.set(settings)
    try:
        yield
    finally:
        _READER_SETTINGS.reset(token)


def worker_reader_knobs() -> dict[str, str | None]:
    """Effective reader knobs for worker pooling and child env overlay."""
    if _READER_SETTINGS.get() is not None:
        return {key: reader_setting(key, "") for key in READER_KNOB_KEYS}
    from mill.config import env_value

    return {key: env_value(key) for key in READER_KNOB_KEYS}


def overlay_reader_knobs(
    env: dict[str, str], knobs: dict[str, str | None] | None = None
) -> None:
    """Write the active reader knobs into a worker environment."""
    active = worker_reader_knobs() if knobs is None else knobs
    for key, value in active.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value


def reader_setting(key: str, default: str = "") -> str:
    """Bound Settings value, else shell, else `.env`, else `default`. Empty is kept."""
    settings = _READER_SETTINGS.get()
    mapped = _READER_SETTING_ATTRS.get(key)
    if settings is not None and mapped is not None:
        attr, kind = mapped
        return _format_reader_setting(getattr(settings, attr), kind)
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
