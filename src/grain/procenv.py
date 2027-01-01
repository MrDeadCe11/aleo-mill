"""Child-process environments built from an allowlist, never the parent's full environment.

Credentials such as `OPENAI_API_KEY`, `HF_TOKEN` or cloud keys stay in the parent.
Offline mode is one-way for a process: once forced it is not turned back off.

Profiles:
- `tool`: native command-line tools (`tesseract`, `pdftoppm`).
- `worker`: Mill's own Python reader worker (Python paths, model caches, GPU knobs, reader
  settings); implicit Hugging Face tokens and library telemetry are always disabled.
- `desktop`: a document viewer (display and session bus, none of Mill's Python or library paths).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import Literal

Profile = Literal["tool", "worker", "desktop"]

_BASE_KEYS = frozenset(
    {"PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TERM", "TZ", "TMPDIR"}
)
_BASE_PREFIXES = ("LC_", "XDG_")

_TOOL_KEYS = frozenset(
    {"LD_LIBRARY_PATH", "TESSDATA_PREFIX", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT"}
)

_WORKER_KEYS = _TOOL_KEYS | frozenset(
    {
        # Python
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONNOUSERSITE",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
        "VIRTUAL_ENV",
        # Model caches and offline switches
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_ASSETS_CACHE",
        "HF_HUB_OFFLINE",
        "HF_DATASETS_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY",
        "DO_NOT_TRACK",
        "SENTENCE_TRANSFORMERS_HOME",
        "TORCH_HOME",
        "MPLCONFIGDIR",
        # TLS trust store
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        # GPU and threads
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "PYTORCH_CUDA_ALLOC_CONF",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "TOKENIZERS_PARALLELISM",
        # Reader settings
        "ALLOW_EXTERNAL_CALLS",
        "READERS",
        "READERS_DISABLE",
        "PDF_READER_FALLBACK",
        "DOCLING_ARTIFACTS_PATH",
        "OCR_LANGUAGES",
        "OCR_DPI",
        "UNSTRUCTURED_STRATEGY",
        "UNSTRUCTURED_LANGUAGES",
        "MINERU_TIER",
        "MINERU_OCR_MODE",
        "MINERU_IMAGE_DIR",
    }
)
# `MILL_ISOLATION_*` marks the test sandbox; workers need it to rearm the guard.
_WORKER_PREFIXES = ("MILL_ISOLATION_",)

_DESKTOP_KEYS = frozenset(
    {"DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS", "DESKTOP_SESSION"}
)

_PROFILES: dict[str, tuple[frozenset[str], tuple[str, ...]]] = {
    "tool": (_BASE_KEYS | _TOOL_KEYS, _BASE_PREFIXES),
    "worker": (_BASE_KEYS | _WORKER_KEYS, _BASE_PREFIXES + _WORKER_PREFIXES),
    "desktop": (_BASE_KEYS | _DESKTOP_KEYS, _BASE_PREFIXES),
}

# ONNX Runtime (Marker, pymupdf4llm) posts events to Microsoft and Unstructured pings
# its vendor by default; neither follows the Hugging Face offline flags.
TELEMETRY_OFF = {
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "ORT_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
}

# `HF_HOME` reaches the worker, and with it any token saved by `hf auth login`;
# huggingface_hub sends that token on every Hub request unless this is set.
_FORCED: dict[str, dict[str, str]] = {
    "worker": {"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", **TELEMETRY_OFF},
}

OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def child_env(
    profile: Profile = "tool",
    *,
    offline: bool = False,
    source: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Allowlisted copy of `source` (default `os.environ`) for a child process.

    `offline` forces the Hugging Face offline flags and `ALLOW_EXTERNAL_CALLS=false`.
    """
    keys, prefixes = _PROFILES[profile]
    env_in = os.environ if source is None else source
    env = {k: v for k, v in env_in.items() if k in keys or k.startswith(prefixes)}
    env.update(_FORCED.get(profile, {}))
    if offline:
        env.update(OFFLINE_ENV)
        env["ALLOW_EXTERNAL_CALLS"] = "false"
    return env


def apply_offline_env(allow_external_calls: bool) -> None:
    """Turn library telemetry off in this process, and Hugging Face offline when calls are off.

    `huggingface_hub` reads these flags once at import, so an already-imported
    module is switched too. Children inherit the flags.
    """
    constants = sys.modules.get("huggingface_hub.constants")
    os.environ.update(TELEMETRY_OFF)
    if constants is not None:
        constants.HF_HUB_DISABLE_TELEMETRY = True
    if allow_external_calls:
        return
    os.environ.update(OFFLINE_ENV)
    if constants is not None:
        constants.HF_HUB_OFFLINE = True
