"""Settings from environment / `.env`, plus optional chat probes for doctor.

`load_settings()` is offline: env, YAML tables, paths. No network. It merges
`.env` under the process environment without writing to `os.environ`, so
secrets from the file never reach child processes or third-party libraries.
Reachability, auth, and `LLM_MODEL=auto` resolution belong to `probe_chat`
(doctor / Mill warmup), not settings load.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit
import ipaddress
import math
import os
import re
import tempfile
import httpx
import yaml
from dotenv import dotenv_values
from openai import DefaultHttpxClient

from grain.hygiene import DEFAULT_ROLE_PENALTY_NOISE, DEFAULT_ROLE_PENALTY_TABLE

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:8888/v1"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_STORE_BACKEND = "lance"
VALID_STORE_BACKENDS = frozenset({"lance"})
DEFAULT_INGEST_BATCH_SIZE = 128
DEFAULT_FILTER_MIN_SCORE = 0.2
DEFAULT_FILTER_OVERLAP_WEIGHT = 0.55
DEFAULT_EXPAND_MAX_CHARS = 0
DEFAULT_TOP_K = 10
DEFAULT_MIN_COSINE = 0.25
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_RERANKER_TOP_N = 4
DEFAULT_RERANKER_MIN_SCORE = -4.0
DEFAULT_RERANK_POOL_MIN = 12
DEFAULT_FILTER_PRECAP_MULT = 3
DEFAULT_NEEDLE_LIMIT_MULT = 3
DEFAULT_NEEDLE_LIMIT_MIN = 25
DEFAULT_NEEDLE_FETCH_MULT = 4
DEFAULT_NEEDLE_FETCH_MIN = 50
DEFAULT_RETRIEVE_MAX_PER_SOURCE = 3
DEFAULT_LLM_TEMPERATURE = 0.1
DEFAULT_LLM_MAX_TOKENS = 512
DEFAULT_PDF_READER_FALLBACK = "pypdf"
DEFAULT_PDF_READER_PREFERENCE = (
    "docling,marker,mineru,pymupdf4llm,pypdf,unstructured"
)
DEFAULT_TABLE_CAPABLE_READERS = (
    "docling,marker,mineru,pymupdf4llm,unstructured"
)
DEFAULT_OCR_LANGUAGES = "eng"
DEFAULT_OCR_DPI = 200
DEFAULT_UNSTRUCTURED_STRATEGY = "auto"
DEFAULT_UNSTRUCTURED_LANGUAGES = "eng"
DEFAULT_MINERU_TIER = "standard"
DEFAULT_MINERU_OCR_MODE = "auto"
DEFAULT_LANCE_CLEANUP_GRACE_MIN = 10
DEFAULT_LANCE_REBUILD_HEADROOM_BYTES = 64 * 1024 * 1024
DEFAULT_RECONCILE_MAX_DELETE_FRACTION = 0.5
DEFAULT_WATCH_POLL_INTERVAL_S = 5.0
DEFAULT_WATCH_SETTLE_S = 2.0
DEFAULT_WATCH_BATCH_MAX_WAIT_S = 10.0
DEFAULT_WATCH_BATCH_MAX_OPS = 32
NETWORK_FILESYSTEMS = frozenset({"nfs", "nfs4", "cifs", "smb3", "smb2", "fuse.sshfs"})
_ROOT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
DEFAULT_RUN_LOG = "full"
VALID_RUN_LOG = ("full", "off")
DEFAULT_RUN_RETENTION_DAYS = 30
# Short list for optional discovery — never a 10k–65k port scan.
COMMON_CHAT_PORTS = (8888, 8000, 8080, 11434, 1234, 5000)

GUI_SECTIONS = (
    ("query_scoring", "Query & Scoring (instant — no rebuild)"),
    ("ingest", "Ingest & Index (rebuild required on stamped keys)"),
    ("paths", "Paths & Storage"),
    ("llm", "Optional LLM"),
    ("readers", "Readers"),
)

QUERY_OVERRIDE_BOUNDS = {
    "min_cosine": (-1.0, 1.0),
    "filter_min_score": (0.0, None),
    "reranker_min_score": (None, None),
    "retrieve_max_per_source": (0, None),
    "filter_overlap_weight": (0.0, None),
    "role_penalty_table": (0.0, 1.0),
    "role_penalty_noise": (0.0, 1.0),
    "expand_max_chars": (0, None),
}


@dataclass(frozen=True)
class Settings:
    openai_base_url: str
    openai_api_key: str
    llm_model: str  # may be "auto" until probe_chat / Mill resolves it
    embedding_model: str
    raw_docs_dir: Path
    collection_name: str
    top_k: int
    min_cosine: float
    chunk_size: int
    chunk_overlap: int
    llm_temperature: float
    llm_max_tokens: int
    llm_thinking_budget: int | None
    context_window: int | None
    allow_external_calls: bool
    embedding_refresh: bool
    reranker_model: str | None = DEFAULT_RERANKER_MODEL
    reranker_top_n: int = DEFAULT_RERANKER_TOP_N
    reranker_min_score: float = DEFAULT_RERANKER_MIN_SCORE
    rerank_pool_min: int = DEFAULT_RERANK_POOL_MIN
    filter_precap_mult: int = DEFAULT_FILTER_PRECAP_MULT
    needle_limit_mult: int = DEFAULT_NEEDLE_LIMIT_MULT
    needle_limit_min: int = DEFAULT_NEEDLE_LIMIT_MIN
    needle_fetch_mult: int = DEFAULT_NEEDLE_FETCH_MULT
    needle_fetch_min: int = DEFAULT_NEEDLE_FETCH_MIN
    llm_stages: tuple[str, ...] = ()  # opt-in: "rewrite", "assess"
    store_backend: str = DEFAULT_STORE_BACKEND  # registered in grain.store.open_store
    lance_dir: Path = ROOT / "data" / "processed" / "lance"
    corpus_id: str = ""
    ingest_batch_size: int = DEFAULT_INGEST_BATCH_SIZE
    retrieve_max_per_source: int = DEFAULT_RETRIEVE_MAX_PER_SOURCE  # 0 disables cap
    ingest_max_file_bytes: int = 0  # 0 = no cap; else fail oversized files explicitly
    ingest_max_pages: int = 0  # 0 = no cap; else refuse extracts with more pages
    ingest_max_extracted_bytes: int = 0  # 0 = no cap; else refuse larger extracts
    language_packs: tuple[str, ...] = ("en",)  # grain.packs language ids
    context_packs: tuple[str, ...] = ("base",)  # domain packs added via CONTEXT_PACKS
    readers: tuple[str, ...] = ()  # empty = all registered; else allow-list
    readers_disable: tuple[str, ...] = ()
    pdf_reader_fallback: str = DEFAULT_PDF_READER_FALLBACK
    pdf_reader_preference: tuple[str, ...] = tuple(
        DEFAULT_PDF_READER_PREFERENCE.split(",")
    )
    ocr_languages: str = DEFAULT_OCR_LANGUAGES
    ocr_dpi: int = DEFAULT_OCR_DPI
    docling_artifacts_path: str = ""
    unstructured_strategy: str = DEFAULT_UNSTRUCTURED_STRATEGY
    unstructured_languages: str = DEFAULT_UNSTRUCTURED_LANGUAGES
    mineru_tier: str = DEFAULT_MINERU_TIER
    mineru_ocr_mode: str = DEFAULT_MINERU_OCR_MODE
    mineru_image_dir: str = ""
    compare_all_readers: bool = False
    table_capable_readers: tuple[str, ...] = tuple(
        DEFAULT_TABLE_CAPABLE_READERS.split(",")
    )
    filter_min_score: float = DEFAULT_FILTER_MIN_SCORE
    reader_timeout_s: int = 0  # ingest and compare; 0 disables the deadline
    filter_overlap_weight: float = DEFAULT_FILTER_OVERLAP_WEIGHT
    role_penalty_table: float = DEFAULT_ROLE_PENALTY_TABLE
    role_penalty_noise: float = DEFAULT_ROLE_PENALTY_NOISE
    expand_max_chars: int = DEFAULT_EXPAND_MAX_CHARS
    llm_allow_remote: bool = False
    lance_cleanup_grace_min: int = DEFAULT_LANCE_CLEANUP_GRACE_MIN
    lance_rebuild_headroom_bytes: int = DEFAULT_LANCE_REBUILD_HEADROOM_BYTES
    run_log: str = DEFAULT_RUN_LOG  # "full" or "off"
    run_retention_days: int = DEFAULT_RUN_RETENTION_DAYS  # 0 never archives
    run_archive_clear_after_export: bool = False
    corpus_roots: str = ""
    reconcile_max_delete_fraction: float = DEFAULT_RECONCILE_MAX_DELETE_FRACTION
    watch_poll_interval_s: float = DEFAULT_WATCH_POLL_INTERVAL_S
    watch_settle_s: float = DEFAULT_WATCH_SETTLE_S
    watch_batch_max_wait_s: float = DEFAULT_WATCH_BATCH_MAX_WAIT_S
    watch_batch_max_ops: int = DEFAULT_WATCH_BATCH_MAX_OPS

    @property
    def store_dir(self) -> Path:
        return self.lance_dir


VALID_LLM_STAGES = frozenset({"rewrite", "assess"})
DERIVED_SETTINGS_ATTRS = frozenset({"llm_thinking_budget"})


def parse_llm_stages(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    cleaned = raw.strip().lower()
    if cleaned in {"", "none", "off", "false"}:
        return ()
    out: list[str] = []
    for part in cleaned.split(","):
        stage = part.strip()
        if stage in VALID_LLM_STAGES and stage not in out:
            out.append(stage)
    return tuple(out)


def parse_reader_ids(raw: str | None) -> tuple[str, ...]:
    """Parse READERS / READERS_DISABLE. Strips `.pdf:` prefixes."""
    if not raw or not str(raw).strip():
        return ()
    text = str(raw).strip()
    if text.lower().startswith(".pdf:"):
        text = text.split(":", 1)[1]
    out: list[str] = []
    for part in text.replace(";", ",").split(","):
        token = part.strip().lower()
        if token.startswith(".pdf:"):
            token = token.split(":", 1)[1]
        if token and token not in out:
            out.append(token)
    return tuple(out)


def parse_table_capable_readers(raw: str | None) -> tuple[str, ...]:
    """Readers that can escalate a tiered compare. Empty uses the default set."""
    ids = parse_reader_ids(raw)
    if ids:
        return ids
    return parse_reader_ids(DEFAULT_TABLE_CAPABLE_READERS)


def parse_pdf_reader_preference(raw: str | None) -> tuple[str, ...]:
    """PDF reader rank. Empty uses the default with unstructured last."""
    ids = list(parse_reader_ids(raw) or parse_reader_ids(DEFAULT_PDF_READER_PREFERENCE))
    for name in parse_reader_ids(DEFAULT_PDF_READER_PREFERENCE):
        if name not in ids:
            ids.append(name)
    return tuple(ids)


def parse_pdf_reader_fallback(raw: str | None) -> str:
    """Unset → pypdf. Empty / none / off / false → no fallback."""
    if raw is None:
        return DEFAULT_PDF_READER_FALLBACK
    cleaned = str(raw).strip().lower()
    if cleaned in {"", "none", "off", "false", "0"}:
        return ""
    return cleaned


def default_dotenv_path() -> Path:
    return ROOT / ".env"


_DOTENV_ASSIGN_RE = re.compile(
    r"^(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)[ \t]*="
)


def _dotenv_assignment_key(line: str) -> str | None:
    """Return the key from a dotenv assignment, including `export KEY=value`."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    match = _DOTENV_ASSIGN_RE.match(stripped)
    return match.group(1) if match else None


def _reject_newlines(key: str, value: str) -> None:
    if "\n" in value or "\r" in value:
        raise ValueError(f"{key} must not contain newlines")


def _format_dotenv_value(value: str) -> str:
    if (
        value == ""
        or value != value.strip()
        or any(ch in value for ch in '#"\'\\')
    ):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def _format_dotenv_assignment(key: str, value: str) -> str:
    _reject_newlines(key, value)
    return f"{key}={_format_dotenv_value(value)}"


def save_env_values(
    updates: dict[str, str],
    *,
    dotenv_path: Path | None = None,
) -> Path:
    """Update or append KEY=VALUE lines in `.env` while preserving comments/other keys."""
    path = dotenv_path or default_dotenv_path()
    if path.is_symlink():
        raise ValueError("dotenv path is a symlink")
    existing = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    remaining = dict(updates)
    last_index: dict[str, int] = {}
    for idx, line in enumerate(existing):
        key = _dotenv_assignment_key(line)
        if key is not None:
            last_index[key] = idx
    out: list[str] = []
    for idx, line in enumerate(existing):
        key = _dotenv_assignment_key(line)
        if key is None:
            out.append(line)
            continue
        if key in remaining:
            # dotenv last-wins: drop earlier duplicates so the new value is effective.
            if last_index.get(key) != idx:
                continue
            out.append(_format_dotenv_assignment(key, remaining.pop(key)))
        else:
            out.append(line)
    for key, val in remaining.items():
        out.append(_format_dotenv_assignment(key, val))
    if path.is_symlink():
        raise ValueError("dotenv path is a symlink")
    body = "\n".join(out) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".env.", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    except Exception:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    return path


def _path_from_raw(raw: str | None, default: str) -> Path:
    text = default if raw is None else str(raw)
    if not text.strip():
        raise ValueError("path must be non-empty")
    value = Path(text)
    return value if value.is_absolute() else ROOT / value


def _dotenv_file_map(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values = dotenv_values(path)
    return {str(key): str(value) for key, value in values.items() if key and value is not None}


def dotenv_file_map(*, dotenv_path: Path | None = None) -> dict[str, str]:
    """Return the last-wins key map from a dotenv file."""
    return _dotenv_file_map(dotenv_path or default_dotenv_path())


def _normalize_bool(raw: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned in {"1", "true", "yes", "on"}:
        return "true"
    if cleaned in {"0", "false", "no", "off", ""}:
        return "false"
    raise ValueError(f"expected a boolean, got {raw!r}")


def _parse_reranker_model(raw: str | None) -> str | None:
    if raw is None:
        return DEFAULT_RERANKER_MODEL
    cleaned = str(raw).strip()
    if cleaned.lower() in {"", "none", "off", "false"}:
        return None
    return cleaned


def _parse_context_window(raw: str | None) -> int | None:
    if raw is None or not str(raw).strip():
        return None
    return int(str(raw).strip())


def _parse_packs(
    language_raw: str | None,
    context_raw: str | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    from grain.packs import parse_context_packs, parse_language_packs

    return parse_language_packs(language_raw), parse_context_packs(context_raw)


def _csv(values: tuple[str, ...] | list[str]) -> str:
    return ",".join(values)


def _validate_int(raw: str, *, minimum: int | None = None, maximum: int | None = None) -> str:
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected an integer, got {raw!r}") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"must be <= {maximum}, got {value}")
    return str(value)


def _validate_float(
    raw: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> str:
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected a number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"must be a finite number, got {raw!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"must be <= {maximum}, got {value}")
    return str(value)


@dataclass(frozen=True)
class ConfigSpec:
    env_key: str
    attr: str
    group: str
    label: str
    kind: str
    default: str
    requires_rebuild: bool = False
    secret: bool = False
    gui_section: str = ""
    gui_widget: str = "entry"  # entry | checkbox | readers | stages | hidden
    reload_runtime: bool = False
    reset_tuning: bool = False
    validate_fn: Callable[[str], str] | None = None

    def validate(self, value: str) -> str:
        raw = "" if value is None else str(value)
        _reject_newlines(self.env_key, raw)
        if self.validate_fn is not None:
            return self.validate_fn(raw)
        if self.kind == "bool":
            return _normalize_bool(raw)
        if self.kind == "int":
            return _validate_int(raw)
        if self.kind == "float":
            return _validate_float(raw)
        if self.kind == "path":
            return _validate_path(raw)
        return raw.strip()


def _spec(
    env_key: str,
    attr: str,
    group: str,
    label: str,
    kind: str,
    default: str,
    **kwargs: Any,
) -> ConfigSpec:
    return ConfigSpec(
        env_key=env_key,
        attr=attr,
        group=group,
        label=label,
        kind=kind,
        default=default,
        **kwargs,
    )


def _validate_store_backend(raw: str) -> str:
    value = raw.strip().lower()
    if value not in VALID_STORE_BACKENDS:
        raise ValueError(
            f"Unsupported STORE_BACKEND={raw!r} "
            f"(expected one of {sorted(VALID_STORE_BACKENDS)})"
        )
    return value


def _validate_run_log(raw: str) -> str:
    value = raw.strip().lower()
    if value not in VALID_RUN_LOG:
        raise ValueError(f"Unsupported RUN_LOG={raw!r} (expected full or off)")
    return value


def _validate_language_packs(raw: str) -> str:
    from grain.packs import available_languages, parse_language_packs

    ids = parse_language_packs(raw)
    known = set(available_languages())
    unknown = [pack_id for pack_id in ids if pack_id not in known]
    if unknown:
        raise ValueError(
            f"Unknown LANGUAGE_PACKS {unknown}; available: {', '.join(sorted(known))}"
        )
    return _csv(ids) if ids else "en"


def _validate_context_packs(raw: str) -> str:
    from grain.packs import available_contexts, parse_context_packs

    cleaned = raw.strip().lower()
    if cleaned in {"none", "off", "false"}:
        return "none"
    ids = parse_context_packs(raw)
    known = set(available_contexts())
    unknown = [pack_id for pack_id in ids if pack_id not in known]
    if unknown:
        raise ValueError(
            f"Unknown CONTEXT_PACKS {unknown}; available: {', '.join(sorted(known))}"
        )
    return _csv(ids) if ids else "none"


def _validate_nonempty(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("must be non-empty")
    return cleaned


def _validate_path(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("path must be non-empty")
    return cleaned


def _validate_llm_stages(raw: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned in {"", "none", "off", "false"}:
        return "none"
    stages: list[str] = []
    unknown: list[str] = []
    for part in cleaned.split(","):
        stage = part.strip()
        if not stage:
            continue
        if stage not in VALID_LLM_STAGES:
            if stage not in unknown:
                unknown.append(stage)
            continue
        if stage not in stages:
            stages.append(stage)
    if unknown:
        raise ValueError(
            f"unknown LLM stages {unknown}; expected rewrite, assess, or none"
        )
    return _csv(stages) if stages else "none"


def _validate_reranker_model(raw: str) -> str:
    parsed = _parse_reranker_model(raw)
    return "none" if parsed is None else parsed


def _validate_pdf_fallback(raw: str) -> str:
    parsed = parse_pdf_reader_fallback(raw)
    return "none" if parsed == "" else parsed


def _validate_readers(raw: str) -> str:
    return _csv(parse_reader_ids(raw))


def _validate_pdf_preference(raw: str) -> str:
    return _csv(parse_pdf_reader_preference(raw))


def _validate_table_capable(raw: str) -> str:
    return _csv(parse_table_capable_readers(raw))


def parse_corpus_roots(raw: str | None) -> tuple[tuple[str, str], ...]:
    """Parse `root_id=path` pairs. Empty input means the RAW_DOCS_DIR fallback."""
    text = "" if raw is None else str(raw).strip()
    if not text:
        return ()
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in text.split(","):
        piece = item.strip()
        if not piece:
            continue
        if "=" not in piece:
            raise ValueError("CORPUS_ROOTS entries must be root_id=path")
        root_id, path = piece.split("=", 1)
        root_id = root_id.strip()
        path = path.strip()
        if not _ROOT_ID_RE.fullmatch(root_id):
            raise ValueError(f"root id is invalid: {root_id!r}")
        if not path:
            raise ValueError(f"root path is missing for {root_id}")
        if root_id in seen:
            raise ValueError(f"duplicate root id {root_id}")
        seen.add(root_id)
        pairs.append((root_id, path))
    if not pairs:
        raise ValueError("CORPUS_ROOTS is empty")
    return tuple(pairs)


def format_corpus_roots(pairs: tuple[tuple[str, str], ...] | list[tuple[str, str]]) -> str:
    return ",".join(f"{root_id}={path}" for root_id, path in pairs)


def _validate_corpus_roots(raw: str) -> str:
    pairs = parse_corpus_roots(raw)
    return format_corpus_roots(pairs)


def _unescape_mount(value: str) -> str:
    return re.sub(
        r"\\([0-7]{3})",
        lambda match: chr(int(match.group(1), 8)),
        value,
    )


def filesystem_type(path: Path) -> str:
    """Return the mount filesystem type for `path`, or '' when unknown."""
    try:
        target = Path(path).resolve(strict=False)
    except OSError:
        target = Path(path)
    best = ""
    best_len = -1
    try:
        lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    for line in lines:
        left, sep, right = line.partition(" - ")
        if not sep:
            continue
        fields = left.split()
        kind = right.split()
        if len(fields) < 5 or not kind:
            continue
        mountpoint = Path(_unescape_mount(fields[4]))
        try:
            target.relative_to(mountpoint)
        except ValueError:
            continue
        length = len(mountpoint.parts)
        if length > best_len:
            best_len = length
            best = kind[0]
    return best


def require_local_lance_dir(path: Path) -> None:
    """Refuse SQLite WAL / flock storage on network filesystems."""
    kind = filesystem_type(path).lower()
    if kind in NETWORK_FILESYSTEMS or kind.startswith("nfs"):
        raise ValueError("LANCE_DIR must stay on a local filesystem")


def _validate_lance_dir(raw: str) -> str:
    text = _validate_path(raw)
    require_local_lance_dir(_path_from_raw(text, text))
    return text


def _validate_context_window(raw: str) -> str:
    if not raw.strip():
        return ""
    return _validate_int(raw, minimum=1)


CONFIG_SPECS: tuple[ConfigSpec, ...] = (
    _spec("OPENAI_BASE_URL", "openai_base_url", "llm", "Optional LLM URL", "str",
          DEFAULT_OPENAI_BASE_URL, gui_section="llm", reload_runtime=True),
    _spec("OPENAI_API_KEY", "openai_api_key", "llm", "Optional LLM API key", "str",
          "local", secret=True, gui_section="llm", gui_widget="hidden", reload_runtime=True),
    _spec("LLM_MODEL", "llm_model", "llm", "Optional LLM model", "str", "auto",
          gui_section="llm", reload_runtime=True),
    _spec("LLM_ALLOW_REMOTE", "llm_allow_remote", "llm",
          "Allow non-loopback LLM URL", "bool", "false", gui_section="llm",
          gui_widget="checkbox", reload_runtime=True),
    _spec("EMBEDDING_MODEL", "embedding_model", "ingest", "Embedding model", "str",
          DEFAULT_EMBEDDING_MODEL, requires_rebuild=True, gui_section="ingest",
          reload_runtime=True, validate_fn=_validate_nonempty),
    _spec("RAW_DOCS_DIR", "raw_docs_dir", "paths", "Raw docs dir", "path", "data/raw",
          gui_section="paths", reload_runtime=True, validate_fn=_validate_path),
    _spec("STORE_BACKEND", "store_backend", "paths", "Store backend", "str",
          DEFAULT_STORE_BACKEND, requires_rebuild=True, gui_section="paths",
          reload_runtime=True, validate_fn=_validate_store_backend),
    _spec("LANCE_DIR", "lance_dir", "paths", "LanceDB dir", "path", "data/processed/lance",
          gui_section="paths", reload_runtime=True, validate_fn=_validate_lance_dir),
    _spec("CORPUS_ROOTS", "corpus_roots", "paths", "Corpus roots (id=path)", "str", "",
          gui_section="paths", reload_runtime=True, validate_fn=_validate_corpus_roots),
    _spec("RECONCILE_MAX_DELETE_FRACTION", "reconcile_max_delete_fraction", "paths",
          "Max prune fraction", "float", str(DEFAULT_RECONCILE_MAX_DELETE_FRACTION),
          gui_section="paths", reload_runtime=True,
          validate_fn=lambda v: _validate_float(v, minimum=0.0, maximum=1.0)),
    _spec("WATCH_POLL_INTERVAL_S", "watch_poll_interval_s", "paths",
          "Watch poll interval (seconds)", "float",
          str(DEFAULT_WATCH_POLL_INTERVAL_S), gui_section="paths",
          reload_runtime=True,
          validate_fn=lambda v: _validate_float(v, minimum=0.1)),
    _spec("WATCH_SETTLE_S", "watch_settle_s", "paths",
          "Watch settle window (seconds)", "float",
          str(DEFAULT_WATCH_SETTLE_S), gui_section="paths",
          reload_runtime=True,
          validate_fn=lambda v: _validate_float(v, minimum=0.0)),
    _spec("WATCH_BATCH_MAX_WAIT_S", "watch_batch_max_wait_s", "paths",
          "Watch batch max wait (seconds)", "float",
          str(DEFAULT_WATCH_BATCH_MAX_WAIT_S), gui_section="paths",
          reload_runtime=True,
          validate_fn=lambda v: _validate_float(v, minimum=0.0)),
    _spec("WATCH_BATCH_MAX_OPS", "watch_batch_max_ops", "paths",
          "Watch batch max ops", "int",
          str(DEFAULT_WATCH_BATCH_MAX_OPS), gui_section="paths",
          reload_runtime=True,
          validate_fn=lambda v: _validate_int(v, minimum=1)),
    _spec("COLLECTION_NAME", "collection_name", "paths", "Collection", "str", "corpus",
          requires_rebuild=True, gui_section="paths", reload_runtime=True,
          validate_fn=_validate_nonempty),
    _spec("CORPUS_ID", "corpus_id", "paths", "Corpus id", "str", "",
          gui_section="paths", reload_runtime=True),
    _spec("LANCE_CLEANUP_GRACE_MIN", "lance_cleanup_grace_min", "paths",
          "Storage cleanup grace (minutes)", "int",
          str(DEFAULT_LANCE_CLEANUP_GRACE_MIN), gui_section="paths",
          reload_runtime=True,
          validate_fn=lambda v: _validate_int(v, minimum=0)),
    _spec("LANCE_REBUILD_HEADROOM_BYTES", "lance_rebuild_headroom_bytes", "paths",
          "Rebuild disk headroom (bytes)", "int",
          str(DEFAULT_LANCE_REBUILD_HEADROOM_BYTES), gui_section="paths",
          reload_runtime=True,
          validate_fn=lambda v: _validate_int(v, minimum=0)),
    _spec("RUN_LOG", "run_log", "paths", "Query run log (full or off)", "str",
          DEFAULT_RUN_LOG, gui_section="paths", validate_fn=_validate_run_log),
    _spec("RUN_RETENTION_DAYS", "run_retention_days", "paths",
          "Archive run logs after (days, 0 = never)", "int",
          str(DEFAULT_RUN_RETENTION_DAYS), gui_section="paths",
          validate_fn=lambda v: _validate_int(v, minimum=0)),
    _spec("RUN_ARCHIVE_CLEAR_AFTER_EXPORT", "run_archive_clear_after_export", "paths",
          "Delete archived run logs after a verified export", "bool", "false",
          gui_section="paths", gui_widget="checkbox"),
    _spec("TOP_K", "top_k", "retrieval", "TOP_K (recall pool)", "int", str(DEFAULT_TOP_K),
          gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_int(v, minimum=1)),
    _spec("MIN_COSINE", "min_cosine", "retrieval", "MIN_COSINE", "float",
          str(DEFAULT_MIN_COSINE), gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_float(v, minimum=-1.0, maximum=1.0)),
    _spec("RETRIEVE_MAX_PER_SOURCE", "retrieve_max_per_source", "retrieval",
          "Max hits per source (0 = off)", "int", str(DEFAULT_RETRIEVE_MAX_PER_SOURCE),
          gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_int(v, minimum=0)),
    _spec("FILTER_MIN_SCORE", "filter_min_score", "scoring", "Candidate filter min score",
          "float", str(DEFAULT_FILTER_MIN_SCORE), gui_section="query_scoring",
          reset_tuning=True, validate_fn=lambda v: _validate_float(v, minimum=0.0)),
    _spec("FILTER_OVERLAP_WEIGHT", "filter_overlap_weight", "scoring",
          "Filter lexical overlap weight", "float", str(DEFAULT_FILTER_OVERLAP_WEIGHT),
          gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_float(v, minimum=0.0)),
    _spec("ROLE_PENALTY_TABLE", "role_penalty_table", "scoring",
          "Table/footnote role penalty", "float", str(DEFAULT_ROLE_PENALTY_TABLE),
          gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_float(v, minimum=0.0, maximum=1.0)),
    _spec("ROLE_PENALTY_NOISE", "role_penalty_noise", "scoring",
          "TOC/index/cover/boilerplate penalty", "float", str(DEFAULT_ROLE_PENALTY_NOISE),
          gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_float(v, minimum=0.0, maximum=1.0)),
    _spec("RERANKER_MODEL", "reranker_model", "retrieval", "Reranker model ('none' disables)",
          "str", DEFAULT_RERANKER_MODEL, gui_section="query_scoring", reset_tuning=True,
          reload_runtime=True, validate_fn=_validate_reranker_model),
    _spec("RERANKER_TOP_N", "reranker_top_n", "retrieval", "Reranker top N", "int",
          str(DEFAULT_RERANKER_TOP_N), gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_int(v, minimum=1)),
    _spec("RERANKER_MIN_SCORE", "reranker_min_score", "retrieval", "Reranker min score",
          "float", str(DEFAULT_RERANKER_MIN_SCORE), gui_section="query_scoring",
          reset_tuning=True, validate_fn=lambda v: _validate_float(v)),
    _spec("RERANK_POOL_MIN", "rerank_pool_min", "retrieval",
          "Rerank candidate pool minimum", "int", str(DEFAULT_RERANK_POOL_MIN),
          gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_int(v, minimum=1)),
    _spec("FILTER_PRECAP_MULT", "filter_precap_mult", "retrieval",
          "Filter over-fetch multiplier", "int", str(DEFAULT_FILTER_PRECAP_MULT),
          gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_int(v, minimum=1)),
    _spec("NEEDLE_LIMIT_MULT", "needle_limit_mult", "retrieval",
          "Needle hit multiplier", "int", str(DEFAULT_NEEDLE_LIMIT_MULT),
          gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_int(v, minimum=1)),
    _spec("NEEDLE_LIMIT_MIN", "needle_limit_min", "retrieval",
          "Needle hit minimum", "int", str(DEFAULT_NEEDLE_LIMIT_MIN),
          gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_int(v, minimum=1)),
    _spec("NEEDLE_FETCH_MULT", "needle_fetch_mult", "retrieval",
          "Needle SQLite fetch multiplier", "int", str(DEFAULT_NEEDLE_FETCH_MULT),
          gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_int(v, minimum=1)),
    _spec("NEEDLE_FETCH_MIN", "needle_fetch_min", "retrieval",
          "Needle SQLite fetch minimum", "int", str(DEFAULT_NEEDLE_FETCH_MIN),
          gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_int(v, minimum=1)),
    _spec("EXPAND_MAX_CHARS", "expand_max_chars", "retrieval",
          "Expand max chars (0 = derived)", "int", str(DEFAULT_EXPAND_MAX_CHARS),
          gui_section="query_scoring", reset_tuning=True,
          validate_fn=lambda v: _validate_int(v, minimum=0)),
    _spec("CHUNK_SIZE", "chunk_size", "ingest", "Chunk size", "int", str(DEFAULT_CHUNK_SIZE),
          requires_rebuild=True, gui_section="ingest",
          validate_fn=lambda v: _validate_int(v, minimum=1)),
    _spec("CHUNK_OVERLAP", "chunk_overlap", "ingest", "Chunk overlap", "int",
          str(DEFAULT_CHUNK_OVERLAP), requires_rebuild=True, gui_section="ingest",
          validate_fn=lambda v: _validate_int(v, minimum=0)),
    _spec("LANGUAGE_PACKS", "language_packs", "ingest", "Language packs", "csv", "en",
          requires_rebuild=True, gui_section="ingest", reload_runtime=True,
          validate_fn=_validate_language_packs),
    _spec("CONTEXT_PACKS", "context_packs", "ingest", "Context packs", "csv", "base",
          requires_rebuild=True, gui_section="ingest", reload_runtime=True,
          validate_fn=_validate_context_packs),
    _spec("INGEST_BATCH_SIZE", "ingest_batch_size", "ingest", "Ingest batch size", "int",
          str(DEFAULT_INGEST_BATCH_SIZE), gui_section="ingest",
          validate_fn=lambda v: _validate_int(v, minimum=1, maximum=1024)),
    _spec("INGEST_MAX_FILE_BYTES", "ingest_max_file_bytes", "ingest",
          "Max file bytes (0 = no cap)", "int", "0", gui_section="ingest",
          validate_fn=lambda v: _validate_int(v, minimum=0)),
    _spec("INGEST_MAX_PAGES", "ingest_max_pages", "ingest",
          "Max extracted pages (0 = no cap)", "int", "0", gui_section="ingest",
          validate_fn=lambda v: _validate_int(v, minimum=0)),
    _spec("INGEST_MAX_EXTRACTED_BYTES", "ingest_max_extracted_bytes", "ingest",
          "Max extracted text bytes (0 = no cap)", "int", "0", gui_section="ingest",
          validate_fn=lambda v: _validate_int(v, minimum=0)),
    _spec("READER_TIMEOUT_S", "reader_timeout_s", "ingest",
          "Reader timeout (seconds, 0 = off)", "int", "0", gui_section="ingest",
          validate_fn=lambda v: _validate_int(v, minimum=0)),
    _spec("PDF_READER_FALLBACK", "pdf_reader_fallback", "readers",
          "PDF fallback ('none' disables)", "str", DEFAULT_PDF_READER_FALLBACK,
          requires_rebuild=True, gui_section="ingest", reload_runtime=True,
          validate_fn=_validate_pdf_fallback),
    _spec("PDF_READER_PREFERENCE", "pdf_reader_preference", "readers",
          "PDF reader order (unstructured last by default)", "csv",
          DEFAULT_PDF_READER_PREFERENCE, requires_rebuild=True,
          gui_section="ingest", reload_runtime=True,
          validate_fn=_validate_pdf_preference),
    _spec("READERS", "readers", "readers", "Reader allow-list", "csv", "",
          requires_rebuild=True, gui_section="readers", gui_widget="readers",
          reload_runtime=True, validate_fn=_validate_readers),
    _spec("READERS_DISABLE", "readers_disable", "readers", "Disabled readers", "csv", "",
          requires_rebuild=True, gui_section="readers", gui_widget="readers",
          reload_runtime=True, validate_fn=_validate_readers),
    _spec("OCR_LANGUAGES", "ocr_languages", "readers", "OCR languages", "str",
          DEFAULT_OCR_LANGUAGES, requires_rebuild=True, gui_section="ingest",
          reload_runtime=True, validate_fn=_validate_nonempty),
    _spec("OCR_DPI", "ocr_dpi", "readers", "OCR raster DPI", "int",
          str(DEFAULT_OCR_DPI), requires_rebuild=True, gui_section="ingest",
          reload_runtime=True, validate_fn=lambda v: _validate_int(v, minimum=1)),
    _spec("DOCLING_ARTIFACTS_PATH", "docling_artifacts_path", "readers",
          "Docling artifacts path (blank = model store)", "str", "",
          requires_rebuild=True, gui_section="ingest", reload_runtime=True),
    _spec("UNSTRUCTURED_STRATEGY", "unstructured_strategy", "readers",
          "Unstructured strategy", "str", DEFAULT_UNSTRUCTURED_STRATEGY,
          requires_rebuild=True, gui_section="ingest", reload_runtime=True,
          validate_fn=_validate_nonempty),
    _spec("UNSTRUCTURED_LANGUAGES", "unstructured_languages", "readers",
          "Unstructured languages", "str", DEFAULT_UNSTRUCTURED_LANGUAGES,
          requires_rebuild=True, gui_section="ingest", reload_runtime=True,
          validate_fn=_validate_nonempty),
    _spec("MINERU_TIER", "mineru_tier", "readers", "MinerU tier", "str",
          DEFAULT_MINERU_TIER, requires_rebuild=True, gui_section="ingest",
          reload_runtime=True, validate_fn=_validate_nonempty),
    _spec("MINERU_OCR_MODE", "mineru_ocr_mode", "readers", "MinerU OCR mode", "str",
          DEFAULT_MINERU_OCR_MODE, requires_rebuild=True, gui_section="ingest",
          reload_runtime=True, validate_fn=_validate_nonempty),
    _spec("MINERU_IMAGE_DIR", "mineru_image_dir", "readers",
          "MinerU image dir (blank = scratch)", "str", "",
          requires_rebuild=True, gui_section="ingest", reload_runtime=True),
    _spec("COMPARE_ALL_READERS", "compare_all_readers", "ingest",
          "Compare every enabled PDF reader (off = tiered)", "bool", "false",
          gui_section="ingest", gui_widget="checkbox",
          reload_runtime=True),
    _spec("TABLE_CAPABLE_READERS", "table_capable_readers", "readers",
          "Readers used for compare escalation", "csv",
          DEFAULT_TABLE_CAPABLE_READERS, gui_section="ingest",
          reload_runtime=True, validate_fn=_validate_table_capable),
    _spec("ALLOW_EXTERNAL_CALLS", "allow_external_calls", "paths",
          "Allow unpinned readers to download models", "bool", "false", gui_section="paths",
          gui_widget="checkbox", reload_runtime=True),
    _spec("EMBEDDING_REFRESH", "embedding_refresh", "paths",
          "Retired: use `aleo-mill models install`", "bool", "false", gui_section="paths",
          gui_widget="checkbox", reload_runtime=True),
    _spec("LLM_TEMPERATURE", "llm_temperature", "llm", "LLM temperature", "float",
          str(DEFAULT_LLM_TEMPERATURE), gui_section="llm",
          validate_fn=lambda v: _validate_float(v, minimum=0.0)),
    _spec("LLM_MAX_TOKENS", "llm_max_tokens", "llm", "LLM max tokens", "int",
          str(DEFAULT_LLM_MAX_TOKENS), gui_section="llm",
          validate_fn=lambda v: _validate_int(v, minimum=1)),
    _spec("CONTEXT_WINDOW", "context_window", "llm", "Context window (blank = auto)",
          "int", "", gui_section="llm", validate_fn=_validate_context_window),
    _spec("MILL_LLM_STAGES", "llm_stages", "llm", "Opt-in LLM stages", "csv", "none",
          gui_section="llm", gui_widget="stages", validate_fn=_validate_llm_stages),
)

SPEC_BY_KEY: dict[str, ConfigSpec] = {spec.env_key: spec for spec in CONFIG_SPECS}
SPEC_BY_ATTR: dict[str, ConfigSpec] = {spec.attr: spec for spec in CONFIG_SPECS}

def spec_for(key: str) -> ConfigSpec:
    spec = SPEC_BY_KEY.get(key) or SPEC_BY_KEY.get(key.upper())
    if spec is None:
        raise ValueError(f"Unknown config key {key!r}")
    return spec


def format_spec_value(settings: Settings, spec: ConfigSpec) -> str:
    value = getattr(settings, spec.attr)
    if spec.kind == "bool":
        return "true" if value else "false"
    if spec.kind == "path":
        return str(value)
    if spec.attr == "reranker_model":
        return "none" if not value else str(value)
    if spec.attr == "pdf_reader_fallback":
        return "none" if not value else str(value)
    if spec.attr == "llm_stages":
        return _csv(value) if value else "none"
    if spec.attr == "context_packs":
        return _csv(value) if value else "none"
    if spec.kind == "csv":
        return _csv(value)
    if value is None:
        return ""
    return str(value)


def redact_spec_value(spec: ConfigSpec, value: str) -> str:
    if spec.secret and value != "local":
        return "***"
    return value


def spec_is_overridden(settings: Settings, spec: ConfigSpec) -> bool:
    current = format_spec_value(settings, spec)
    if spec.kind == "path":
        return current != str(_path_from_raw(spec.default, spec.default))
    return current != spec.default


def _chunk_pair_from_map(env_map: dict[str, str]) -> tuple[int, int] | None:
    try:
        size = int(str(env_map.get("CHUNK_SIZE", str(DEFAULT_CHUNK_SIZE))).strip())
        overlap = int(str(env_map.get("CHUNK_OVERLAP", str(DEFAULT_CHUNK_OVERLAP))).strip())
    except (TypeError, ValueError):
        return None
    return size, overlap


def _validate_candidate_chunks(
    env_map: dict[str, str],
    updated_keys: set[str] | frozenset[str],
) -> None:
    pair = _chunk_pair_from_map(env_map)
    touching = {"CHUNK_SIZE", "CHUNK_OVERLAP"} & set(updated_keys)
    if pair is None:
        if touching:
            raise ValueError("CHUNK_SIZE and CHUNK_OVERLAP must be integers")
        return
    _validate_chunk_pair(*pair)


def effective_env(
    *,
    dotenv_path: Path | None = None,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """`.env` values, then the process environment, then `overrides` (last wins).

    Reads only; `os.environ` is never modified.
    """
    merged = _dotenv_file_map(dotenv_path or default_dotenv_path())
    merged.update(os.environ)
    if overrides:
        merged.update(overrides)
    return merged


def env_value(key: str, *, dotenv_path: Path | None = None) -> str | None:
    """One effective setting (process environment over `.env`) without exporting it."""
    raw = os.environ.get(key)
    if raw is not None:
        return raw
    return _dotenv_file_map(dotenv_path or default_dotenv_path()).get(key)


def _validated_loaded(spec: ConfigSpec, raw: str | None) -> str:
    text = spec.default if raw is None else str(raw)
    try:
        return spec.validate(text)
    except ValueError as exc:
        message = str(exc)
        if spec.env_key in message:
            raise
        raise ValueError(f"{spec.env_key}: {exc}") from exc


def _parse_loaded(spec: ConfigSpec, raw: str | None) -> Any:
    validated = _validated_loaded(spec, raw)
    if spec.attr == "openai_base_url":
        return validated.strip() or spec.default
    if spec.attr == "llm_model":
        return validated.strip() or spec.default
    if spec.attr == "reranker_model":
        return _parse_reranker_model(validated)
    if spec.attr == "pdf_reader_fallback":
        return parse_pdf_reader_fallback(validated)
    if spec.attr == "context_window":
        return _parse_context_window(validated)
    if spec.attr == "llm_stages":
        return parse_llm_stages(validated)
    if spec.kind == "path":
        return _path_from_raw(validated, spec.default)
    if spec.kind == "bool":
        return validated == "true"
    if spec.kind == "csv" and spec.attr in {"readers", "readers_disable"}:
        return parse_reader_ids(validated)
    if spec.attr == "pdf_reader_preference":
        return parse_pdf_reader_preference(validated)
    if spec.attr == "table_capable_readers":
        return parse_table_capable_readers(validated)
    if spec.kind == "int":
        return int(validated)
    if spec.kind == "float":
        return float(validated)
    return validated


def _settings_from_raw(
    raw_for: Callable[[ConfigSpec], str | None],
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    language_raw = None
    context_raw = None
    for spec in CONFIG_SPECS:
        raw = raw_for(spec)
        if spec.attr == "language_packs":
            language_raw = _validated_loaded(spec, raw)
            continue
        if spec.attr == "context_packs":
            context_raw = _validated_loaded(spec, raw)
            continue
        values[spec.attr] = _parse_loaded(spec, raw)
    language_packs, context_packs = _parse_packs(language_raw, context_raw)
    values["language_packs"] = language_packs
    values["context_packs"] = context_packs
    _validate_chunk_pair(values["chunk_size"], values["chunk_overlap"])
    require_local_lance_dir(values["lance_dir"])
    return values


def load_settings(
    *,
    dotenv_path: Path | None = None,
    overrides: Mapping[str, str] | None = None,
) -> Settings:
    """Load Settings from `.env`, the process environment and defaults.

    Offline — no chat/network calls — and non-mutating: `.env` values are
    merged under the shell environment without exporting them. `overrides`
    win over both.
    """
    env_map = effective_env(dotenv_path=dotenv_path, overrides=overrides)
    values = _settings_from_raw(lambda spec: env_map.get(spec.env_key))
    values["llm_thinking_budget"] = thinking_budget_for(values["llm_model"])
    return Settings(**values)


def load_file_settings_from_map(env_map: dict[str, str]) -> Settings:
    """Build Settings from a dotenv key map, ignoring process env."""

    def raw_for(spec: ConfigSpec) -> str | None:
        return env_map.get(spec.env_key)

    values = _settings_from_raw(raw_for)
    values["llm_thinking_budget"] = thinking_budget_for(values["llm_model"])
    return Settings(**values)


def load_file_settings(*, dotenv_path: Path | None = None) -> Settings:
    """Load Settings from the dotenv file only. Process env overlays are ignored."""
    path = dotenv_path or default_dotenv_path()
    return load_file_settings_from_map(_dotenv_file_map(path))


def _merged_parsed(current: Settings, updates: dict[str, str]) -> dict[str, str]:
    merged = {spec.env_key: format_spec_value(current, spec) for spec in CONFIG_SPECS}
    merged.update(updates)
    return merged


def _normalize_updates(updates: dict[str, str]) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for key, value in updates.items():
        spec = spec_for(key)
        try:
            normalized[spec.env_key] = spec.validate(value)
        except ValueError as exc:
            raise ValueError(f"{spec.env_key}: {exc}") from exc
    return normalized


def _validate_chunk_pair(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"CHUNK_OVERLAP ({chunk_overlap}) must be < CHUNK_SIZE ({chunk_size})"
        )


def validate_config_updates(
    current: Settings,
    updates: dict[str, str],
) -> tuple[dict[str, str], list[str]]:
    """Validate env updates. Returns normalized values and keys that need rebuild."""
    if not updates:
        return {}, []
    normalized = _normalize_updates(updates)

    merged = _merged_parsed(current, normalized)
    _validate_chunk_pair(int(merged["CHUNK_SIZE"]), int(merged["CHUNK_OVERLAP"]))

    rebuild: list[str] = []
    for key, value in normalized.items():
        spec = SPEC_BY_KEY[key]
        current_value = format_spec_value(current, spec)
        if spec.requires_rebuild and value != current_value:
            rebuild.append(key)
    return normalized, rebuild


def validate_saved_config_updates(
    updates: dict[str, str],
    *,
    dotenv_path: Path | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Validate updates against the dotenv file as it will be written."""
    path = dotenv_path or default_dotenv_path()
    if not updates:
        return {}, []
    normalized = _normalize_updates(updates)
    candidate_map = _dotenv_file_map(path)
    candidate_map.update(normalized)
    _validate_candidate_chunks(candidate_map, set(normalized))

    rebuild: list[str] = []
    try:
        current = load_file_settings(dotenv_path=path)
    except (TypeError, ValueError):
        current = None
    for key, value in normalized.items():
        spec = SPEC_BY_KEY[key]
        if not spec.requires_rebuild:
            continue
        if current is None or format_spec_value(current, spec) != value:
            rebuild.append(key)
    return normalized, rebuild


def config_keys_changed(
    configured: Settings,
    normalized: dict[str, str],
) -> list[str]:
    """Keys whose saved values differ from the configured (unresolved) settings."""
    changed: list[str] = []
    for key, val in normalized.items():
        spec = spec_for(key)
        if spec.kind == "path":
            incoming = str(_path_from_raw(val, spec.default))
            if str(getattr(configured, spec.attr)) != incoming:
                changed.append(key)
            continue
        if format_spec_value(configured, spec) != val:
            changed.append(key)
    return changed


def reset_env_values(
    keys: list[str] | tuple[str, ...] | None = None,
    *,
    all_tuning: bool = False,
    dotenv_path: Path | None = None,
) -> dict[str, str]:
    """Write CONFIG_SPECS defaults for the given keys (or all non-path tuning keys)."""
    if all_tuning and keys:
        raise ValueError("config reset accepts KEY [KEY ...] or --all, not both")
    if all_tuning:
        chosen = [
            spec.env_key
            for spec in CONFIG_SPECS
            if spec.kind != "path" and not spec.secret
        ]
    else:
        if not keys:
            raise ValueError("config reset requires KEY [KEY ...] or --all")
        chosen = [spec_for(key).env_key for key in keys]
    updates = {key: SPEC_BY_KEY[key].default for key in chosen}
    path = dotenv_path or default_dotenv_path()
    normalized = _normalize_updates(updates)
    candidate = _dotenv_file_map(path)
    candidate.update(normalized)
    _validate_candidate_chunks(candidate, set(normalized))
    save_env_values(normalized, dotenv_path=path)
    return normalized


def apply_query_overrides(settings: Settings, **overrides: Any) -> Settings:
    """Return a Settings copy with non-None query-time overrides, validated."""
    updates: dict[str, Any] = {}
    for attr, value in overrides.items():
        if value is None:
            continue
        if attr not in QUERY_OVERRIDE_BOUNDS:
            raise ValueError(f"Unknown query override {attr!r}")
        spec = SPEC_BY_ATTR[attr]
        if isinstance(value, bool):
            raise ValueError(f"{attr} must be a number, got {value!r}")
        try:
            validated = spec.validate(str(value))
        except ValueError as exc:
            raise ValueError(f"{attr}: {exc}") from exc
        updates[attr] = int(validated) if spec.kind == "int" else float(validated)
    if not updates:
        return settings
    return replace(settings, **updates)


def runtime_reload_needed(changed_keys: list[str] | tuple[str, ...]) -> bool:
    return any(SPEC_BY_KEY[key].reload_runtime for key in changed_keys if key in SPEC_BY_KEY)


@dataclass(frozen=True)
class ChatProbe:
    """Result of checking the configured local chat endpoint."""

    ok: bool
    base_url: str
    reachable: bool
    auth_ok: bool
    served_model: str | None
    settings: Settings | None  # resolved copy when ok (auto model filled in)
    error: str | None = None


class EndpointPolicyError(ValueError):
    """An LLM URL that Mill refuses to contact."""


def check_endpoint_url(url: str, *, allow_remote: bool = False) -> str:
    """Return `url` stripped, or raise `EndpointPolicyError`.

    Only `http`/`https`, no `user:pass@`. Unless `allow_remote`, the host must be
    `localhost` or a literal loopback IP; other names are rejected without a DNS
    lookup so a rebinding resolver cannot redirect the check.
    """
    text = str(url or "").strip()
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        raise EndpointPolicyError(f"LLM URL contains whitespace or control characters: {text!r}")
    try:
        parts = urlsplit(text)
        parts.port
        httpx.URL(text)
    except (ValueError, httpx.InvalidURL) as exc:
        raise EndpointPolicyError(f"invalid LLM URL {text!r}: {exc}") from None
    if parts.scheme not in {"http", "https"}:
        raise EndpointPolicyError(f"LLM URL must use http or https, got {text!r}")
    if "@" in parts.netloc:
        raise EndpointPolicyError("LLM URL must not embed credentials (user:pass@host)")
    host = parts.hostname
    if not host:
        raise EndpointPolicyError(f"LLM URL has no host: {text!r}")
    if allow_remote or host == "localhost":
        return text
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise EndpointPolicyError(
            f"LLM host {host!r} is not loopback; set LLM_ALLOW_REMOTE=true to allow it"
        )
    return text


def check_llm_endpoint(url: str, settings: Settings) -> str:
    """`check_endpoint_url` under the settings' `LLM_ALLOW_REMOTE` policy."""
    return check_endpoint_url(url, allow_remote=settings.llm_allow_remote)


def local_http_client(
    timeout: float,
    *,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
    """HTTP client for LLM probes: no proxy/netrc from the environment, no redirects."""
    return httpx.Client(
        timeout=timeout,
        trust_env=False,
        follow_redirects=False,
        transport=transport,
    )


def llm_http_client(*, transport: Any = None) -> DefaultHttpxClient:
    """HTTP client for the OpenAI SDK with the same proxy and redirect policy."""
    return DefaultHttpxClient(trust_env=False, follow_redirects=False, transport=transport)


# The OpenAI SDK refuses an empty key; this placeholder carries no credential.
_SDK_PLACEHOLDER_KEY = "local"


def sdk_api_key(api_key: str) -> str:
    return api_key or _SDK_PLACEHOLDER_KEY


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def models_url(openai_base_url: str) -> str:
    """`openai_base_url` already ends in `/v1`."""
    return openai_base_url.rstrip("/") + "/models"


def ping_openai_base_url(
    openai_base_url: str,
    *,
    timeout: float = 2.0,
    allow_remote: bool = False,
) -> bool:
    url = check_endpoint_url(openai_base_url, allow_remote=allow_remote)
    try:
        with local_http_client(timeout) as client:
            client.get(url)
        return True
    except httpx.RequestError:
        return False


def check_bearer_token_valid(
    openai_base_url: str,
    bearer_token: str,
    *,
    timeout: float = 2.0,
    allow_remote: bool = False,
) -> bool:
    """True when GET {base}/models answers 200. An empty token sends no header."""
    url = check_endpoint_url(openai_base_url, allow_remote=allow_remote)
    try:
        with local_http_client(timeout) as client:
            response = client.get(models_url(url), headers=_auth_headers(bearer_token))
        return response.status_code == 200
    except httpx.RequestError:
        return False


def fetch_served_model_id(
    openai_base_url: str,
    api_key: str,
    *,
    timeout: float = 5.0,
    allow_remote: bool = False,
) -> str:
    """Model id from GET {base}/models. Prefer `data[0].id`, else `models[0]`."""
    url = check_endpoint_url(openai_base_url, allow_remote=allow_remote)
    with local_http_client(timeout) as client:
        response = client.get(models_url(url), headers=_auth_headers(api_key))
    response.raise_for_status()
    body = response.json()
    entries = body.get("data") if isinstance(body, dict) else None
    if not entries and isinstance(body, dict):
        entries = body.get("models")
    if not entries:
        raise RuntimeError(f"No model ids at {models_url(openai_base_url)}")
    first = entries[0]
    model_id = first.get("id") if isinstance(first, dict) else first
    if not model_id:
        raise RuntimeError(f"No model id at {models_url(openai_base_url)}")
    return str(model_id)


def find_reachable_openai_base_url(
    ports: tuple[int, ...] = COMMON_CHAT_PORTS,
    *,
    timeout: float = 0.5,
) -> str | None:
    """Try a short list of loopback ports without credentials. None if none answer."""
    for port in ports:
        try:
            url = check_endpoint_url(f"http://127.0.0.1:{port}/v1")
            with local_http_client(timeout) as client:
                client.get(models_url(url))
            return url
        except (EndpointPolicyError, httpx.RequestError):
            continue
    return None


def endpoint_test_settings(
    saved: Settings,
    url: str,
    model: str,
    *,
    allow_remote: bool | None = None,
) -> tuple[Settings, bool]:
    """Settings to probe a form URL with, and whether a saved key was withheld.

    The saved key goes only to the saved URL; any other URL is probed without a token.
    `allow_remote` is the form's `LLM_ALLOW_REMOTE` value; None keeps the saved one.
    """
    url = url.strip()
    model = model.strip() or "auto"
    remote = saved.llm_allow_remote if allow_remote is None else allow_remote
    probe = replace(saved, llm_model=model, llm_allow_remote=remote)
    if url.rstrip("/") == saved.openai_base_url.strip().rstrip("/"):
        return probe, False
    return replace(probe, openai_base_url=url, openai_api_key=""), bool(saved.openai_api_key)


def probe_chat(
    settings: Settings,
    *,
    discover: bool = False,
) -> ChatProbe:
    """Check configured chat URL (and optionally discover a common local port).

    On success, returns settings with `llm_model` resolved when it was `auto`,
    and thinking budget recomputed for that id. A discovered URL never receives
    the configured API key; its resolved settings carry an empty key.
    """
    base_url = settings.openai_base_url
    api_key = settings.openai_api_key
    allow_remote = settings.llm_allow_remote
    try:
        check_endpoint_url(base_url, allow_remote=allow_remote)
    except EndpointPolicyError as exc:
        return ChatProbe(
            ok=False,
            base_url=base_url,
            reachable=False,
            auth_ok=False,
            served_model=None,
            settings=None,
            error=str(exc),
        )
    if not ping_openai_base_url(base_url, allow_remote=allow_remote):
        if not discover:
            return ChatProbe(
                ok=False,
                base_url=base_url,
                reachable=False,
                auth_ok=False,
                served_model=None,
                settings=None,
                error=f"Chat server not reachable at {base_url}",
            )
        found = find_reachable_openai_base_url()
        if found is None:
            return ChatProbe(
                ok=False,
                base_url=base_url,
                reachable=False,
                auth_ok=False,
                served_model=None,
                settings=None,
                error=f"Chat server not reachable at {base_url}; no common local port answered",
            )
        base_url = found
        api_key = ""

    if not check_bearer_token_valid(base_url, api_key, allow_remote=allow_remote):
        return ChatProbe(
            ok=False,
            base_url=base_url,
            reachable=True,
            auth_ok=False,
            served_model=None,
            settings=None,
            error=f"Auth failed for {models_url(base_url)}",
        )

    try:
        served = fetch_served_model_id(base_url, api_key, allow_remote=allow_remote)
    except Exception as exc:
        return ChatProbe(
            ok=False,
            base_url=base_url,
            reachable=True,
            auth_ok=True,
            served_model=None,
            settings=None,
            error=str(exc),
        )

    model = settings.llm_model
    if not model or model.strip().lower() == "auto":
        model = served

    resolved = replace(
        settings,
        openai_base_url=base_url,
        openai_api_key=api_key,
        llm_model=model,
        llm_thinking_budget=thinking_budget_for(model),
    )
    return ChatProbe(
        ok=True,
        base_url=base_url,
        reachable=True,
        auth_ok=True,
        served_model=served,
        settings=resolved,
        error=None,
    )


def load_thinking_budgets(path: Path | None = None) -> dict[str, int]:
    """Model id to reasoning-token cap. `-1` means that model is uncapped."""
    path = path or ROOT / "config" / "thinking_budgets.yaml"
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be a model id mapped to a token budget")
    return {str(model): int(budget) for model, budget in raw.items()}


def thinking_budget_for(model: str, budgets: dict[str, int] | None = None) -> int | None:
    """Cap for `model`, or None when this model has no cap."""
    table = load_thinking_budgets() if budgets is None else budgets
    budget = table.get(model)
    if budget is None or budget < 0:
        return None
    return budget
