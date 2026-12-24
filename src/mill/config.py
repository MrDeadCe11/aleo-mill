"""Settings from environment / `.env`, plus optional chat probes for doctor.

`load_settings()` is offline: env, YAML tables, paths. No network.
Reachability, auth, and `LLM_MODEL=auto` resolution belong to `probe_chat`
(doctor / Mill warmup), not settings load.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import os
import httpx
import yaml
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:8888/v1"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_STORE_BACKEND = "lance"
VALID_STORE_BACKENDS = frozenset({"lance"})
DEFAULT_INGEST_BATCH_SIZE = 128
DEFAULT_FILTER_MIN_SCORE = 0.2
# Short list for optional discovery — never a 10k–65k port scan.
COMMON_CHAT_PORTS = (8888, 8000, 8080, 11434, 1234, 5000)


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
    reranker_top_n: int = 4
    reranker_min_score: float = -4.0
    llm_stages: tuple[str, ...] = ()  # opt-in: "rewrite", "assess"
    store_backend: str = DEFAULT_STORE_BACKEND  # registered in grain.store.open_store
    lance_dir: Path = ROOT / "data" / "processed" / "lance"
    ingest_batch_size: int = DEFAULT_INGEST_BATCH_SIZE
    retrieve_max_per_source: int = 3  # 0 disables per-source diversity cap
    ingest_max_file_bytes: int = 0  # 0 = no cap; else fail oversized files explicitly
    language_packs: tuple[str, ...] = ("en",)  # grain.packs language ids
    context_packs: tuple[str, ...] = ("base",)  # domain packs added via CONTEXT_PACKS
    readers: tuple[str, ...] = ()  # empty = all registered; else allow-list
    readers_disable: tuple[str, ...] = ()
    pdf_reader_fallback: str = "pypdf"
    filter_min_score: float = DEFAULT_FILTER_MIN_SCORE
    reader_timeout_s: int = 0  # ingest and compare; 0 disables the deadline

    @property
    def store_dir(self) -> Path:
        return self.lance_dir


VALID_LLM_STAGES = frozenset({"rewrite", "assess"})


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


def save_env_values(
    updates: dict[str, str],
    *,
    dotenv_path: Path | None = None,
) -> Path:
    """Update or append KEY=VALUE lines in `.env` while preserving comments/other keys."""
    path = dotenv_path or (ROOT / ".env")
    existing = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    remaining = dict(updates)
    out: list[str] = []
    for line in existing:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            out.append(line)
            continue
        key, _ = stripped.split("=", 1)
        key = key.strip()
        if key in remaining:
            out.append(f"{key}={remaining.pop(key)}")
        else:
            out.append(line)
    for key, val in remaining.items():
        out.append(f"{key}={val}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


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


def models_url(openai_base_url: str) -> str:
    """`openai_base_url` already ends in `/v1`."""
    return openai_base_url.rstrip("/") + "/models"


def ping_openai_base_url(openai_base_url: str, *, timeout: float = 2.0) -> bool:
    try:
        httpx.get(openai_base_url, timeout=timeout)
        return True
    except httpx.RequestError:
        return False


def check_bearer_token_valid(
    openai_base_url: str,
    bearer_token: str,
    *,
    timeout: float = 2.0,
) -> bool:
    if not bearer_token:
        return False
    try:
        response = httpx.get(
            models_url(openai_base_url),
            headers={"Authorization": f"Bearer {bearer_token}"},
            timeout=timeout,
        )
        return response.status_code == 200
    except httpx.RequestError:
        return False


def fetch_served_model_id(
    openai_base_url: str,
    api_key: str,
    *,
    timeout: float = 5.0,
) -> str:
    """Model id from GET {base}/models. Prefer `data[0].id`, else `models[0]`."""
    response = httpx.get(
        models_url(openai_base_url),
        headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        timeout=timeout,
    )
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
    """Try a short list of local ports. Returns None if none answer."""
    for port in ports:
        url = f"http://127.0.0.1:{port}/v1"
        client = OpenAI(base_url=url, api_key="local", timeout=timeout, max_retries=0)
        try:
            client.models.list()
            return url
        except APIStatusError:
            return url
        except APIConnectionError:
            continue
    return None


def probe_chat(
    settings: Settings,
    *,
    discover: bool = False,
) -> ChatProbe:
    """Check configured chat URL (and optionally discover a common local port).

    On success, returns settings with `llm_model` resolved when it was `auto`,
    and thinking budget recomputed for that id.
    """
    base_url = settings.openai_base_url
    if not ping_openai_base_url(base_url):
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

    if not check_bearer_token_valid(base_url, settings.openai_api_key):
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
        served = fetch_served_model_id(base_url, settings.openai_api_key)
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


def _env_flag(key: str, default: str) -> bool:
    return os.getenv(key, default).strip().lower() in {"1", "true", "yes", "on"}


def _path_from_env(key: str, default: str) -> Path:
    value = Path(os.getenv(key, default))
    return value if value.is_absolute() else ROOT / value


def load_settings(*, dotenv_path: Path | None = None) -> Settings:
    """Load Settings from `.env` + defaults. Offline — no chat/network calls."""
    load_dotenv(dotenv_path or (ROOT / ".env"))

    openai_base_url = (os.getenv("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL).strip()
    openai_api_key = os.getenv("OPENAI_API_KEY", "local")
    raw_model = os.getenv("LLM_MODEL")
    llm_model = (raw_model or "auto").strip() or "auto"

    raw_backend = os.getenv("STORE_BACKEND", DEFAULT_STORE_BACKEND).strip().lower()
    if raw_backend not in VALID_STORE_BACKENDS:
        raise ValueError(
            f"Unsupported STORE_BACKEND={raw_backend!r} "
            f"(expected one of {sorted(VALID_STORE_BACKENDS)})"
        )

    language_packs, context_packs = _parse_packs_and_activate(
        os.getenv("LANGUAGE_PACKS", "en"),
        os.getenv("CONTEXT_PACKS", "base"),
    )

    return Settings(
        openai_base_url=openai_base_url,
        openai_api_key=openai_api_key,
        llm_model=llm_model,
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        raw_docs_dir=_path_from_env("RAW_DOCS_DIR", "data/raw"),
        lance_dir=_path_from_env("LANCE_DIR", "data/processed/lance"),
        store_backend=raw_backend,
        collection_name=os.getenv("COLLECTION_NAME", "corpus"),
        top_k=int(os.getenv("TOP_K", "10")),
        min_cosine=float(os.getenv("MIN_COSINE", "0.25")),
        filter_min_score=float(os.getenv("FILTER_MIN_SCORE", str(DEFAULT_FILTER_MIN_SCORE))),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        ingest_batch_size=max(
            1,
            min(1024, int(os.getenv("INGEST_BATCH_SIZE", str(DEFAULT_INGEST_BATCH_SIZE)))),
        ),
        retrieve_max_per_source=max(
            0, int(os.getenv("RETRIEVE_MAX_PER_SOURCE", "3"))
        ),
        ingest_max_file_bytes=max(
            0, int(os.getenv("INGEST_MAX_FILE_BYTES", "0"))
        ),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "512")),
        llm_thinking_budget=thinking_budget_for(llm_model),
        context_window=(
            int(raw_window)
            if (raw_window := os.getenv("CONTEXT_WINDOW")) and raw_window.strip()
            else None
        ),
        allow_external_calls=_env_flag("ALLOW_EXTERNAL_CALLS", "true"),
        embedding_refresh=_env_flag("EMBEDDING_REFRESH", "false"),
        reranker_model=(
            None
            if (raw_rr := os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL).strip()).lower()
            in {"", "none", "off", "false"}
            else raw_rr
        ),
        reranker_top_n=int(os.getenv("RERANKER_TOP_N", "4")),
        reranker_min_score=float(os.getenv("RERANKER_MIN_SCORE", "-4.0")),
        llm_stages=parse_llm_stages(os.getenv("MILL_LLM_STAGES", "")),
        language_packs=language_packs,
        context_packs=context_packs,
        readers=parse_reader_ids(os.getenv("READERS", "")),
        readers_disable=parse_reader_ids(os.getenv("READERS_DISABLE", "")),
        reader_timeout_s=max(0, int(os.getenv("READER_TIMEOUT_S", "0"))),
        pdf_reader_fallback=parse_pdf_reader_fallback(os.getenv("PDF_READER_FALLBACK")),
    )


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


def parse_pdf_reader_fallback(raw: str | None) -> str:
    """Unset → pypdf. Empty / none / off / false → no fallback."""
    if raw is None:
        return "pypdf"
    cleaned = str(raw).strip().lower()
    if cleaned in {"", "none", "off", "false", "0"}:
        return ""
    return cleaned


def _parse_packs_and_activate(
    language_raw: str | None,
    context_raw: str | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    from grain.packs import activate, parse_context_packs, parse_language_packs

    languages = parse_language_packs(language_raw)
    contexts = parse_context_packs(context_raw)
    activate(languages, contexts)
    return languages, contexts
