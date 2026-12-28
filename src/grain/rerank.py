"""Local cross-encoder reranker — scores (query, passage) pairs on-box."""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from grain.embeddings import cache_miss, refresh_refused
from grain.procenv import apply_offline_env
from mill.config import Settings


def load_reranker_model(
    name: str,
    *,
    allow_download: bool,
    refresh: bool,
) -> CrossEncoder:
    """Load `name` from the local HF cache. Download only on miss or refresh.

    With `allow_download` off, nothing is downloaded: Hugging Face is forced offline,
    and refresh and a cache miss both raise.
    """
    apply_offline_env(allow_download)
    if refresh and not allow_download:
        raise refresh_refused(name)
    if not refresh:
        try:
            return CrossEncoder(name, local_files_only=True)
        except OSError:
            if not allow_download:
                raise cache_miss(name) from None
    return CrossEncoder(name, local_files_only=False)


class LocalReranker:
    def __init__(self, settings: Settings) -> None:
        if not settings.reranker_model:
            raise ValueError("reranker_model is not configured")
        self.model_name = settings.reranker_model
        self.model = load_reranker_model(
            self.model_name,
            allow_download=settings.allow_external_calls,
            refresh=settings.embedding_refresh,
        )

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Return relevance scores (logits) for each text against `query`."""
        if not texts:
            return []
        pairs = [(query, text) for text in texts]
        raw = self.model.predict(pairs)
        return [float(x) for x in raw]
