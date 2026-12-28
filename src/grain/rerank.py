"""Local cross-encoder reranker — scores (query, passage) pairs on-box."""

from __future__ import annotations

from typing import TYPE_CHECKING

from grain.embeddings import pinned_model_path
from mill.config import Settings

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


def load_reranker_model(name: str, *, allow_external_calls: bool, refresh: bool) -> CrossEncoder:
    path = pinned_model_path(
        name, "reranker", allow_external_calls=allow_external_calls, refresh=refresh
    )
    # As with the embedder, apply telemetry settings before the first import.
    from sentence_transformers import CrossEncoder

    return CrossEncoder(path, local_files_only=True)


class LocalReranker:
    def __init__(self, settings: Settings) -> None:
        if not settings.reranker_model:
            raise ValueError("reranker_model is not configured")
        self.model_name = settings.reranker_model
        self.model = load_reranker_model(
            self.model_name,
            allow_external_calls=settings.allow_external_calls,
            refresh=settings.embedding_refresh,
        )

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Return relevance scores (logits) for each text against `query`."""
        if not texts:
            return []
        pairs = [(query, text) for text in texts]
        raw = self.model.predict(pairs)
        return [float(x) for x in raw]
