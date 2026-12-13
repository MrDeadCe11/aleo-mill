"""Local cross-encoder reranker — scores (query, passage) pairs on-box."""

from __future__ import annotations

import os

from sentence_transformers import CrossEncoder

from mill.config import Settings


def _hub_offline(offline: bool) -> None:
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        return
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)


def load_reranker_model(
    name: str,
    *,
    allow_download: bool,
    refresh: bool,
) -> CrossEncoder:
    """Load `name` from the local HF cache. Download only on miss or refresh."""
    if not refresh:
        _hub_offline(True)
        try:
            return CrossEncoder(name, local_files_only=True)
        except OSError:
            if not allow_download:
                raise RuntimeError(
                    f"{name} is not in the local Hugging Face cache. "
                    "Set ALLOW_EXTERNAL_CALLS=true and load it once, "
                    "or set EMBEDDING_REFRESH=true to download it now."
                ) from None
    _hub_offline(False)
    model = CrossEncoder(name, local_files_only=False)
    _hub_offline(True)
    return model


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
