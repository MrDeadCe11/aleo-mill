"""Local embeddings — vectors must not leave the machine.

The model id is `Settings.embedding_model`. Prove with a tiny similarity
check (docs/PLAN.md step 3): `uv run python -m aleo_mill.embeddings`.
"""
from __future__ import annotations

import os

import numpy as np
from sentence_transformers import SentenceTransformer

from aleo_mill.config import Settings, load_settings


def _hub_offline(offline: bool) -> None:
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        return
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)


def load_embedding_model(name: str, *, allow_download: bool, refresh: bool) -> SentenceTransformer:
    """Load `name` from the Hugging Face cache. Download only on a miss, or when `refresh` is set."""
    if not refresh:
        _hub_offline(True)
        try:
            return SentenceTransformer(name, local_files_only=True)
        except OSError:
            if not allow_download:
                raise RuntimeError(
                    f"{name} is not in the local Hugging Face cache. "
                    "Set ALLOW_EXTERNAL_CALLS=true and load it once, "
                    "or set EMBEDDING_REFRESH=true to download it now."
                ) from None
    _hub_offline(False)
    model = SentenceTransformer(name, local_files_only=False)
    _hub_offline(True)
    return model


class LocalEmbeddings:
    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.embedding_model
        self.model = load_embedding_model(
            self.model_name,
            allow_download=settings.allow_external_calls,
            refresh=settings.embedding_refresh,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()



if __name__ == "__main__":
    emb = LocalEmbeddings(load_settings())
    a, b, c = emb.embed_documents([
        "lockout tagout energy isolation",
        "control of hazardous energy LOTO",
        "bloodborne pathogens needle stick",
    ])
    cos = lambda x, y: float(np.dot(x, y))  # already normalized
    print(emb.model_name, cos(a, b), cos(a, c))  # first cosine should be higher