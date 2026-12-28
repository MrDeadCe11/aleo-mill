"""Local embeddings — vectors must not leave the machine.

The model id is `Settings.embedding_model`. Prove with a tiny similarity
check (docs/PLAN.md step 3): `uv run python -m grain.embeddings`.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from grain.procenv import apply_offline_env
from mill.config import Settings, load_settings


def refresh_refused(name: str) -> RuntimeError:
    return RuntimeError(
        f"EMBEDDING_REFRESH=true would download {name}, but ALLOW_EXTERNAL_CALLS=false. "
        "Allow external calls or turn refresh off."
    )


def cache_miss(name: str) -> RuntimeError:
    return RuntimeError(
        f"{name} is not in the local Hugging Face cache and ALLOW_EXTERNAL_CALLS=false. "
        "Set ALLOW_EXTERNAL_CALLS=true and load it once to download it."
    )


def load_embedding_model(name: str, *, allow_download: bool, refresh: bool) -> SentenceTransformer:
    """Load `name` from the Hugging Face cache. Download only on a miss, or when `refresh` is set.

    With `allow_download` off, nothing is downloaded: Hugging Face is forced offline,
    and refresh and a cache miss both raise.
    """
    apply_offline_env(allow_download)
    if refresh and not allow_download:
        raise refresh_refused(name)
    if not refresh:
        try:
            return SentenceTransformer(name, local_files_only=True)
        except OSError:
            if not allow_download:
                raise cache_miss(name) from None
    return SentenceTransformer(name, local_files_only=False)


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