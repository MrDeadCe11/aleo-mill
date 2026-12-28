"""Local embeddings — vectors must not leave the machine.

The model id is `Settings.embedding_model`, one of the models pinned in
`mill/models/pins.json`, loaded from the verified local store. Prove with a tiny similarity
check (docs/PLAN.md step 3): `uv run python -m grain.embeddings`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from grain.procenv import apply_offline_env
from mill.config import Settings, load_settings
from mill.models import model_path

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def pinned_model_path(name: str, role: str, *, allow_external_calls: bool, refresh: bool) -> str:
    """Verified local folder for `name`. Nothing is downloaded, whatever the settings."""
    apply_offline_env(allow_external_calls)
    if refresh:
        raise RuntimeError(
            "EMBEDDING_REFRESH=true is no longer supported: models are pinned and only "
            "`aleo-mill models install` downloads them. Set it to false."
        )
    return str(model_path(name, role))


def load_embedding_model(
    name: str, *, allow_external_calls: bool, refresh: bool
) -> SentenceTransformer:
    path = pinned_model_path(
        name, "embedding", allow_external_calls=allow_external_calls, refresh=refresh
    )
    # The model stack reads telemetry switches at import time.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(path, local_files_only=True)


class LocalEmbeddings:
    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.embedding_model
        self.model = load_embedding_model(
            self.model_name,
            allow_external_calls=settings.allow_external_calls,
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