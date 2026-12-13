"""Vector top-k plus exact-token hits. No LLM."""

from __future__ import annotations

import re
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from grain.embeddings import LocalEmbeddings
from grain.lexical import LexicalIndex
from mill.config import Settings

# 1910.147 and 50-00-0. Add an equipment-tag pattern when a site doc has one.
IDENTIFIERS = re.compile(r"\b\d{3,4}\.\d{1,4}\b|\b\d{2,7}-\d{2}-\d\b")


def get_collection(settings: Settings) -> chromadb.Collection:
    client = chromadb.PersistentClient(
        path=str(settings.chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(settings.collection_name)


def cosine_from_distance(distance: float, space: str) -> float:
    """Similarity in [-1, 1]. Chroma's default space is squared L2."""
    if space == "cosine":
        return 1.0 - distance
    if space == "ip":
        return distance
    return 1.0 - (distance / 2.0)


def retrieve(
    settings: Settings,
    question: str,
    *,
    k: int | None = None,
    embeddings: LocalEmbeddings | None = None,
    collection: chromadb.Collection | None = None,
    lexical: LexicalIndex | None = None,
) -> list[dict]:
    """Hybrid retrieval: vector top-k + BM25 lexical top-k + exact-token hits.

    Pass warmed `embeddings` / `collection` / `lexical` from a Mill runtime to
    avoid reloading models or rebuilding the inverted index per call.
    """
    emb = embeddings if embeddings is not None else LocalEmbeddings(settings)
    coll = collection if collection is not None else get_collection(settings)
    space = ((coll.metadata or {}).get("hnsw:space")) or "l2"
    qvec = emb.embed_query(question)
    n_results = k if k is not None else settings.top_k
    result = coll.query(query_embeddings=[qvec], n_results=n_results)
    hits = []
    seen = set()
    for doc, meta, dist, cid in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
        result["ids"][0],
    ):
        if not doc or dist is None:
            continue
        cosine = cosine_from_distance(dist, space)
        if cosine < settings.min_cosine:
            continue
        seen.add(cid)
        hits.append(
            {
                "id": cid,
                "text": doc,
                "metadata": meta or {},
                "distance": dist,
                "cosine": cosine,
            }
        )
    lex = lexical if lexical is not None else LexicalIndex.from_collection(coll)
    for hit in lex.search(question, k=n_results):
        cid = hit["id"]
        if cid in seen:
            continue
        seen.add(cid)
        hits.append(hit)
    for token in IDENTIFIERS.findall(question):
        found = coll.get(
            where_document={"$contains": token},
            include=["documents", "metadatas"],
        )
        for cid, doc, meta in zip(
            found["ids"], found["documents"] or [], found["metadatas"] or []
        ):
            if cid in seen or not doc:
                continue
            seen.add(cid)
            hits.append(
                {
                    "id": cid,
                    "text": doc,
                    "metadata": meta or {},
                    "distance": None,
                }
            )
    return hits


def passage_label(hit: dict) -> str:
    """Filename and PDF page for one hit. `page` is already 1-based."""
    meta = hit.get("metadata") or {}
    name = Path(str(meta.get("source") or "?")).name
    page = meta.get("page")
    if page is None:
        return name
    return f"{name} p.{int(page)}"


def format_context(hits: list[dict]) -> str:
    blocks = []
    for i, hit in enumerate(hits, 1):
        blocks.append(f"[{i}] source={passage_label(hit)}\n{hit['text']}")
    return "\n\n".join(blocks)


def format_references(hits: list[dict]) -> str:
    """Every passage the answer was allowed to use, in retrieval order."""
    labels: list[str] = []
    for hit in hits:
        label = passage_label(hit)
        if label not in labels:
            labels.append(label)
    if not labels:
        return ""
    lines = "\n".join(f"- {label}" for label in labels)
    return f"\n\nReferences:\n{lines}"
