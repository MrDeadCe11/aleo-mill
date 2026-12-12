"""Retrieve + answer.

Order of implementation:
1. retrieve() only — vector top-k plus exact-token hits, no LLM (docs/PLAN.md step 5)
2. ask() — retrieve, build grounded prompt, call llm.chat, cite sources (step 6)

Refuse when context is insufficient or the question is site-specific and absent
from the corpus (see evals/questions.jsonl refuse-* entries).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aleo_mill.config import Settings
from aleo_mill.embeddings import LocalEmbeddings
from aleo_mill.ingest import corpus_coverage, format_coverage, ingest
import re

import chromadb
from chromadb.config import Settings as ChromaSettings

from aleo_mill.llm import chat
from aleo_mill.prompts import ANSWER_SYSTEM

SYSTEM_PROMPT = ANSWER_SYSTEM


@dataclass
class Answer:
    question: str
    answer: str
    contexts: list[Any]  # replace Any with your document/chunk type

# 1910.147 and 50-00-0. Add an equipment-tag pattern when a site doc has one.
IDENTIFIERS = re.compile(r"\b\d{3,4}\.\d{1,4}\b|\b\d{2,7}-\d{2}-\d\b")

# Commands to index files. These never go to the chat model.
CORPUS_INGEST = re.compile(
    r"^(?:please\s+)?(?:can you\s+)?"
    r"(?:ingest|re-?ingest|rebuild|reindex)"
    r"(?:\s+the)?(?:\s+(?:whole|missing|remaining|new))?"
    r"(?:\s+(?:corpus|index|files|everything|all))?"
    r"\s*\.?$",
    re.IGNORECASE,
)
CORPUS_REBUILD = re.compile(r"\b(?:rebuild|re-?ingest|reindex)\b", re.IGNORECASE)

# Questions about the index itself, not about a document in it.
CORPUS_STATUS = re.compile(
    r"how much.{0,40}(corpus|ingested|index)"
    r"|haven'?t been ingested"
    r"|have not been ingested"
    r"|not been ingested"
    r"|not ingested"
    r"|missing from the (index|corpus)"
    r"|files that have(n'?t| not) been",
    re.IGNORECASE,
)

def get_collection(settings: Settings) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(settings.chroma_dir), settings=(ChromaSettings(anonymized_telemetry=False)))
    return client.get_or_create_collection(settings.collection_name)

def cosine_from_distance(distance: float, space: str) -> float:
    """Similarity in [-1, 1]. Chroma's default space is squared L2."""
    if space == "cosine":
        return 1.0 - distance
    if space == "ip":
        return distance
    return 1.0 - (distance / 2.0)

def retrieve(settings: Settings, question: str) -> list[dict]:
    emb = LocalEmbeddings(settings)
    collection = get_collection(settings)
    space = ((collection.metadata or {}).get("hnsw:space")) or "l2"
    qvec = emb.embed_query(question)
    result = collection.query(query_embeddings=[qvec], n_results=settings.top_k)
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
        hits.append({
            "id": cid,
            "text": doc,
            "metadata": meta or {},
            "distance": dist,
            "cosine": cosine,
        })
    for token in IDENTIFIERS.findall(question):
        found = collection.get(where_document={"$contains": token}, include=["documents", "metadatas"])
        for cid, doc, meta in zip(found["ids"], found["documents"] or [], found["metadatas"] or []):
            if cid in seen or not doc:
                continue
            seen.add(cid)
            hits.append({"id": cid, "text": doc, "metadata": meta or {}, "distance": None})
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

def ask(
    settings: Settings,
    question: str,
    on_status: Callable[[str], None] | None = None,
) -> Answer:
    def status(text: str) -> None:
        if on_status is not None:
            on_status(text)

    if CORPUS_INGEST.match(question.strip()):
        rebuild = CORPUS_REBUILD.search(question) is not None
        written = ingest(settings, rebuild=rebuild, on_status=status)
        coverage = corpus_coverage(
            settings.raw_docs_dir,
            settings.chroma_dir,
            settings.collection_name,
        )
        verb = "Rebuilt" if rebuild else "Ingested"
        return Answer(
            question=question,
            answer=f"{verb} the corpus. Wrote {written} chunks.\n{format_coverage(coverage)}",
            contexts=[],
        )

    if CORPUS_STATUS.search(question):
        status("Checking the index…")
        coverage = corpus_coverage(
            settings.raw_docs_dir,
            settings.chroma_dir,
            settings.collection_name,
        )
        return Answer(
            question=question,
            answer=format_coverage(coverage),
            contexts=[],
        )

    status("Searching the corpus…")
    hits = retrieve(settings, question)
    status(f"Found {len(hits)} passages.")
    status("Writing an answer…")
    context = format_context(hits)
    user = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer from context only:"
    text = chat(settings, SYSTEM_PROMPT, user)
    text = text.rstrip() + format_references(hits)
    return Answer(question=question, answer=text, contexts=hits)
