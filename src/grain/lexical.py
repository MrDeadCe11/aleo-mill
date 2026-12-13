"""In-memory Okapi BM25 index over the Chroma collection (no extra dependencies).

Catches exact acronyms, codes, machine names, and jargon that dense embeddings miss.
Built once per Mill runtime and reset after a corpus rebuild.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

_STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "by",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "what",
        "which",
        "who",
        "when",
        "where",
        "why",
        "how",
        "can",
        "could",
        "should",
        "would",
        "will",
        "may",
        "might",
        "must",
        "this",
        "that",
        "these",
        "those",
        "my",
        "our",
        "your",
        "we",
        "you",
        "they",
        "it",
        "its",
        "about",
        "into",
        "not",
        "no",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, keeping 2+ char acronyms and numbers."""
    return [
        tok
        for tok in re.findall(r"[a-z0-9]+", text.casefold())
        if len(tok) >= 2 and tok not in _STOP
    ]


class LexicalIndex:
    """Okapi BM25 over stored chunks."""

    def __init__(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.ids = ids
        self.documents = documents
        self.metadatas = metadatas
        self.k1 = k1
        self.b = b
        self.n_docs = len(ids)
        self._doc_lens: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = {}
        total_len = 0
        for idx, doc in enumerate(documents):
            tokens = tokenize(doc or "")
            length = len(tokens)
            self._doc_lens.append(length)
            total_len += length
            for term, tf in Counter(tokens).items():
                self._postings.setdefault(term, []).append((idx, tf))
        self._avgdl = (total_len / self.n_docs) if self.n_docs else 1.0

    @classmethod
    def from_collection(cls, collection: Any) -> LexicalIndex:
        found = collection.get(include=["documents", "metadatas"])
        ids = list(found.get("ids") or [])
        docs = list(found.get("documents") or [])
        metas = [m or {} for m in (found.get("metadatas") or [])]
        return cls(ids, docs, metas)

    def search(self, query: str, *, k: int = 10) -> list[dict[str, Any]]:
        if not self.n_docs or k <= 0:
            return []
        q_terms = list(dict.fromkeys(tokenize(query)))
        if not q_terms:
            return []
        scores: dict[int, float] = {}
        for term in q_terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for idx, tf in postings:
                dl = self._doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                scores[idx] = scores.get(idx, 0.0) + idf * (tf * (self.k1 + 1.0) / denom)
        if not scores:
            return []
        top = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
        hits: list[dict[str, Any]] = []
        for idx, score in top:
            doc = self.documents[idx]
            if not doc:
                continue
            hits.append(
                {
                    "id": self.ids[idx],
                    "text": doc,
                    "metadata": self.metadatas[idx],
                    "distance": None,
                    "bm25": score,
                }
            )
        return hits
