"""Per-turn evidence store: chunk hits and short span handles.

Graph state carries IDs only. Source text and citations come back through
resolve_span.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from grain.hygiene import (
    DEFAULT_ROLE_PENALTY_NOISE,
    DEFAULT_ROLE_PENALTY_TABLE,
    infer_role,
    role_penalty,
    tokenize,
)
from grain.packs import ActiveHygiene
from mill.config import DEFAULT_FILTER_MIN_SCORE, DEFAULT_FILTER_OVERLAP_WEIGHT


@dataclass(frozen=True)
class Span:
    chunk_id: str
    start: int  # inclusive character offset in the stored chunk text
    end: int  # exclusive


@dataclass
class EvidenceStore:
    chunks: dict[str, dict] = field(default_factory=dict)
    spans: dict[str, Span] = field(default_factory=dict)
    _next: int = 1

    def add_hits(self, hits: list[dict]) -> list[str]:
        """Index new hits as whole-chunk spans. Return short IDs in hit order."""
        new_ids: list[str] = []
        for hit in hits:
            chunk_id = str(hit["id"])
            text = hit.get("text") or ""
            if not text:
                continue
            self.chunks[chunk_id] = hit
            already = next(
                (
                    sid
                    for sid, span in self.spans.items()
                    if span.chunk_id == chunk_id and span.start == 0 and span.end == len(text)
                ),
                None,
            )
            if already is not None:
                if already not in new_ids:
                    new_ids.append(already)
                continue
            sid = f"E{self._next}"
            self._next += 1
            self.spans[sid] = Span(chunk_id=chunk_id, start=0, end=len(text))
            new_ids.append(sid)
        return new_ids


def passage_label(hit: dict) -> str:
    """Filename and PDF page for one hit. `page` is already 1-based."""
    meta = hit.get("metadata") or {}
    name = Path(str(meta.get("source") or "?")).name
    page = meta.get("page")
    if page is None:
        return name
    return f"{name} p.{int(page)}"


def resolve_span(span: Span, chunks: dict[str, dict]) -> tuple[str, str]:
    """Exact quote and citation label for one span."""
    hit = chunks[span.chunk_id]
    text = hit["text"]
    if not 0 <= span.start < span.end <= len(text):
        raise ValueError("span outside source chunk")
    return text[span.start:span.end], passage_label(hit)


def search_query(question: str, intent: str) -> str:
    """Strip conversational framing so embedder and reranker see the actual topic."""
    q = question.strip()
    if intent == "jsa":
        jsa_patterns = [
            r"(?:write|draft|create|make|put|include).{0,40}"
            r"(?:jsa|jha|job safety analysis|job hazard analysis)\s+(?:for|about|on)\s+(.+)",
            r"(?:jsa|jha|job safety analysis|job hazard analysis)\s+(?:for|about|on)\s+(.+)",
            r"what should i (?:write|put|include).{0,40}(?:jsa|jha).{0,20}(?:for|about|on)\s+(.+)",
        ]
        for pattern in jsa_patterns:
            match = re.search(pattern, q, re.IGNORECASE)
            if match:
                return match.group(1).strip(" ?.!")
    conversational = [
        r"^(?:what\s+(?:info|information|docs|documents|guidance|details|stuff)\s+do\s+(?:we|you)\s+have\s+(?:about|on|for|regarding))\s+(.+)",
        r"^(?:what\s+do\s+(?:we|you)\s+have\s+(?:about|on|for|regarding))\s+(.+)",
        r"^(?:do\s+(?:we|you)\s+have\s+(?:anything|any\s+info|any\s+information|any\s+docs)\s+(?:about|on|for|regarding))\s+(.+)",
        r"^(?:tell\s+me\s+(?:everything\s+)?about|find\s+(?:info|information|everything)\s+(?:about|on))\s+(.+)",
    ]
    for pattern in conversational:
        match = re.search(pattern, q, re.IGNORECASE)
        if match:
            stripped = match.group(1).strip(" ?.!")
            if stripped:
                return stripped
    return q


def detect_intent(question: str) -> str:
    q = question.strip()
    if re.search(
        r"\bwhat is (?:a |an )?(?:jsa|jha|job safety analysis|job hazard analysis)\b",
        q,
        re.I,
    ):
        return "qa"
    if re.search(r"\b(?:jsa|jha|job safety analysis|job hazard analysis)\b", q, re.I) and re.search(
        r"\b(?:write|draft|create|make|for|about|outline|include)\b",
        q,
        re.I,
    ):
        return "jsa"
    if re.search(r"\b(?:procedure|sop|step[- ]by[- ]step)\b", q, re.I):
        return "procedure"
    return "qa"


def format_offered(store: EvidenceStore, ids: list[str]) -> str:
    blocks: list[str] = []
    for sid in ids:
        span = store.spans[sid]
        quote, label = resolve_span(span, store.chunks)
        blocks.append(f"[{sid}] source={label}\n{quote}")
    return "\n\n".join(blocks)


def cited_bullet(sid: str, store: EvidenceStore) -> str:
    quote, label = resolve_span(store.spans[sid], store.chunks)
    return f"- {quote} [source: {label}]"


def references_for(store: EvidenceStore, ids: list[str]) -> str:
    labels: list[str] = []
    for sid in ids:
        try:
            _, label = resolve_span(store.spans[sid], store.chunks)
        except (KeyError, ValueError):
            continue
        if label not in labels:
            labels.append(label)
    if not labels:
        return ""
    return "\n\nReferences:\n" + "\n".join(f"- {label}" for label in labels)


def hits_for_ids(store: EvidenceStore, ids: list[str]) -> list[dict]:
    """Original retrieve hits for kept spans, in selection order, deduped by chunk."""
    out: list[dict] = []
    seen: set[str] = set()
    for sid in ids:
        span = store.spans.get(sid)
        if span is None or span.chunk_id in seen:
            continue
        hit = store.chunks.get(span.chunk_id)
        if hit is None:
            continue
        seen.add(span.chunk_id)
        out.append(hit)
    return out


def query_terms(query: str, hygiene: ActiveHygiene | None = None) -> set[str]:
    """Query tokens after pack stopwords + pack query_stopwords."""
    from grain.packs import resolve_hygiene

    hyg = resolve_hygiene(hygiene)
    extra = hyg.query_stopwords
    return {
        token
        for token in tokenize(query, hyg)
        if len(token) > 2 and token not in extra
    }


def _bm25_unit(score: float) -> float:
    """Map an unbounded BM25 score into (0, 1)."""
    raw = max(0.0, float(score))
    return raw / (raw + 1.0)


def filter_score(
    sid: str,
    store: EvidenceStore,
    query: str,
    *,
    terms: set[str] | None = None,
    overlap_weight: float = DEFAULT_FILTER_OVERLAP_WEIGHT,
    table_penalty: float = DEFAULT_ROLE_PENALTY_TABLE,
    noise_penalty: float = DEFAULT_ROLE_PENALTY_NOISE,
    hygiene: ActiveHygiene | None = None,
) -> float:
    """Corpus-agnostic candidate score: vector similarity + lexical overlap + role."""
    span = store.spans[sid]
    hit = store.chunks[span.chunk_id]
    text = hit.get("text") or ""
    text_cf = text.casefold()
    meta = hit.get("metadata") or {}
    source = Path(str(meta.get("source") or "")).name.casefold()
    if hit.get("needle"):
        score = 1.0
    elif hit.get("cosine") is not None:
        score = float(hit["cosine"])
    elif hit.get("bm25") is not None:
        score = _bm25_unit(float(hit["bm25"]))
    elif hit.get("distance") is None:
        score = 1.0
    else:
        score = 0.0
    q_terms = query_terms(query, hygiene) if terms is None else terms
    if q_terms:
        score += float(overlap_weight) * (
            sum(1 for t in q_terms if t in text_cf or t in source) / len(q_terms)
        )
    role = str(meta.get("role") or "") or infer_role(text, hygiene)
    return score * role_penalty(
        role, table_penalty=table_penalty, noise_penalty=noise_penalty
    )


def filter_candidates(
    ids: list[str],
    store: EvidenceStore,
    query: str,
    *,
    limit: int = 6,
    min_score: float = DEFAULT_FILTER_MIN_SCORE,
    overlap_weight: float = DEFAULT_FILTER_OVERLAP_WEIGHT,
    table_penalty: float = DEFAULT_ROLE_PENALTY_TABLE,
    noise_penalty: float = DEFAULT_ROLE_PENALTY_NOISE,
    truncated: list[str] | None = None,
    hygiene: ActiveHygiene | None = None,
) -> list[str]:
    """Rank candidates by score and drop anything below min_score (fail closed)."""
    if not ids:
        return []
    terms = query_terms(query, hygiene)
    ranked = sorted(
        (
            (
                filter_score(
                    sid,
                    store,
                    query,
                    terms=terms,
                    overlap_weight=overlap_weight,
                    table_penalty=table_penalty,
                    noise_penalty=noise_penalty,
                    hygiene=hygiene,
                ),
                sid,
            )
            for sid in ids
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    kept = [sid for score, sid in ranked if score >= min_score]
    if truncated is not None and len(kept) > limit:
        truncated.append("filter_precap")
    return kept[:limit]
