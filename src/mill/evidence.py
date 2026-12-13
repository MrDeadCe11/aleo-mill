"""Per-turn evidence store: chunk hits and short span handles.

Graph state carries IDs only. Source text and citations come back through
resolve_span.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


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
    """What to embed. For a JSA draft, search the task, not the form name."""
    q = question.strip()
    if intent != "jsa":
        return q
    patterns = [
        r"(?:write|draft|create|make|put|include).{0,40}"
        r"(?:jsa|jha|job safety analysis|job hazard analysis)\s+(?:for|about|on)\s+(.+)",
        r"(?:jsa|jha|job safety analysis|job hazard analysis)\s+(?:for|about|on)\s+(.+)",
        r"what should i (?:write|put|include).{0,40}(?:jsa|jha).{0,20}(?:for|about|on)\s+(.+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, q, re.IGNORECASE)
        if match:
            return match.group(1).strip(" ?.!")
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


_STOP = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "for",
    "to",
    "of",
    "in",
    "on",
    "my",
    "our",
    "what",
    "should",
    "write",
    "about",
    "with",
    "from",
    "this",
    "that",
    "jsa",
    "jha",
}


def query_terms(query: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", query.casefold())
        if len(token) > 2 and token not in _STOP
    }


def filter_score(sid: str, store: EvidenceStore, query: str) -> float:
    """Higher is better. Used only to shrink candidates before the judge."""
    span = store.spans[sid]
    hit = store.chunks[span.chunk_id]
    text = (hit.get("text") or "").casefold()
    source = Path(str((hit.get("metadata") or {}).get("source") or "")).name.casefold()
    score = float(hit.get("cosine") or 0.0)
    terms = query_terms(query)
    if terms:
        score += 0.55 * (sum(1 for t in terms if t in text or t in source) / len(terms))
    # Cover / front-matter pages.
    if len(text) < 280 and (
        "department of labor" in text
        or "assistant secretary" in text
        or "table of contents" in text
    ):
        score -= 1.2
    # Glossary / code tables with little task overlap.
    if ("glossary" in text[:240] or "code definition" in text[:240] or "codes for first aid" in text[:240]) and not (
        terms & set(re.findall(r"[a-z0-9]+", text[:400]))
    ):
        score -= 0.9
    # Soft topic mismatch: blood task vs confined-space source.
    if "blood" in terms and "confined" in source:
        score -= 1.4
    if "blood" in terms and "bloodborne" in source:
        score += 0.35
    return score


def filter_candidates(
    ids: list[str],
    store: EvidenceStore,
    query: str,
    *,
    limit: int = 6,
    min_score: float = 0.2,
) -> list[str]:
    """Procedural shrink of search hits. Keep order by score, not retrieval order."""
    if not ids:
        return []
    ranked = sorted(
        ((filter_score(sid, store, query), sid) for sid in ids),
        key=lambda item: item[0],
        reverse=True,
    )
    kept = [sid for score, sid in ranked if score >= min_score][:limit]
    if not kept:
        kept = [sid for _, sid in ranked[: min(2, limit)]]
    return kept


def format_preview(store: EvidenceStore, ids: list[str], max_chars: int = 360) -> str:
    """Short excerpts for the judge prompt."""
    blocks: list[str] = []
    for sid in ids:
        span = store.spans[sid]
        quote, label = resolve_span(span, store.chunks)
        if len(quote) > max_chars:
            quote = quote[: max_chars - 1].rstrip() + "…"
        blocks.append(f"[{sid}] source={label}\n{quote}")
    return "\n\n".join(blocks)
