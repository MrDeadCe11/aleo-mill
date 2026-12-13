"""Ask façade: corpus commands stay direct; questions go through the graph."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from grain.ingest import corpus_coverage, format_coverage, ingest
from mill.config import Settings

if TYPE_CHECKING:
    from mill.runtime import Mill


@dataclass
class Answer:
    question: str
    answer: str
    contexts: list[Any] = field(default_factory=list)  # full hits only when requested
    outcome: str = "ready"  # ready | partial | refuse | clarify
    kept_ids: list[str] = field(default_factory=list)  # durable span ids
    run: dict[str, Any] | None = field(default=None, repr=False)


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


def ask(
    settings: Settings,
    question: str,
    on_status: Callable[[str], None] | None = None,
    *,
    mill: Mill | None = None,
    write_run: bool = True,
) -> Answer:
    """Answer one question. Prefer a warmed `mill` so resources are reused."""
    from mill.graph import run_turn
    from mill.runs import append_run

    if mill is not None:
        settings = mill.settings

    def status(text: str) -> None:
        if on_status is not None:
            on_status(text)

    if CORPUS_INGEST.match(question.strip()):
        rebuild = CORPUS_REBUILD.search(question) is not None
        emb = mill.embeddings if mill is not None else None
        written = ingest(
            settings,
            rebuild=rebuild,
            on_status=status,
            embeddings=emb,
        )
        if mill is not None and rebuild:
            mill.reset_index_handle()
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
            outcome="ready",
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
            outcome="ready",
        )

    result = run_turn(settings, question, on_status=on_status, mill=mill)
    if write_run and result.run is not None:
        append_run(result.run)
    return result
