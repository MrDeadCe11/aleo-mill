"""Conversation session on top of a warmed Mill.

One Session per chat window / interactive CLI. Mill owns heavy resources;
Session owns turn history and pending clarification so the next user reply
can resume instead of starting cold.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from mill.ask import Answer
from mill.runtime import Mill

StatusFn = Callable[[str], None]


@dataclass
class PendingClarify:
    """State retained after a clarify outcome until the user answers."""

    question: str
    clarification: str
    gap: str = ""
    kept: list[str] = field(default_factory=list)


@dataclass
class TurnRecord:
    question: str
    answer: str
    outcome: str


class Session:
    """Ask through Mill; remember clarifications across turns."""

    def __init__(self, mill: Mill) -> None:
        self.mill = mill
        self.history: list[TurnRecord] = []
        self.pending: PendingClarify | None = None

    @property
    def settings(self):
        return self.mill.settings

    def clear_pending(self) -> None:
        self.pending = None

    def ask(
        self,
        question: str,
        on_status: StatusFn | None = None,
        *,
        write_run: bool = True,
    ) -> Answer:
        text = question.strip()
        if not text:
            raise ValueError("question is empty")

        if self.pending is not None:
            pending = self.pending
            self.pending = None
            text = (
                f"{pending.question}\n"
                f"(Clarification: {pending.clarification} → {text})"
            )

        result = self.mill.ask(text, on_status=on_status, write_run=write_run)
        self.history.append(
            TurnRecord(
                question=question.strip(),
                answer=result.answer,
                outcome=result.outcome,
            )
        )
        if result.outcome == "clarify":
            gap = ""
            kept: list[str] = []
            if result.run:
                path = result.run.get("decision_path") or []
                if path:
                    gap = str(path[-1].get("gap") or "")
                kept = list(result.run.get("kept") or [])
            self.pending = PendingClarify(
                question=result.question,
                clarification=result.answer.strip(),
                gap=gap,
                kept=kept,
            )
        return result
