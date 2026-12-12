"""Pack evidence IDs into a prompt that fits the served model's window.

Token counting here is provisional: characters / 4. Replace with the
serving tokenizer and chat template when available. Until a model has a
known window, do not send an unchecked prompt.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from aleo_mill.config import ROOT, Settings


@dataclass(frozen=True)
class ContextProfile:
    window: int
    completion_reserve: int


def load_context_windows(path: Path | None = None) -> dict[str, int]:
    path = path or ROOT / "config" / "context_windows.yaml"
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must map model id to window size")
    return {str(model): int(size) for model, size in raw.items()}


def context_profile_for(settings: Settings, windows: dict[str, int] | None = None) -> ContextProfile | None:
    """Window for the served model, or None when capacity is unknown."""
    table = load_context_windows() if windows is None else windows
    window = settings.context_window
    if window is None:
        window = table.get(settings.llm_model)
    if window is None or window <= 0:
        return None
    reserve = max(settings.llm_max_tokens, 1)
    if settings.llm_thinking_budget is not None:
        reserve = max(reserve, settings.llm_thinking_budget)
    # Keep a small margin for role wrappers the char estimate misses.
    reserve = min(window - 1, reserve + 64)
    return ContextProfile(window=window, completion_reserve=reserve)


def estimate_tokens(text: str) -> int:
    """Conservative stand-in until the server tokenizer is wired."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def count_messages(messages: list[dict[str, str]]) -> int:
    total = 0
    for message in messages:
        total += estimate_tokens(message.get("role", ""))
        total += estimate_tokens(message.get("content", ""))
        total += 4  # role/template overhead per message
    return total + 2  # generation prefix


def pack(
    ids: list[str],
    make_messages: Callable[[list[str]], list[dict[str, str]]],
    count_request: Callable[[list[dict[str, str]]], int],
    window: int,
    completion_reserve: int,
) -> list[str]:
    """Add whole evidence units until the next one would exceed the budget."""
    room = window - completion_reserve
    if count_request(make_messages([])) > room:
        raise ValueError("fixed request exceeds input budget")
    offered: list[str] = []
    for sid in ids:
        trial = [*offered, sid]
        if count_request(make_messages(trial)) <= room:
            offered = trial
    return offered
