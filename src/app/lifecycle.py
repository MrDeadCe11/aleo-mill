"""Shared app startup: load settings → Mill → optional warmup → Session.

GUI and CLI both enter here so one-shot and interactive clients share the path.
"""

from __future__ import annotations

from collections.abc import Callable

from mill.config import Settings, load_settings
from mill.runtime import Mill, WarmupReport
from mill.session import Session

StatusFn = Callable[[str], None]


def open_mill(
    settings: Settings | None = None,
    *,
    warmup: bool = True,
    chat: bool = True,
    embeddings: bool = True,
    index: bool = True,
    discover_chat: bool = False,
    on_status: StatusFn | None = None,
) -> tuple[Mill, WarmupReport | None]:
    """Build a Mill from settings. When `warmup` is true, load requested resources."""
    mill = Mill(settings if settings is not None else load_settings())
    report: WarmupReport | None = None
    if warmup:
        report = mill.warmup(
            chat=chat,
            embeddings=embeddings,
            index=index,
            discover_chat=discover_chat,
            on_status=on_status,
        )
    return mill, report


def open_session(
    settings: Settings | None = None,
    *,
    warmup: bool = True,
    chat: bool = True,
    embeddings: bool = True,
    index: bool = True,
    discover_chat: bool = False,
    on_status: StatusFn | None = None,
) -> tuple[Session, WarmupReport | None]:
    """Warm a Mill and wrap it in a Session for multi-turn chat."""
    mill, report = open_mill(
        settings,
        warmup=warmup,
        chat=chat,
        embeddings=embeddings,
        index=index,
        discover_chat=discover_chat,
        on_status=on_status,
    )
    return Session(mill), report
