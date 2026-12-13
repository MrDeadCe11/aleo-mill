"""Shared app startup: load settings → Mill → optional warmup.

GUI and CLI both enter here so one-shot and interactive tools share one boot path.
"""

from __future__ import annotations

from collections.abc import Callable

from mill.config import Settings, load_settings
from mill.runtime import Mill, WarmupReport

StatusFn = Callable[[str], None]


def open_mill(
    settings: Settings | None = None,
    *,
    warmup: bool = True,
    chat: bool | None = None,
    embeddings: bool = True,
    index: bool = True,
    reranker: bool | None = None,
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
            reranker=reranker,
            discover_chat=discover_chat,
            on_status=on_status,
        )
    return mill, report
