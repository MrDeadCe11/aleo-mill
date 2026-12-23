"""Structured progress events for CLI bars and GUI meters."""

from __future__ import annotations

import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Progress:
    current: int
    total: int
    message: str
    stage: str = ""

    @property
    def fraction(self) -> float:
        if self.total <= 0:
            return 0.0
        return min(1.0, max(0.0, self.current / self.total))

    @property
    def percent(self) -> int:
        return int(round(self.fraction * 100))

    def label(self) -> str:
        head = f"{self.stage} · " if self.stage else ""
        if self.total > 0:
            return f"{head}{self.current}/{self.total} · {self.message}"
        return f"{head}{self.message}"


ProgressFn = Callable[[Progress], None]
StatusFn = Callable[[str], None]


def notify(
    on_status: StatusFn | None,
    on_progress: ProgressFn | None,
    *,
    current: int,
    total: int,
    message: str,
    stage: str = "",
) -> None:
    event = Progress(current=current, total=total, message=message, stage=stage)
    if on_progress is not None:
        on_progress(event)
        return
    if on_status is not None:
        on_status(message)


def format_bar(progress: Progress, *, width: int = 28) -> str:
    filled = int(round(progress.fraction * width))
    filled = min(width, max(0, filled))
    bar = "█" * filled + "░" * (width - filled)
    return f"{progress.label()}  [{bar}] {progress.percent:3d}%"


class CliProgress:
    """In-place stderr bar on a TTY; plain status lines otherwise."""

    def __init__(self, stream=None) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._active = False

    def status(self, text: str) -> None:
        if self.tty and self._active:
            return
        print(text, file=self.stream)

    def progress(self, event: Progress) -> None:
        if not self.tty:
            print(event.label(), file=self.stream)
            return
        self._active = True
        cols = shutil.get_terminal_size((100, 20)).columns
        line = format_bar(event)
        if len(line) > cols:
            line = line[: max(0, cols - 1)]
        self.stream.write("\r" + line.ljust(cols))
        self.stream.flush()
        if event.total > 0 and event.current >= event.total:
            self.close()

    def close(self) -> None:
        if self.tty and self._active:
            self.stream.write("\n")
            self.stream.flush()
        self._active = False
