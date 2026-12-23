"""Load named system prompts from systemprompts.md."""

from __future__ import annotations

from pathlib import Path

_PROMPTS_PATH = Path(__file__).parent / "systemprompts.md"


def load_prompts(path: Path | None = None) -> dict[str, str]:
    """Split `## name` sections into a name → prompt map."""
    text = (path or _PROMPTS_PATH).read_text(encoding="utf-8")
    prompts: dict[str, str] = {}
    name: str | None = None
    lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if name is not None:
                prompts[name] = "\n".join(lines).strip()
            name = line[3:].strip()
            lines = []
            continue
        if name is not None:
            lines.append(line)
    if name is not None:
        prompts[name] = "\n".join(lines).strip()
    return prompts


_PROMPTS = load_prompts()

ASSESS_SYSTEM = _PROMPTS["assess"]
REWRITE_SYSTEM = _PROMPTS["rewrite"]
READER_SELECT_SYSTEM = _PROMPTS["reader_select"]
