"""Open a corpus document from a query citation."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from grain.hygiene import resolve_under_root
from grain.procenv import child_env


def corpus_doc_path(path: str | Path, raw_docs_dir: Path) -> Path:
    """Return the resolved corpus file, or raise if it is missing or outside the corpus."""
    raw = str(path or "").strip()
    if not raw or raw == "?":
        raise FileNotFoundError("citation has no document path")
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = raw_docs_dir / candidate
    resolved = resolve_under_root(candidate, raw_docs_dir)
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError(f"document not found: {raw}")
    return resolved


def document_uri(path: str | Path, page: int | None = None) -> str:
    """file:// URI, with a PDF page fragment when `page` is set."""
    resolved = Path(path).resolve()
    uri = resolved.as_uri()
    if page is not None and resolved.suffix.lower() == ".pdf":
        uri = f"{uri}#page={int(page)}"
    return uri


def osc8_link(label: str, uri: str) -> str:
    """Terminal hyperlink. Plain label if the stream cannot show OSC 8."""
    return f"\033]8;;{uri}\033\\{label}\033]8;;\033\\"


def open_command(path: Path, page: int | None = None) -> list[str]:
    """Argv that opens `path`, jumping to a PDF page when the viewer supports it."""
    if path.suffix.lower() == ".pdf":
        papers = shutil.which("papers")
        if papers:
            cmd = [papers]
            if page is not None:
                cmd.extend(["--page-index", str(int(page))])
            cmd.append(str(path))
            return cmd
    opener = shutil.which("xdg-open") or shutil.which("open")
    if not opener:
        raise RuntimeError("no document opener found (xdg-open)")
    return [opener, str(path)]


def open_corpus_doc(
    path: str | Path,
    raw_docs_dir: Path,
    page: int | None = None,
) -> Path:
    """Open the cited corpus document. Return the resolved path."""
    resolved = corpus_doc_path(path, raw_docs_dir)
    subprocess.Popen(
        open_command(resolved, page),
        env=child_env("desktop"),
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return resolved
