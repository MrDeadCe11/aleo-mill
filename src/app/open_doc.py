"""Open a corpus document from a query citation."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from grain.hygiene import resolve_under_root
from grain.procenv import child_env


def _looks_like_source_key(value: str) -> bool:
    if ":" not in value or value.startswith(("/", ".")):
        return False
    return not Path(value).is_absolute()


def corpus_doc_path(
    path: str | Path,
    raw_docs_dir: Path,
    *,
    settings: object | None = None,
) -> Path:
    """Return the resolved corpus file, or raise if it is missing or outside the corpus."""
    raw = str(path or "").strip()
    if not raw or raw == "?":
        raise FileNotFoundError("citation has no document path")
    candidate = Path(raw)
    contain_root = Path(raw_docs_dir)
    if _looks_like_source_key(raw):
        from grain.store.corpus import (
            DEFAULT_ROOT_ID,
            CorpusError,
            bound_corpus_roots,
            parse_source_key,
            source_key_to_path,
        )

        roots = (
            bound_corpus_roots(settings)  # type: ignore[arg-type]
            if settings is not None
            else {DEFAULT_ROOT_ID: Path(raw_docs_dir)}
        )
        try:
            root_id, _rel = parse_source_key(raw)
            candidate = source_key_to_path(raw, roots)
            contain_root = Path(roots[root_id])
        except (CorpusError, KeyError) as exc:
            raise FileNotFoundError(f"document not found: {raw}") from exc
    elif not candidate.is_absolute():
        candidate = raw_docs_dir / candidate
    resolved = resolve_under_root(candidate, contain_root)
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
