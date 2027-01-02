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
    roots = None
    if settings is not None:
        try:
            from grain.store.corpus import bound_corpus_roots

            roots = bound_corpus_roots(settings)  # type: ignore[arg-type]
        except Exception:
            roots = None
    if _looks_like_source_key(raw):
        from grain.store.corpus import (
            DEFAULT_ROOT_ID,
            CorpusError,
            parse_source_key,
            source_key_to_path,
        )

        bound = roots or {DEFAULT_ROOT_ID: Path(raw_docs_dir)}
        try:
            root_id, _rel = parse_source_key(raw)
            candidate = source_key_to_path(raw, bound, require_available=False)
            contain_root = Path(bound[root_id])
        except (CorpusError, KeyError) as exc:
            raise FileNotFoundError(f"document not found: {raw}") from exc
        try:
            if not Path(contain_root).is_dir():
                raise FileNotFoundError(f"corpus root is unavailable: {root_id}")
        except OSError as exc:
            raise FileNotFoundError(f"corpus root is unavailable: {root_id}") from exc
    else:
        if not candidate.is_absolute():
            if ".." in candidate.parts:
                raise FileNotFoundError(f"document not found: {raw}")
            search_roots: list[Path] = []
            preferred = Path(raw_docs_dir)
            bound_roots = [Path(root) for root in (roots or {}).values()]
            try:
                preferred_resolved = preferred.resolve()
            except OSError:
                preferred_resolved = preferred
            bound_resolved = []
            for root in bound_roots:
                try:
                    bound_resolved.append(root.resolve())
                except OSError:
                    bound_resolved.append(root)
            seen_roots: set[Path] = set()
            if preferred_resolved in bound_resolved or not bound_roots:
                search_roots.append(preferred)
                seen_roots.add(preferred_resolved)
            for root, resolved_root in zip(bound_roots, bound_resolved):
                if resolved_root in seen_roots:
                    continue
                search_roots.append(root)
                seen_roots.add(resolved_root)
            matches: list[tuple[Path, Path]] = []
            for root in search_roots:
                trial = Path(root) / candidate
                contained = resolve_under_root(trial, root)
                if contained is not None and contained.is_file():
                    matches.append((contained, Path(root)))
            if len(matches) > 1:
                try:
                    preferred_match = matches[0][1].resolve() == preferred_resolved
                except OSError:
                    preferred_match = matches[0][1] == preferred
                if not preferred_match:
                    raise FileNotFoundError(f"document path is ambiguous: {raw}")
            if matches:
                candidate, contain_root = matches[0]
            else:
                candidate = raw_docs_dir / candidate
        root_id = ""
        if roots:
            if candidate.is_absolute():
                for rid, root in roots.items():
                    root_path = Path(root)
                    try:
                        candidate.resolve(strict=False).relative_to(
                            root_path.resolve(strict=False)
                        )
                    except (OSError, ValueError):
                        try:
                            candidate.relative_to(root_path)
                        except ValueError:
                            continue
                    root_id = rid
                    contain_root = root_path
                    break
            if not root_id:
                try:
                    from grain.store.corpus import path_to_source_key

                    key = path_to_source_key(candidate, roots)
                    root_id = key.split(":", 1)[0]
                    contain_root = Path(roots[root_id])
                except Exception:
                    pass
        if root_id:
            try:
                if not Path(contain_root).is_dir():
                    raise FileNotFoundError(f"corpus root is unavailable: {root_id}")
            except OSError as exc:
                raise FileNotFoundError(f"corpus root is unavailable: {root_id}") from exc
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
