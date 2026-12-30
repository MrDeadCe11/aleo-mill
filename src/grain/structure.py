"""Content-addressed parse cache and compare shadows for corpus flour.

Active parses live under ``corpora/<id>/parse_cache/`` keyed by document
sha256, reader id, and reader config hash. Compare shadows live under
``corpora/<id>/compare_cache/``. Cache files carry ``schema_version: 1`` and
pure MillDocument JSON.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from grain.readers.base import MillDocument
from grain.readers.codec import document_from_dict, document_to_dict
from grain.spans import normalize_source
from grain.store.corpus import (
    DEFAULT_ROOT_ID,
    CorpusError,
    CorpusNotInitialized,
    bound_corpus_id,
    compare_cache_dir,
    ensure_corpus,
    ensure_corpus_dir,
    make_source_key,
    open_state_db_existing,
    parse_cache_dir,
    resolve_corpus_id,
    source_key_for_path,
    state_db_path,
)
from mill.config import Settings

PARSE_CACHE_SCHEMA_VERSION = 1
_STALE_TMP_AGE_S = 3600
_CACHE_NAME_RE = re.compile(r"^([0-9a-f]{64})-(.+)-([0-9a-f]{16})\.json$")


class ParseCacheError(RuntimeError):
    """Parse or compare cache cannot be used."""


def _reader_hash_uses_external(reader_id: str) -> bool:
    """True when this reader's flour can change with allow_external_calls."""
    key = str(reader_id or "").strip().lower()
    if not key:
        return True
    try:
        from grain.readers import get_reader

        reader = get_reader(key)
    except Exception:
        return True
    return bool(getattr(reader, "unpinned_downloads", False))


def reader_cfg_hash(settings: Settings, reader_id: str | None = None) -> str:
    """Stable hash of settings that change one reader's flour."""
    reader = str(reader_id or "").strip().lower()
    payload: dict[str, Any] = {
        "reader_id": reader,
        "reader_timeout_s": settings.reader_timeout_s,
    }
    if _reader_hash_uses_external(reader):
        payload["allow_external_calls"] = bool(settings.allow_external_calls)
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def _normalized_page_prefers(
    page_prefers: dict[int, str] | dict[str, str] | None,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for page, reader in (page_prefers or {}).items():
        rid = str(reader or "").strip().lower()
        if not rid:
            continue
        out[str(int(page))] = rid
    return dict(sorted(out.items(), key=lambda item: int(item[0])))


def parse_cfg_hash(
    settings: Settings,
    reader_id: str | None = None,
    page_prefers: dict[int, str] | dict[str, str] | None = None,
) -> str:
    """Parse-cache config hash, including per-source page prefers when set."""
    prefs = _normalized_page_prefers(page_prefers)
    if not prefs:
        return reader_cfg_hash(settings, reader_id)
    reader = str(reader_id or "").strip().lower()
    payload: dict[str, Any] = {
        "reader_id": reader,
        "reader_timeout_s": settings.reader_timeout_s,
        "page_prefers": prefs,
    }
    if _reader_hash_uses_external(reader):
        payload["allow_external_calls"] = bool(settings.allow_external_calls)
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def _source_page_prefers(
    settings: Settings, source: str | Path
) -> dict[int, str]:
    from grain.readers.review import file_review_for, load_review

    entry = file_review_for(
        load_review(settings), source, raw_docs_dir=settings.raw_docs_dir
    )
    if entry is None:
        return {}
    return {
        int(page): str(decision.prefer).strip().lower()
        for page, decision in entry.pages.items()
        if str(decision.prefer or "").strip()
    }


def parse_cache_key(sha256: str, reader_id: str, cfg_hash: str) -> str:
    digest = str(sha256 or "").strip().lower()
    reader = str(reader_id or "").strip().lower()
    cfg = str(cfg_hash or "").strip().lower()
    if not digest or not reader or not cfg:
        raise ParseCacheError("parse cache key is incomplete")
    return f"{digest}-{reader}-{cfg}"


def structure_root(settings: Settings) -> Path:
    """Write-side parse cache directory. Initializes an empty corpus when needed."""
    corpus_id = ensure_corpus(settings)
    return ensure_corpus_dir(parse_cache_dir(Path(settings.lance_dir), corpus_id))


def _file_sha256(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            while True:
                block = fh.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def list_parse_cache_blobs(settings: Settings) -> tuple[str, ...]:
    """Enumerate parse-cache file stems without creating or rewriting the cache."""
    root = _bound_parse_dir(settings)
    if root is None or not root.is_dir() or root.is_symlink():
        return ()
    found: list[str] = []
    for path in root.iterdir():
        if path.is_symlink() or not path.is_file():
            continue
        if _CACHE_NAME_RE.match(path.name):
            found.append(path.stem)
    return tuple(sorted(found))


def reusable_parse_cache_key(
    settings: Settings,
    sha256: str,
    stored_key: str,
    *,
    source: str | Path | None = None,
    reader_id: str = "",
) -> str:
    """Return `stored_key` only when hash, reader, config, and cache file still match."""
    key = str(stored_key or "").strip()
    digest = str(sha256 or "").strip().lower()
    if not key or not digest:
        return ""
    parts = _cache_name_parts(Path(f"{key}.json"))
    if parts is None:
        return ""
    sha, rid, cfg = parts
    if sha != digest:
        return ""
    wanted_reader = str(reader_id or "").strip().lower()
    if wanted_reader and rid != wanted_reader:
        return ""
    prefers = _source_page_prefers(settings, source) if source is not None else None
    if cfg != parse_cfg_hash(settings, rid, prefers):
        return ""
    root = _bound_parse_dir(settings)
    if root is None:
        return ""
    path = root / f"{key}.json"
    if path.is_symlink() or not path.is_file():
        return ""
    return key


def _bound_parse_dir(settings: Settings) -> Path | None:
    try:
        corpus_id = resolve_corpus_id(settings)
    except CorpusNotInitialized:
        return None
    return parse_cache_dir(Path(settings.lance_dir), corpus_id)


def _bound_compare_dir(settings: Settings) -> Path | None:
    try:
        corpus_id = resolve_corpus_id(settings)
    except CorpusNotInitialized:
        return None
    return compare_cache_dir(Path(settings.lance_dir), corpus_id)


def parse_cache_path(
    settings: Settings,
    sha256: str,
    reader_id: str,
    *,
    cfg_hash: str | None = None,
) -> Path:
    corpus_id = ensure_corpus(settings)
    root = ensure_corpus_dir(parse_cache_dir(Path(settings.lance_dir), corpus_id))
    key = parse_cache_key(
        sha256, reader_id, cfg_hash or reader_cfg_hash(settings, reader_id)
    )
    return root / f"{key}.json"


def compare_cache_path(
    settings: Settings,
    sha256: str,
    reader_id: str,
    *,
    cfg_hash: str | None = None,
    write: bool = True,
) -> Path:
    if write:
        corpus_id = ensure_corpus(settings)
        root = ensure_corpus_dir(compare_cache_dir(Path(settings.lance_dir), corpus_id))
    else:
        corpus_id = bound_corpus_id(settings)
        if corpus_id is None:
            return Path(settings.lance_dir) / "compare_cache" / (
                f"{sha256}-{reader_id}-{cfg_hash or reader_cfg_hash(settings, reader_id)}.json"
            )
        root = compare_cache_dir(Path(settings.lance_dir), corpus_id)
    key = parse_cache_key(
        sha256, reader_id, cfg_hash or reader_cfg_hash(settings, reader_id)
    )
    return root / f"{key}.json"


def _cache_name_parts(path: Path) -> tuple[str, str, str] | None:
    match = _CACHE_NAME_RE.match(path.name)
    if match is None:
        return None
    return match.group(1).lower(), match.group(2).lower(), match.group(3).lower()


def _configured_source_key(source: str | Path, raw_docs_dir: Path) -> str:
    """Map a host path to `source_key` even when the corpus root is unavailable."""
    try:
        rel = Path(source).resolve(strict=False).relative_to(
            Path(raw_docs_dir).resolve(strict=False)
        )
    except (OSError, ValueError):
        return ""
    if ".." in rel.parts:
        return ""
    try:
        return make_source_key(DEFAULT_ROOT_ID, rel.as_posix())
    except CorpusError:
        return ""


def _document_cache_hint(
    settings: Settings,
    source: str | Path,
    sha256: str | None,
) -> tuple[str, str]:
    """Return `(parse_cache_key, reader_id)` from the bound documents table."""
    corpus_id = bound_corpus_id(settings)
    if corpus_id is None:
        return "", ""
    db_path = state_db_path(Path(settings.lance_dir), corpus_id)
    if not db_path.is_file():
        return "", ""
    try:
        con = open_state_db_existing(db_path)
    except Exception:
        return "", ""
    try:
        source_key = ""
        try:
            source_key = source_key_for_path(source, Path(settings.raw_docs_dir))
        except CorpusError:
            source_key = _configured_source_key(source, Path(settings.raw_docs_dir))
        if source_key:
            row = con.execute(
                "SELECT parse_cache_key, reader FROM documents WHERE source_key = ?",
                (source_key,),
            ).fetchone()
            if row is not None:
                return str(row[0] or ""), str(row[1] or "").strip().lower()
        if sha256:
            row = con.execute(
                "SELECT parse_cache_key, reader FROM documents "
                "WHERE sha256 = ? AND parse_cache_key != '' LIMIT 1",
                (sha256,),
            ).fetchone()
            if row is not None:
                return str(row[0] or ""), str(row[1] or "").strip().lower()
    except Exception:
        return "", ""
    finally:
        con.close()
    return "", ""


def _cache_key_is_current(
    cache_key: str,
    settings: Settings,
    *,
    sha256: str | None,
    reader_id: str | None,
    page_prefers: dict[int, str] | dict[str, str] | None,
) -> bool:
    parts = _cache_name_parts(Path(f"{cache_key}.json"))
    if parts is None:
        return False
    sha, rid, cfg = parts
    if sha256 and sha != str(sha256).strip().lower():
        return False
    if reader_id and rid != str(reader_id).strip().lower():
        return False
    return cfg == parse_cfg_hash(settings, rid, page_prefers)


def _lookup_cache_file(
    root: Path | None,
    settings: Settings,
    *,
    sha256: str | None,
    reader_id: str | None,
    cache_key: str = "",
    page_prefers: dict[int, str] | dict[str, str] | None = None,
) -> Path | None:
    if root is None or not root.is_dir():
        return None
    if cache_key and _cache_key_is_current(
        cache_key,
        settings,
        sha256=sha256,
        reader_id=reader_id,
        page_prefers=page_prefers,
    ):
        path = root / f"{cache_key}.json"
        if path.is_file():
            return path
    if sha256 and reader_id:
        cfg_hash = parse_cfg_hash(settings, reader_id, page_prefers)
        path = root / f"{parse_cache_key(sha256, reader_id, cfg_hash)}.json"
        if path.is_file():
            return path
    if sha256:
        current: list[Path] = []
        for path in sorted(root.glob(f"{sha256}-*.json")):
            parts = _cache_name_parts(path)
            if parts is None:
                continue
            _sha, rid, cfg = parts
            if reader_id and rid != str(reader_id).strip().lower():
                continue
            if cfg != parse_cfg_hash(settings, rid, page_prefers):
                continue
            current.append(path)
        if reader_id:
            for path in current:
                parts = _cache_name_parts(path)
                if parts is not None and parts[1] == str(reader_id).strip().lower():
                    return path
        if len(current) == 1:
            return current[0]
        if current:
            return current[0]
    return None


def active_sidecar_path(settings: Settings, source: str | Path) -> Path:
    root = _bound_parse_dir(settings)
    path = Path(source)
    sha256 = _file_sha256(path) if path.is_file() else None
    page_prefers = _source_page_prefers(settings, source)
    cache_key, stored_reader = _document_cache_hint(settings, source, sha256)
    found = _lookup_cache_file(
        root,
        settings,
        sha256=sha256,
        reader_id=stored_reader or None,
        cache_key=cache_key,
        page_prefers=page_prefers,
    )
    if found is not None:
        return found
    # Unresolved cache still has a deterministic missing path for existence checks.
    if root is None:
        return Path(settings.lance_dir) / ".missing-parse-cache.json"
    return root / ".missing-parse-cache.json"


def atomic_write_text(dest: Path, body: str) -> None:
    """Write `body` to `dest` via a sibling temp file and `os.replace`.

    The temp file is removed unless `os.replace` succeeds, including on
    interrupt. A leftover `.{stem}.*.tmp` from a killed process is swept later.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest.parent),
        prefix=f".{dest.stem}.",
        suffix=".tmp",
    )
    replaced = False
    try:
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8")
        except Exception:
            os.close(fd)
            raise
        with fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dest)
        replaced = True
    finally:
        if not replaced:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass


def drop_stale_write_temps(
    root: Path,
    *,
    max_age_s: float = _STALE_TMP_AGE_S,
) -> int:
    """Remove leftover atomic-write temps under `root` older than `max_age_s`."""
    if not root.is_dir():
        return 0
    cutoff = time.time() - max(0.0, float(max_age_s))
    removed = 0
    for path in root.rglob(".*.tmp"):
        if not path.is_file():
            continue
        try:
            if path.stat().st_mtime > cutoff:
                continue
            path.unlink()
        except OSError:
            continue
        removed += 1
    return removed


def _require_schema(raw: dict[str, Any], *, kind: str) -> None:
    version = raw.get("schema_version")
    if version != PARSE_CACHE_SCHEMA_VERSION:
        raise ParseCacheError(f"unsupported {kind} schema version")


def load_cache_payload(path: Path, *, kind: str = "parse cache") -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ParseCacheError(f"{kind} is unreadable") from exc
    if not isinstance(raw, dict):
        raise ParseCacheError(f"{kind} is unreadable")
    _require_schema(raw, kind=kind)
    items = raw.get("items")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ParseCacheError(f"{kind} is unreadable")
    return raw


def cache_payload(
    doc: MillDocument,
    *,
    sha256: str,
    reader_id: str,
    cfg_hash: str,
    source: str | None = None,
) -> dict[str, Any]:
    payload = document_to_dict(doc)
    payload["schema_version"] = PARSE_CACHE_SCHEMA_VERSION
    payload["sha256"] = sha256
    payload["reader_id"] = reader_id or doc.reader_id
    payload["reader_cfg_hash"] = cfg_hash
    if source is not None:
        payload["source"] = source
    for banned in (
        "review_prefer",
        "review_tags",
        "review_notes",
        "page_prefers",
        "applied_digest",
    ):
        payload.pop(banned, None)
    return payload


def sidecar_flour_digest(payload: dict[str, Any]) -> str:
    """Hash sidecar flour. Host `source` is excluded so a root move stays current."""
    body = {
        key: value
        for key, value in payload.items()
        if key not in {"applied_digest", "source"}
    }
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def sidecar_is_applied(payload: dict[str, Any]) -> bool:
    stored = str(payload.get("applied_digest") or "")
    return bool(stored) and stored == sidecar_flour_digest(payload)


def stamp_sidecar_applied(path: Path) -> None:
    """Record that stored spans already match this sidecar flour."""
    target = Path(path)
    if not target.is_file():
        return
    payload = load_cache_payload(target)
    payload["applied_digest"] = sidecar_flour_digest(payload)
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    atomic_write_text(target, body)


def read_active_sidecar_payload(settings: Settings, source: str | Path) -> dict[str, Any]:
    """Read active parse cache for ingest. Missing cache is a miss; bad schema fails closed."""
    _path, raw = read_active_sidecar(settings, source)
    return raw


def read_active_sidecar(
    settings: Settings, source: str | Path
) -> tuple[Path, dict[str, Any]]:
    """Return `(cache path, payload)` for the current parse cache, or a miss."""
    path = active_sidecar_path(settings, source)
    if not path.is_file():
        return path, {}
    return path, load_cache_payload(path)


def write_active_sidecar(
    settings: Settings,
    doc: MillDocument,
    *,
    sha256: str = "",
    page_prefers: dict[int, str] | dict[str, str] | None = None,
) -> Path:
    """Atomically write pure Mill JSON for the reader flour that was indexed."""
    digest = sha256
    if not digest:
        source_path = Path(doc.source)
        digest = _file_sha256(source_path) or ""
    if not digest:
        raise ParseCacheError("parse cache requires a document hash")
    reader_id = doc.reader_id or "unknown"
    cfg = parse_cfg_hash(settings, reader_id, page_prefers)
    dest = parse_cache_path(settings, digest, reader_id, cfg_hash=cfg)
    payload = cache_payload(
        doc,
        sha256=digest,
        reader_id=reader_id,
        cfg_hash=cfg,
        source=normalize_source(doc.source),
    )
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    atomic_write_text(dest, body)
    return dest


def load_active_sidecar(settings: Settings, source: str | Path) -> MillDocument | None:
    path = active_sidecar_path(settings, source)
    if not path.is_file():
        return None
    raw = load_cache_payload(path)
    doc = document_from_dict(raw)
    current = normalize_source(source)
    if doc.source != current:
        from dataclasses import replace

        doc = replace(doc, source=current)
    return doc


def write_compare_shadow(
    settings: Settings,
    doc: MillDocument,
    *,
    sha256: str,
    mtime: float,
    size: int,
) -> Path:
    cfg = reader_cfg_hash(settings, doc.reader_id)
    dest = compare_cache_path(settings, sha256, doc.reader_id, cfg_hash=cfg)
    payload = cache_payload(
        doc,
        sha256=sha256,
        reader_id=doc.reader_id,
        cfg_hash=cfg,
        source=normalize_source(doc.source),
    )
    payload["mtime"] = mtime
    payload["size"] = size
    atomic_write_text(
        dest,
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
    )
    return dest


def _corpus_root(lance_dir: Path, corpus_id: str | None) -> Path | None:
    if not corpus_id:
        return None
    path = Path(lance_dir) / "corpora" / corpus_id
    return path if path.is_dir() else None


def drop_cache_for_sha256(
    lance_dir: Path,
    sha256: str,
    *,
    corpus_id: str | None = None,
    settings: Settings | None = None,
) -> int:
    """Drop parse and compare cache files for one content hash."""
    bound = corpus_id or (bound_corpus_id(settings) if settings is not None else None)
    corpus = _corpus_root(lance_dir, bound)
    if corpus is None or not sha256:
        return 0
    removed = _delete_cache_for_sha(corpus / "parse_cache", sha256)
    removed += _delete_cache_for_sha(corpus / "compare_cache", sha256)
    return removed


def _delete_cache_for_sha(directory: Path, sha256: str) -> int:
    if not directory.is_dir() or not sha256:
        return 0
    removed = 0
    for path in directory.glob(f"{sha256}-*.json"):
        if path.is_file():
            path.unlink()
            removed += 1
    return removed


def _other_documents_share_hash(
    settings: Settings | None,
    corpus_id: str | None,
    sha256: str,
    source: str | Path,
    *,
    con=None,
) -> bool:
    """True when another live indexed copy in this corpus still uses `sha256`."""
    if not sha256:
        return False
    owned = False
    if con is None:
        if settings is None or not corpus_id:
            return False
        db_path = state_db_path(Path(settings.lance_dir), corpus_id)
        if not db_path.is_file():
            return False
        try:
            con = open_state_db_existing(db_path)
        except Exception:
            return True
        owned = True
    try:
        source_key = ""
        if settings is not None:
            try:
                source_key = source_key_for_path(source, Path(settings.raw_docs_dir))
            except CorpusError:
                source_key = ""
        live = ("ok", "duplicate")
        if source_key:
            row = con.execute(
                "SELECT 1 FROM documents WHERE sha256 = ? AND source_key != ? "
                "AND status IN (?, ?) LIMIT 1",
                (sha256, source_key, live[0], live[1]),
            ).fetchone()
        else:
            row = con.execute(
                "SELECT 1 FROM documents WHERE sha256 = ? AND status IN (?, ?) LIMIT 1",
                (sha256, live[0], live[1]),
            ).fetchone()
        return row is not None
    except Exception:
        return True
    finally:
        if owned and con is not None:
            con.close()


def delete_sidecars_for_source(
    lance_dir: Path,
    source: str | Path,
    *,
    corpus_id: str | None = None,
    settings: Settings | None = None,
    con=None,
) -> int:
    """Drop parse and compare cache files for `source`. Return files removed."""
    bound = corpus_id or (bound_corpus_id(settings) if settings is not None else None)
    corpus = _corpus_root(lance_dir, bound)
    if corpus is None:
        return 0
    path = Path(source)
    sha256 = _file_sha256(path) if path.is_file() else None
    if not sha256:
        # The path is gone (rename or delete). Content-addressed cache stays
        # until the orphan sweep drops hashes that are no longer on disk.
        return 0
    if _other_documents_share_hash(settings, bound, sha256, source, con=con):
        return 0
    removed = _delete_cache_for_sha(corpus / "parse_cache", sha256)
    removed += _delete_cache_for_sha(corpus / "compare_cache", sha256)
    return removed


def _wipe_json_dir(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    removed = 0
    for path in directory.glob("*.json"):
        if path.is_file():
            path.unlink()
            removed += 1
    return removed


def delete_active_sidecars(
    lance_dir: Path,
    *,
    corpus_id: str | None = None,
) -> int:
    """Remove parse-cache files for one bound corpus. Leave compare shadows."""
    corpus = _corpus_root(lance_dir, corpus_id)
    if corpus is None:
        return 0
    return _wipe_json_dir(corpus / "parse_cache")


def delete_structure_sidecars(
    lance_dir: Path,
    *,
    corpus_id: str | None = None,
) -> int:
    """Remove parse cache and compare shadows for one bound corpus."""
    corpus = _corpus_root(lance_dir, corpus_id)
    if corpus is None:
        return 0
    removed = _wipe_json_dir(corpus / "parse_cache")
    removed += _wipe_json_dir(corpus / "compare_cache")
    return removed


def ok_sidecar_coverage(
    settings: Settings,
    store,
) -> tuple[list[Path], list[Path]]:
    """Active parse cache for manifest rows with status ok."""
    sources = [
        Path(entry.source)
        for entry in store.list_manifest()
        if entry.status == "ok"
    ]
    return sidecar_coverage(settings, sources)


def sidecar_coverage(
    settings: Settings,
    sources: list[Path] | tuple[Path, ...],
) -> tuple[list[Path], list[Path]]:
    """Return `(present, missing)` parse-cache files for the given sources."""
    present: list[Path] = []
    missing: list[Path] = []
    for source in sources:
        path = Path(source)
        cache = active_sidecar_path(settings, path)
        if cache.is_file():
            present.append(path)
        else:
            missing.append(path)
    return present, missing


def drop_orphan_active_sidecars(
    settings: Settings,
    keep_sources: list[Path] | tuple[Path, ...] | set[Path],
) -> int:
    """Reconcile against a complete scan; an empty keep set removes all cache files."""
    keep_hashes: set[str] = set()
    for path in keep_sources:
        digest = _file_sha256(Path(path))
        if digest:
            keep_hashes.add(digest)
    try:
        parse_root = _bound_parse_dir(settings)
        compare_root = _bound_compare_dir(settings)
    except CorpusError:
        parse_root = None
        compare_root = None
    removed = 0
    for root in (parse_root, compare_root):
        if root is None or not root.is_dir():
            continue
        for path in list(root.rglob("*.json")):
            sha = path.name.split("-", 1)[0]
            if sha in keep_hashes:
                continue
            path.unlink()
            removed += 1
    return removed


def drop_unreferenced_parse_cache(
    settings: Settings,
    keep_keys: set[str] | frozenset[str],
) -> int:
    """Delete parse-cache files whose stem is not a current documents.parse_cache_key."""
    try:
        parse_root = _bound_parse_dir(settings)
    except CorpusError:
        parse_root = None
    if parse_root is None or not parse_root.is_dir():
        return 0
    keep = {str(key) for key in keep_keys if str(key)}
    removed = 0
    for path in list(parse_root.glob("*.json")):
        if path.stem in keep:
            continue
        path.unlink()
        removed += 1
    return removed
