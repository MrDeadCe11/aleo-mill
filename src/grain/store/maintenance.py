"""Grace-based reclamation and immediate purge for one bound corpus.

Every function here that mutates storage runs while the caller holds
`corpora/<id>/writer.lock`, or takes that lock itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from grain.store.lifecycle import (
    generation_root,
    read_retirements,
    record_retirement,
    retired_at,
    spans_generation_dir,
    sweep_generations,
    write_retirements,
)
from grain.store.locking import WriterBusyError, corpus_writer_lock
from grain.store.manifest import MANIFEST_STATUS_DUPLICATE, MANIFEST_STATUS_OK
from grain.store.sqlite import (
    CheckpointBusyError,
    SchemaError,
    checkpoint_truncate,
    read_active_state,
    read_pending_ops,
    vacuum_state,
    wal_state,
)
from grain.store.table import (
    build_indexes,
    compact_table,
    indexes_healthy,
    list_versions,
    prune_versions,
    table_shape,
)

_CACHE_RE = re.compile(r"^([0-9a-f]{64})-(.+)-([0-9a-f]{16})\.json$")
_REPORT_GLOB = "*-reader-diff.jsonl"
# Lance compares cutoffs in milliseconds; keep clear of both neighbours.
_MIN_CUTOFF_GAP_S = 0.05
_LIVE = (MANIFEST_STATUS_OK, MANIFEST_STATUS_DUPLICATE)


@dataclass(frozen=True)
class PurgeReport:
    lance_versions: int = 0
    generations: int = 0
    parse_cache: int = 0
    compare_cache: int = 0
    reports_pruned: int = 0
    reports_removed: int = 0
    report_rows: int = 0


def _now() -> float:
    return time.time()


def _corpus():
    from grain.store import corpus

    return corpus


def _published_table(store):
    """Return `(gen, version, head table)` only when head equals `active_state`."""
    corpus = _corpus()
    if store._staging is not None or store._con.in_transaction:
        raise corpus.CorpusError("corpus ingest in progress")
    if read_pending_ops(store._con) is not None:
        raise corpus.CorpusError("interrupted publication requires recovery")
    _revision, gen, version = read_active_state(store._con)
    store.path = spans_generation_dir(store._corpus_root(), gen)
    store._db = store._table = None
    tbl = store._open_head_table()
    if version <= 0:
        return gen, version, None
    if tbl is None:
        raise corpus.CorpusError("span table is missing")
    if int(tbl.version) != version:
        raise corpus.CorpusError("span table version does not match")
    return gen, version, tbl


def _maintain_table(store, gen: int, version: int, tbl, work: Callable) -> int:
    """Run Lance maintenance behind `pending_ops` and publish the new head.

    Content is unchanged, so the logical revision stays put.
    """
    corpus = _corpus()
    con = store._con
    root = generation_root(store._corpus_root(), gen)
    con.execute(
        "INSERT INTO pending_ops "
        "(one, spans_gen, committed_lance_version) VALUES (1, ?, ?)",
        (gen, version),
    )
    try:
        work(tbl)
        store._db = store._table = None
        head = store._open_head_table()
        if head is None:
            raise corpus.CorpusError("span table is missing")
        published = int(head.version)
        if published != version:
            corpus.chmod_private_tree(root)
            corpus._fsync_lance(root)
            con.execute("BEGIN IMMEDIATE")
            con.execute(
                "UPDATE active_state SET spans_lance_version = ? WHERE one = 1",
                (published,),
            )
            con.execute("DELETE FROM pending_ops")
            con.execute("COMMIT")
        else:
            # The temporary pin tag leaves directories behind.
            corpus.chmod_private_tree(root)
            con.execute("DELETE FROM pending_ops")
    except Exception as exc:
        if con.in_transaction:
            con.execute("ROLLBACK")
        store._db = store._table = None
        try:
            store._recover_pending()
        except Exception as recovery:
            # `pending_ops` stays recorded for the next writer.
            exc.add_note(f"recovery deferred: {recovery}")
        store._disk_full(exc)
        raise
    store._db = store._table = None
    store._revision, store._spans_gen, store._spans_lance_version = read_active_state(con)
    if published != version:
        record_retirement(root, published, now=_now())
    return published


def _settle_table(store, gen: int, version: int, tbl, *, drop_deleted: bool):
    """Compact and repair indexes, then publish the result apart from pruning.

    Every older version survives this step, so a failure can roll back.
    """
    rows, deleted, _small = table_shape(tbl) if drop_deleted else (0, 0, 0)
    compact = rows > 0 and deleted > 0
    if not compact and indexes_healthy(tbl):
        return gen, version, tbl

    def work(table) -> None:
        if compact:
            compact_table(table)
        if int(table.version) != version or not indexes_healthy(table):
            build_indexes(table)

    _maintain_table(store, gen, version, tbl, work)
    return _published_table(store)


def _prune_cutoff(
    versions: list[tuple[int, float]],
    entries: list[tuple[int, float]],
    *,
    now: float,
    grace_s: float,
) -> tuple[bool, float | None]:
    """Return `(prune, cutoff)`. A `None` cutoff prunes all but the latest."""
    expired = 0
    for version, _created in versions[:-1]:
        at = retired_at(entries, version)
        if at is None or now - at < grace_s:
            break
        expired += 1
    if expired == 0:
        return False, None
    if expired == len(versions) - 1:
        return True, None
    for index in range(expired, 0, -1):
        last = versions[index - 1][1]
        kept = min(created for _v, created in versions[index:])
        if kept - last >= _MIN_CUTOFF_GAP_S:
            return True, (last + kept) / 2
    return False, None


def _prune(tbl, cutoff: float | None) -> None:
    if cutoff is None:
        prune_versions(tbl)
        return
    age = time.time() - cutoff
    if age > 0:
        prune_versions(tbl, timedelta(seconds=age))


def _prune_published(store, gen: int, version: int, tbl, cutoff: float | None):
    """Prune older versions in a step of its own, after publication."""
    _maintain_table(store, gen, version, tbl, lambda table: _prune(table, cutoff))
    return _published_table(store)


def reclaim_expired(store) -> int:
    """Repair indexes and reclaim Lance versions and WAL frames past grace."""
    corpus = _corpus()
    grace_s = max(0, store._grace_min()) * 60
    now = _now()
    removed = 0
    gen, version, tbl = _published_table(store)
    if tbl is not None:
        root = generation_root(store._corpus_root(), gen)

        def plan(table, head: int, at: float) -> tuple[bool, float | None]:
            current = list_versions(table)
            if len(current) <= 1:
                return False, None
            # A missing entry (a crash after commit) starts the clock now.
            entries = record_retirement(root, head, now=at)
            return _prune_cutoff(current, entries, now=at, grace_s=grace_s)

        versions = list_versions(tbl)
        before = version
        gen, version, tbl = _settle_table(store, gen, version, tbl, drop_deleted=False)
        prune, cutoff = plan(tbl, version, now if version == before else _now())
        if prune:
            # Prune first so expired versions go now, even when they were
            # created moments before the head that compaction will retire.
            gen, version, tbl = _prune_published(store, gen, version, tbl, cutoff)
            before = version
            gen, version, tbl = _settle_table(store, gen, version, tbl, drop_deleted=True)
            if version != before and grace_s == 0:
                gen, version, tbl = _prune_published(store, gen, version, tbl, None)
            remaining = list_versions(tbl)
            kept = {v for v, _c in remaining}
            removed = sum(1 for v, _c in versions if v not in kept)
            oldest = remaining[0][0]
            write_retirements(
                root,
                [e for e in read_retirements(root) if e[0] > oldest],
            )
        elif len(list_versions(tbl)) == 1:
            # An earlier pass stopped between pruning and compaction.
            before = version
            gen, version, tbl = _settle_table(store, gen, version, tbl, drop_deleted=True)
            if version != before and grace_s == 0:
                _prune_published(store, gen, version, tbl, None)
                write_retirements(root, [])
    store._db = store._table = None

    db_path = corpus.state_db_path(store.settings.lance_dir, store.corpus_id)
    size, mtime = wal_state(db_path)
    if size > 0 and now - mtime >= grace_s:
        try:
            checkpoint_truncate(store._con)
        except CheckpointBusyError:
            pass  # An open reader snapshot defers this to a later pass.
    return removed


def sweep_orphan_parse_cache(store) -> int:
    """Drop parse cache left by a crash between commit and its cache sweep."""
    docs = store._con.execute(
        "SELECT sha256, parse_cache_key FROM documents WHERE status IN (?, ?)", _LIVE
    ).fetchall()
    hashes = {str(sha) for sha, _key in docs if sha}
    keys = {str(key) for _sha, key in docs if key}
    removed = 0
    for path in _cache_files(store._corpus_root() / "parse_cache"):
        digest = _cache_hash(path.name)
        if digest and digest not in hashes and path.stem not in keys:
            path.unlink()
            removed += 1
    return removed


def _cache_files(directory: Path) -> list[Path]:
    if directory.is_symlink():
        raise _corpus().CorpusError("cache directory is a symlink")
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.iterdir() if not path.is_symlink() and path.is_file()
    )


def _cache_hash(name: str) -> str:
    match = _CACHE_RE.match(name)
    return match.group(1) if match else ""


def _sweep_cache(directory: Path, keep: Callable[[Path], bool], *, temps_age_s: float) -> int:
    removed = 0
    cutoff = time.time() - temps_age_s
    for path in _cache_files(directory):
        if path.suffix == ".json":
            if not keep(path):
                path.unlink()
                removed += 1
        elif path.name.startswith(".") and path.suffix == ".tmp":
            if temps_age_s <= 0 or path.stat().st_mtime <= cutoff:
                path.unlink()
    return removed


def _scan_sources(roots: dict[str, Path]) -> dict[Path, dict[str, str]]:
    """Map each verified root to `{relative path: sha256}`. Fails on doubt."""
    from grain.changes import _scan_root

    corpus = _corpus()
    scanned: dict[Path, dict[str, str]] = {}
    for raw in roots.values():
        try:
            root = Path(raw).resolve(strict=True)
        except OSError as exc:
            raise corpus.CorpusError("corpus root is unavailable") from exc
        rels, uncertainty = _scan_root(root)
        if uncertainty:
            raise corpus.CorpusError(f"corpus root scan failed: {uncertainty}")
        files: dict[str, str] = {}
        for rel in rels:
            digest = hashlib.sha256()
            try:
                with (root / rel).open("rb") as handle:
                    while block := handle.read(1024 * 1024):
                        digest.update(block)
            except OSError as exc:
                raise corpus.CorpusError("corpus file is unreadable") from exc
            files[rel] = digest.hexdigest()
        scanned[root] = files
    return scanned


def _infer_old_root(rows: list[dict], files: dict[str, str]) -> Path | None:
    """Find the pre-relocation root of a report from matching content hashes."""
    by_hash: dict[str, list[str]] = {}
    for rel, digest in files.items():
        by_hash.setdefault(digest, []).append(rel)
    votes: dict[str, int] = {}
    for row in rows:
        source = str(row.get("source") or "")
        digest = _cache_hash(Path(str(row.get("sidecar") or "")).name)
        for rel in by_hash.get(digest, ()):
            suffix = "/" + rel
            if source.endswith(suffix) and len(source) > len(suffix):
                prefix = source[: -len(suffix)]
                votes[prefix] = votes.get(prefix, 0) + 1
    if not votes:
        return None
    return Path(max(votes, key=lambda prefix: (votes[prefix], len(prefix))))


def _relative(source: str, root: Path) -> str | None:
    try:
        return Path(source).relative_to(root).as_posix()
    except ValueError:
        return None


def _source_present(source: str, root: Path, files: dict[str, str]) -> bool:
    rel = _relative(source, root)
    if rel is None or ".." in Path(rel).parts:
        return False
    return rel in files


def _plan_report(path: Path, scanned: dict[Path, dict[str, str]]):
    """Return `(path, kept rows, dropped count)` or None when unchanged."""
    from grain.compare import load_diff_rows

    try:
        rows = load_diff_rows(path)
    except (OSError, ValueError, RuntimeError, AttributeError) as exc:
        raise _corpus().CorpusError("compare report is unreadable") from exc
    if not all(isinstance(row, dict) for row in rows):
        raise _corpus().CorpusError("compare report is unreadable")
    header = rows[0] if rows and rows[0].get("kind") == "report" else None
    recorded = str((header or {}).get("root") or "")
    moved: list[tuple[Path, Path]] = []
    for root, files in scanned.items():
        if recorded:
            if Path(recorded) != root:
                moved.append((Path(recorded), root))
        else:
            outside = [
                row
                for row in rows
                if row.get("source")
                and all(_relative(str(row["source"]), r) is None for r in scanned)
            ]
            old = _infer_old_root(outside, files) if outside else None
            if old is not None:
                moved.append((old, root))

    def present(source: str) -> bool:
        for root, files in scanned.items():
            if _relative(source, root) is not None:
                return _source_present(source, root, files)
        for old, root in moved:
            rel = _relative(source, old)
            if rel is not None:
                return _source_present(str(root / rel), root, scanned[root])
        return False

    verdicts: dict[str, bool] = {}
    kept: list[dict] = []
    for row in rows:
        source = str(row.get("source") or "")
        if source and row is not header:
            if source not in verdicts:
                verdicts[source] = present(source)
            if not verdicts[source]:
                continue
        kept.append(row)
    dropped = len(rows) - len(kept)
    if not dropped:
        return None
    body = [row for row in kept if row is not header]
    if header is not None:
        header["files"] = len({str(r.get("source")) for r in body if r.get("source")})
        header["flagged_files"] = sum(r.get("kind") == "file_flag" for r in body)
        header["flagged_pages"] = sum(r.get("kind") == "page_flag" for r in body)
        header["agreed_files"] = sum(r.get("kind") == "file_agree" for r in body)
    return path, (kept if body else []), dropped


def _plan_reports(directory: Path, scanned) -> list:
    if directory.is_symlink():
        raise _corpus().CorpusError("reports directory is a symlink")
    if not directory.is_dir():
        return []
    plans = []
    for path in sorted(directory.glob(_REPORT_GLOB)):
        if path.is_symlink() or not path.is_file():
            continue
        plan = _plan_report(path, scanned)
        if plan is not None:
            plans.append(plan)
    return plans


def _apply_report(path: Path, kept: list[dict]) -> None:
    from grain.structure import atomic_write_text

    if not kept:
        path.unlink()
        return
    stat = path.stat()
    atomic_write_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in kept),
    )
    # `latest_diff_report` orders reports by mtime.
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def _purge_locked(store) -> PurgeReport:
    corpus = _corpus()
    root = store._corpus_root()
    parse_dir = root / "parse_cache"
    compare_dir = root / "compare_cache"
    # Validate every input before anything is destroyed.
    scanned = _scan_sources(store._roots)
    _cache_files(parse_dir)
    _cache_files(compare_dir)
    reports = _plan_reports(root / "reports", scanned)

    versions_removed = 0
    gen, version, tbl = _published_table(store)
    if tbl is not None:
        before = {v for v, _c in list_versions(tbl)}
        gen, version, tbl = _settle_table(store, gen, version, tbl, drop_deleted=True)
        gen, _version, tbl = _prune_published(store, gen, version, tbl, None)
        after = {v for v, _c in list_versions(tbl)}
        if len(after) != 1:
            raise corpus.CorpusError("old span versions remain after purge")
        versions_removed = len(before - after)
        write_retirements(generation_root(root, gen), [])
    store._db = store._table = None
    generations = sweep_generations(root, gen, immediate=True)

    docs = store._con.execute(
        "SELECT sha256, parse_cache_key FROM documents WHERE status IN (?, ?)", _LIVE
    ).fetchall()
    live_hashes = {str(sha) for sha, _key in docs if sha}
    live_keys = {str(key) for sha, key in docs if key and _cache_hash(f"{key}.json") == sha}
    keyed_hashes = {_cache_hash(f"{key}.json") for key in live_keys}
    unkeyed = live_hashes - keyed_hashes
    parse_removed = _sweep_cache(
        parse_dir,
        lambda path: path.stem in live_keys or _cache_hash(path.name) in unkeyed,
        temps_age_s=0,
    )
    # Compare runs before ingest, so content still on disk keeps its shadows.
    on_disk = {digest for files in scanned.values() for digest in files.values()}
    compare_removed = _sweep_cache(
        compare_dir,
        lambda path: _cache_hash(path.name) in (on_disk | live_hashes),
        temps_age_s=3600,
    )
    for path, kept, _dropped in reports:
        _apply_report(path, kept)

    db_path = corpus.state_db_path(store.settings.lance_dir, store.corpus_id)
    try:
        vacuum_state(store._con, db_path)
    except CheckpointBusyError as exc:
        raise corpus.CorpusError(str(exc)) from exc
    return PurgeReport(
        lance_versions=versions_removed,
        generations=len(generations),
        parse_cache=parse_removed,
        compare_cache=compare_removed,
        reports_pruned=sum(1 for _p, kept, _d in reports if kept),
        reports_removed=sum(1 for _p, kept, _d in reports if not kept),
        report_rows=sum(dropped for _p, _k, dropped in reports),
    )


def purge(settings) -> PurgeReport:
    """Immediately reclaim retired storage for the bound corpus."""
    corpus = _corpus()
    store = corpus.open_corpus_store(settings, rebuild=True, writable=True)
    try:
        try:
            with corpus_writer_lock(store._corpus_root()):
                store._recover_pending()
                store._bind(settings, allow_drift=True)
                return _purge_locked(store)
        except WriterBusyError as exc:
            raise corpus.CorpusError("corpus writer is busy") from exc
        except (SchemaError, sqlite3.Error) as exc:
            raise corpus.CorpusError(f"state database error: {exc}") from exc
    finally:
        store.close()
