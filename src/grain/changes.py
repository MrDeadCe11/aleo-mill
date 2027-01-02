"""Incremental ChangeBatch contract and read-only reconciliation planner.

An empty batch is a no-op and never scans the corpus root. Targeted plans use
SQLite point lookups. Reconciliation enumerates Lance spans, SQLite documents
and needles, and parse-cache blobs independently, and does not mutate storage.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from grain.hygiene import is_hidden_or_lockfile, resolve_under_root
from grain.ingest import (
    SIZE_CAP_ERROR,
    failed_extract_cap_retry,
    file_fingerprint,
    is_kept_revision_error,
    is_transient_error,
)
from grain.readers import SUPPORTED_EXTENSIONS
from grain.readers.review import file_review_for, load_review
from grain.store.corpus import (
    DEFAULT_ROOT_ID,
    CorpusError,
    CorpusStore,
    configured_roots,
    corpus_stamp,
    make_source_key,
    open_corpus_store,
    open_store_for_write,
    parse_source_key,
    path_to_source_key,
    resolve_corpus_id,
    root_identity,
    source_key_review_label,
    source_key_to_path,
)
from grain.store.manifest import (
    MANIFEST_STATUS_DUPLICATE,
    MANIFEST_STATUS_FAILED,
    MANIFEST_STATUS_OK,
    MANIFEST_STATUS_SKIPPED,
)
from grain.structure import list_parse_cache_blobs, reusable_parse_cache_key
from mill.config import Settings

CHANGE_ADD = "add"
CHANGE_EDIT = "edit"
CHANGE_REMOVE = "remove"
CHANGE_RENAME = "rename"
CHANGE_KINDS = frozenset({CHANGE_ADD, CHANGE_EDIT, CHANGE_REMOVE, CHANGE_RENAME})
HASH_MTIME_SKEW_S = 2.0
IO_ERROR = "io:"

_STAGING_PREFIXES = (".ingest-", ".previous-", ".tmp", ".import-")
_LIVE_CACHE_STATUSES = frozenset({MANIFEST_STATUS_OK, MANIFEST_STATUS_DUPLICATE})


class ChangeError(CorpusError):
    """Rejected ChangeBatch or unverified reconciliation input."""


@dataclass(frozen=True)
class ChangeOp:
    kind: str
    source_key: str
    new_key: str = ""
    # Add `skip_index` to this file's review (add ops only).
    inherit_skip: bool = False


@dataclass(frozen=True)
class ChangeBatch:
    corpus_id: str
    root_id: str
    ops: tuple[ChangeOp, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "ops", tuple(self.ops))


@dataclass(frozen=True)
class PlannedChange:
    kind: str
    source_key: str
    new_key: str = ""
    sha256: str = ""
    parse_cache_key: str = ""
    duplicate_of: str = ""
    promote: tuple[str, ...] = ()
    inherit_skip: bool = False


@dataclass(frozen=True)
class ChangePlan:
    corpus_id: str
    root_id: str
    ops: tuple[PlannedChange, ...]
    scanned_root: bool = False


@dataclass(frozen=True)
class ReconciliationPlan:
    corpus_id: str
    root_id: str
    scanned: tuple[str, ...] = ()
    missing_documents: tuple[str, ...] = ()
    extra_files: tuple[str, ...] = ()
    orphan_spans: tuple[str, ...] = ()
    orphan_needles: tuple[str, ...] = ()
    orphan_parse_cache: tuple[str, ...] = ()
    span_mismatches: tuple[str, ...] = ()
    needle_mismatches: tuple[str, ...] = ()
    prune: tuple[str, ...] = ()
    prune_suppressed: bool = False
    uncertainty: str = ""
    empty_root: bool = False
    unrelated_roots: tuple[str, ...] = field(default_factory=tuple)
    mass_delete_paused: bool = False


def _as_batch(batch: ChangeBatch) -> ChangeBatch:
    if not isinstance(batch, ChangeBatch):
        raise ChangeError("change batch is invalid")
    corpus_id = str(batch.corpus_id or "").strip().lower()
    root_id = str(batch.root_id or "").strip()
    if not corpus_id or not root_id:
        raise ChangeError("change batch is invalid")
    ops: list[ChangeOp] = []
    for raw in batch.ops:
        if not isinstance(raw, ChangeOp):
            raise ChangeError("change op is invalid")
        kind = str(raw.kind or "").strip()
        if kind not in CHANGE_KINDS:
            raise ChangeError("change op is invalid")
        new_key = str(raw.new_key or "")
        if kind != CHANGE_RENAME and new_key:
            raise ChangeError("change op is invalid")
        if kind == CHANGE_RENAME and not new_key:
            raise ChangeError("rename target is missing")
        if raw.inherit_skip and kind != CHANGE_ADD:
            raise ChangeError("change op is invalid")
        ops.append(
            ChangeOp(
                kind=kind,
                source_key=str(raw.source_key or ""),
                new_key=new_key,
                inherit_skip=bool(raw.inherit_skip),
            )
        )
    return ChangeBatch(corpus_id=corpus_id, root_id=root_id, ops=tuple(ops))


def _reject_private_path(path: Path, settings: Settings) -> None:
    lance_dir = Path(settings.lance_dir)
    try:
        lance_resolved = lance_dir.resolve(strict=False)
        resolved = path.resolve(strict=False)
        resolved.relative_to(lance_resolved)
    except (OSError, ValueError):
        return
    raise ChangeError("private corpus state is not a change target")


def _reject_staging(rel: str) -> None:
    for part in Path(rel).parts:
        if part.startswith(_STAGING_PREFIXES) or part in {".", ".."}:
            raise ChangeError("staging path is not a change target")


def _reject_hidden_or_unsupported(path: Path, *, root: Path, rel: str) -> None:
    if any(part.startswith(".") for part in Path(rel).parts):
        raise ChangeError("hidden corpus path is not a change target")
    if is_hidden_or_lockfile(path, root=root):
        raise ChangeError("hidden corpus path is not a change target")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ChangeError("unsupported corpus file")
    _reject_staging(rel)


def _validate_source_key(
    source_key: str,
    *,
    batch: ChangeBatch,
    roots: dict[str, Path],
    settings: Settings,
    expect_file: bool,
) -> str:
    try:
        root_id, rel = parse_source_key(source_key)
        canonical = make_source_key(root_id, rel)
    except CorpusError as exc:
        raise ChangeError("source key is invalid") from exc
    if root_id not in roots:
        raise ChangeError("corpus root is not bound")
    if batch.root_id not in {"*", root_id}:
        raise ChangeError("source key is outside the batch root")
    root = Path(roots[root_id])
    try:
        root_resolved = root.resolve(strict=True)
    except OSError as exc:
        raise ChangeError("corpus root is unavailable") from exc
    unresolved = root_resolved.joinpath(*Path(rel).parts)
    _reject_hidden_or_unsupported(unresolved, root=root_resolved, rel=rel)
    contained = resolve_under_root(unresolved, root_resolved)
    if contained is None:
        raise ChangeError("symlink escapes the corpus root")
    host = contained
    try:
        resolved_rel = host.relative_to(root_resolved).as_posix()
    except ValueError as exc:
        raise ChangeError("path is outside the corpus root") from exc
    _reject_hidden_or_unsupported(host, root=root_resolved, rel=resolved_rel)
    _reject_private_path(host, settings)
    if expect_file:
        if not host.is_file():
            raise ChangeError("change target is not a regular corpus file")
    return canonical


def _enabled_prefer(settings: Settings, prefer: str) -> str:
    rid = str(prefer or "").strip().lower()
    if not rid:
        return ""
    disabled = set(getattr(settings, "readers_disable", ()) or ())
    return "" if rid in disabled else rid


def _target_reader_id(settings: Settings, host: Path) -> str:
    review = file_review_for(
        load_review(settings),
        host,
        raw_docs_dir=settings.raw_docs_dir,
        roots=configured_roots(settings),
    )
    if review is None:
        return ""
    return _enabled_prefer(settings, str(review.prefer or ""))


def _reuse_cache_key(
    settings: Settings,
    store: CorpusStore,
    sha256: str,
    host: Path,
) -> str:
    reader_id = _target_reader_id(settings, host)
    for item in store.document_rows_for_sha256(sha256):
        reused = reusable_parse_cache_key(
            settings,
            sha256,
            str(item.get("parse_cache_key") or ""),
            source=host,
            reader_id=reader_id,
        )
        if reused:
            return reused
    return ""


def _promote_duplicates(store: CorpusStore, sha256: str, *, exclude: set[str]) -> tuple[str, ...]:
    if not sha256:
        return ()
    return tuple(
        sorted(
            item["source_key"]
            for item in store.document_rows_for_sha256(sha256)
            if item["source_key"] not in exclude and item["status"] == MANIFEST_STATUS_DUPLICATE
        )
    )


def _open_bound_store(
    settings: Settings, batch: ChangeBatch, store: CorpusStore | None
) -> tuple[CorpusStore, bool]:
    bound_id = resolve_corpus_id(settings)
    if batch.corpus_id != bound_id:
        raise ChangeError("corpus binding is stale")
    if store is not None:
        if store.corpus_id != batch.corpus_id:
            raise ChangeError("corpus handle is stale")
        store._revalidate()
        return store, False
    opened = open_corpus_store(settings)
    if opened.corpus_id != batch.corpus_id:
        opened.close()
        raise ChangeError("corpus binding is stale")
    return opened, True


def plan_changes(
    settings: Settings,
    batch: ChangeBatch,
    *,
    store: CorpusStore | None = None,
    skip_missing: bool = False,
    allow_unreadable: bool = False,
) -> ChangePlan:
    """Validate a ChangeBatch and plan indexed lookups. Empty batches do not scan."""
    batch = _as_batch(batch)
    bound_id = resolve_corpus_id(settings)
    if batch.corpus_id != bound_id:
        raise ChangeError("corpus binding is stale")
    opened, close = _open_bound_store(settings, batch, store)
    try:
        if batch.root_id != "*" and batch.root_id not in opened._roots:
            raise ChangeError("corpus root is not bound")
        if not batch.ops:
            return ChangePlan(
                corpus_id=batch.corpus_id,
                root_id=batch.root_id,
                ops=(),
                scanned_root=False,
            )
        planned: list[PlannedChange] = []
        for op in batch.ops:
            try:
                planned.append(
                    _plan_op(
                        settings,
                        opened,
                        batch,
                        op,
                        allow_unreadable=allow_unreadable,
                    )
                )
            except ChangeError as exc:
                if skip_missing and str(exc) == "change target is not a regular corpus file":
                    continue
                raise
        return ChangePlan(
            corpus_id=batch.corpus_id,
            root_id=batch.root_id,
            ops=tuple(planned),
            scanned_root=False,
        )
    finally:
        if close:
            opened.close()


def _plan_op(
    settings: Settings,
    store: CorpusStore,
    batch: ChangeBatch,
    op: ChangeOp,
    *,
    allow_unreadable: bool = False,
) -> PlannedChange:
    expect_file = op.kind in {CHANGE_ADD, CHANGE_EDIT}
    source_key = _validate_source_key(
        op.source_key,
        batch=batch,
        roots=store._roots,
        settings=settings,
        expect_file=expect_file,
    )
    new_key = ""
    if op.kind == CHANGE_RENAME:
        if not op.new_key:
            raise ChangeError("rename target is missing")
        new_key = _validate_source_key(
            op.new_key,
            batch=batch,
            roots=store._roots,
            settings=settings,
            expect_file=True,
        )
        if new_key == source_key:
            raise ChangeError("rename target is unchanged")

    row = store.document_row(source_key)
    sha256 = ""
    parse_cache_key = ""
    duplicate_of = ""
    promote: tuple[str, ...] = ()
    lookup_key = new_key or source_key
    exclude = {source_key}
    if new_key:
        exclude.add(new_key)
    root_id = parse_source_key(lookup_key)[0]
    root = Path(store._roots[root_id]).resolve()
    if op.kind != CHANGE_REMOVE:
        host = (root / parse_source_key(lookup_key)[1]).resolve()
        readable = True
        try:
            sha256, _, _ = file_fingerprint(host)
        except OSError as exc:
            if not allow_unreadable:
                raise ChangeError("change target is unreadable") from exc
            readable = False
            sha256 = ""
        if readable:
            parse_cache_key = _reuse_cache_key(settings, store, sha256, host)
            siblings = store.document_rows_for_sha256(sha256)
            canonical = next(
                (
                    item["source_key"]
                    for item in siblings
                    if item["status"] == MANIFEST_STATUS_OK and item["source_key"] not in exclude
                ),
                "",
            )
            if canonical:
                duplicate_of = canonical
            if (
                row is not None
                and str(row.get("status") or "") == MANIFEST_STATUS_OK
                and str(row.get("sha256") or "")
                and str(row.get("sha256") or "") != sha256
            ):
                promote = _promote_duplicates(
                    store, str(row.get("sha256") or ""), exclude=exclude
                )
    elif row is not None:
        sha256 = str(row.get("sha256") or "")
        if sha256 and str(row.get("status") or "") == MANIFEST_STATUS_OK:
            promote = _promote_duplicates(store, sha256, exclude=exclude)

    return PlannedChange(
        kind=op.kind,
        source_key=source_key,
        new_key=new_key,
        sha256=sha256,
        parse_cache_key=parse_cache_key,
        duplicate_of=duplicate_of,
        promote=promote,
        inherit_skip=op.inherit_skip,
    )


def _scan_root(root: Path) -> tuple[list[str], str]:
    """Return `(relative posix paths, uncertainty)` for a verified root scan."""
    try:
        if not root.exists():
            return [], "missing_mount"
        if root.is_symlink() and not root.exists():
            return [], "missing_mount"
        if not root.is_dir():
            return [], "missing_mount"
        root_resolved = root.resolve(strict=True)
    except PermissionError:
        return [], "permission_error"
    except OSError:
        return [], "missing_mount"

    identity = root_identity(root_resolved)
    if identity is None:
        return [], "missing_mount"

    found: list[str] = []

    def on_error(exc: OSError) -> None:
        raise exc

    try:
        for directory, subdirs, names in root_resolved.walk(on_error=on_error):
            kept: list[str] = []
            for name in subdirs:
                child = directory / name
                if name.startswith(".") or name.startswith(_STAGING_PREFIXES):
                    continue
                if child.is_symlink() and resolve_under_root(child, root_resolved) is None:
                    continue
                kept.append(name)
            subdirs[:] = kept
            for name in names:
                path = directory / name
                if is_hidden_or_lockfile(path, root=root_resolved):
                    continue
                if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                if path.is_symlink():
                    contained = resolve_under_root(path, root_resolved)
                    if contained is None or not contained.is_file():
                        continue
                    path = contained
                elif not path.is_file():
                    continue
                elif resolve_under_root(path, root_resolved) is None:
                    continue
                rel = path.resolve().relative_to(root_resolved).as_posix()
                found.append(rel)
    except PermissionError:
        return [], "permission_error"
    except OSError:
        return [], "partial_scan"

    after = root_identity(root_resolved)
    if after != identity:
        return [], "changed_identity"
    return sorted(set(found)), ""


def _previously_populated(documents: list[dict], root_id: str) -> bool:
    prefix = f"{root_id}:"
    return any(str(row["source_key"]).startswith(prefix) for row in documents)


def _delete_fraction_exceeded(
    settings: Settings, prune_count: int, previous_count: int
) -> bool:
    if previous_count <= 0 or prune_count <= 0:
        return False
    limit = float(
        getattr(settings, "reconcile_max_delete_fraction", 0.5) or 0.0
    )
    return (prune_count / previous_count) > limit


def _rename_paired_extras(
    root: Path,
    extra_files: tuple[str, ...],
    missing_documents: tuple[str, ...],
    root_docs: dict[str, dict],
) -> tuple[tuple[str, ...], int]:
    """Return extras whose hashes reappear as new files, and unmatched deletes."""
    from collections import Counter

    if not extra_files:
        return (), 0
    extra_hashes: Counter[str] = Counter()
    extra_by_hash: dict[str, list[str]] = {}
    for key in extra_files:
        digest = str((root_docs.get(key) or {}).get("sha256") or "")
        extra_hashes[digest] += 1
        extra_by_hash.setdefault(digest, []).append(key)
    missing_hashes: Counter[str] = Counter()
    for key in missing_documents:
        try:
            host = source_key_to_path(key, {parse_source_key(key)[0]: root})
            digest, _mtime, _size = file_fingerprint(host)
        except (CorpusError, OSError, ValueError):
            continue
        if digest:
            missing_hashes[digest] += 1
    paired: list[str] = []
    unmatched = 0
    for digest, extras in extra_by_hash.items():
        keep = min(len(extras), missing_hashes.get(digest, 0) if digest else 0)
        paired.extend(sorted(extras)[:keep])
        unmatched += len(extras) - keep
    return tuple(sorted(paired)), unmatched


def plan_reconciliation(
    settings: Settings,
    *,
    root_id: str = DEFAULT_ROOT_ID,
    store: CorpusStore | None = None,
    allow_mass_delete: bool = False,
) -> ReconciliationPlan:
    """Read-only full-root diff against spans, documents, needles, and parse cache."""
    corpus_id = resolve_corpus_id(settings)
    if store is not None and store.corpus_id != corpus_id:
        raise ChangeError("corpus handle is stale")
    recorded = store.recorded_root_identity(root_id) if store is not None else None
    close_inspect = store is None
    inspect = (
        store
        if store is not None
        else open_corpus_store(settings, require_roots=False)
    )
    try:
        if inspect.corpus_id != corpus_id:
            raise ChangeError("corpus binding is stale")
        if root_id not in inspect._roots:
            raise ChangeError("corpus root is not bound")
        if recorded is None:
            recorded = inspect.recorded_root_identity(root_id)
        root = Path(inspect._roots[root_id])
        current_identity = root_identity(root)
        uncertainty = ""
        rels: list[str] = []
        recorded_row = {}
        try:
            from grain.store.corpus import recorded_root_rows

            recorded_row = recorded_root_rows(inspect._con).get(root_id) or {}
        except Exception:
            recorded_row = {}
        sentinel = str(recorded_row.get("mount_sentinel") or "")
        if recorded is not None and current_identity is not None and current_identity != recorded:
            uncertainty = "changed_identity"
        elif recorded is not None and current_identity is None:
            uncertainty = "missing_mount"
        elif sentinel and not Path(sentinel).exists():
            uncertainty = "missing_mount"
        else:
            rels, uncertainty = _scan_root(root)

        documents = inspect.list_document_index()
        span_keys = inspect.list_span_source_keys()
        needle_keys = inspect.list_needle_source_keys()
        cache_blobs = list_parse_cache_blobs(settings)

        prefix = f"{root_id}:"
        scanned = tuple(f"{root_id}:{rel}" for rel in rels)
        scanned_set = set(scanned)
        root_docs = {
            row["source_key"]: row
            for row in documents
            if str(row["source_key"]).startswith(prefix)
        }
        unrelated_ids = {
            parse_source_key(key)[0]
            for key in (
                *(row["source_key"] for row in documents),
                *span_keys,
                *needle_keys,
            )
            if key and not str(key).startswith(prefix)
        }
        unrelated = tuple(sorted(unrelated_ids))

        ok_docs = {
            key: row
            for key, row in root_docs.items()
            if row["status"] == MANIFEST_STATUS_OK
        }
        prune_suppressed = bool(uncertainty)
        if prune_suppressed:
            missing_documents = ()
            extra_files = ()
        else:
            missing_documents = tuple(sorted(scanned_set - set(root_docs)))
            extra_files = tuple(sorted(set(root_docs) - scanned_set))
        orphan_spans = tuple(
            sorted(
                key
                for key in span_keys
                if key.startswith(prefix)
                and (key not in root_docs or root_docs[key]["status"] != MANIFEST_STATUS_OK)
            )
        )
        span_mismatches = tuple(
            sorted(
                key
                for key, row in ok_docs.items()
                if int(row.get("chunk_count") or 0) > 0 and key not in span_keys
            )
        )
        orphan_needles = tuple(
            sorted(
                key
                for key in needle_keys
                if key.startswith(prefix)
                and (key not in root_docs or root_docs[key]["status"] != MANIFEST_STATUS_OK)
            )
        )
        needle_mismatches = tuple(
            sorted(
                key
                for key in needle_keys
                if key.startswith(prefix) and key in ok_docs and key not in span_keys
            )
        )

        empty_root = not uncertainty and not scanned
        previously = bool(root_docs)
        if (
            not uncertainty
            and empty_root
            and previously
            and os.path.ismount(root)
        ):
            uncertainty = "empty_mount"
            prune_suppressed = True
            missing_documents = ()
            extra_files = ()
        mass_delete_paused = False
        rename_extras, unmatched_deletes = _rename_paired_extras(
            root, extra_files, missing_documents, root_docs
        )
        if (
            not prune_suppressed
            and not allow_mass_delete
            and _delete_fraction_exceeded(
                settings, unmatched_deletes, len(root_docs)
            )
        ):
            prune_suppressed = True
            mass_delete_paused = True
            extra_files = rename_extras
        prune = extra_files if mass_delete_paused else (
            () if prune_suppressed else extra_files
        )
        live_docs = {
            key: row
            for key, row in root_docs.items()
            if row["status"] in _LIVE_CACHE_STATUSES
            and (uncertainty or mass_delete_paused or key in scanned_set)
        }
        live_hashes = {row["sha256"] for row in live_docs.values() if row["sha256"]}
        other_hashes = {
            row["sha256"]
            for row in documents
            if row["sha256"]
            and not str(row["source_key"]).startswith(prefix)
            and row["status"] in _LIVE_CACHE_STATUSES
        }
        referenced_cache = {
            row["parse_cache_key"]
            for row in live_docs.values()
            if row["parse_cache_key"]
        }
        orphan_parse_cache = tuple(
            sorted(
                blob
                for blob in cache_blobs
                if blob.split("-", 1)[0] not in live_hashes
                and blob.split("-", 1)[0] not in other_hashes
                and blob not in referenced_cache
            )
        )
        return ReconciliationPlan(
            corpus_id=corpus_id,
            root_id=root_id,
            scanned=scanned,
            missing_documents=missing_documents,
            extra_files=extra_files,
            orphan_spans=orphan_spans,
            orphan_needles=orphan_needles,
            orphan_parse_cache=orphan_parse_cache,
            span_mismatches=span_mismatches,
            needle_mismatches=needle_mismatches,
            prune=prune,
            prune_suppressed=prune_suppressed,
            uncertainty=uncertainty,
            empty_root=empty_root,
            unrelated_roots=unrelated,
            mass_delete_paused=mass_delete_paused,
        )
    finally:
        if close_inspect:
            inspect.close()


def plan_all_reconciliation(
    settings: Settings,
    *,
    store: CorpusStore | None = None,
    allow_mass_delete: bool = False,
) -> tuple[ReconciliationPlan, ...]:
    """Reconcile every bound root. Faults stay isolated to one root."""
    inspect = store
    close = False
    if inspect is None:
        inspect = open_corpus_store(settings, require_roots=False)
        close = True
    try:
        plans = []
        for root_id in inspect._roots:
            plans.append(
                plan_reconciliation(
                    settings,
                    root_id=root_id,
                    store=inspect,
                    allow_mass_delete=allow_mass_delete,
                )
            )
        return tuple(plans)
    finally:
        if close:
            inspect.close()


def apply_change_batch(settings: Settings, batch: ChangeBatch) -> ChangePlan:
    """2G seam: plan only. Empty batches return without scanning or writing."""
    return plan_changes(settings, batch)


def batch_from_paths(
    settings: Settings,
    store: CorpusStore,
    paths: list[Path] | tuple[Path, ...],
) -> ChangeBatch:
    """Build a targeted ChangeBatch from host paths. Missing indexed files are removes."""
    ops: list[ChangeOp] = []
    seen: set[str] = set()
    for raw in paths:
        path = Path(raw)
        if path.is_absolute():
            host = path
        else:
            existing: list[Path] = []
            indexed: list[Path] = []
            for root_id, root in store._roots.items():
                candidate = Path(root) / path
                if candidate.is_file():
                    existing.append(candidate)
                    continue
                try:
                    rel = path.as_posix()
                    key = make_source_key(root_id, rel)
                except CorpusError:
                    continue
                if store.document_row(key) is not None:
                    indexed.append(candidate)
            if len(existing) > 1:
                raise ChangeError("path is ambiguous across corpus roots")
            if existing:
                host = existing[0]
            elif len(indexed) > 1:
                raise ChangeError("path is ambiguous across corpus roots")
            elif indexed:
                host = indexed[0]
            else:
                host = Path(settings.raw_docs_dir) / path
        key = path_to_source_key(host, store._roots)
        if key in seen:
            continue
        seen.add(key)
        row = store.document_row(key)
        if not host.is_file():
            if row is None:
                raise ChangeError("change target is not a regular corpus file")
            ops.append(ChangeOp(CHANGE_REMOVE, key))
            continue
        ops.append(ChangeOp(CHANGE_ADD if row is None else CHANGE_EDIT, key))
    return ChangeBatch(corpus_id=store.corpus_id, root_id="*", ops=tuple(ops))


def _by_suffix(keys: list[str], depth: int) -> dict[tuple[str, ...], list[str]]:
    groups: dict[tuple[str, ...], list[str]] = {}
    for key in keys:
        parts = tuple(parse_source_key(key)[1].split("/"))
        if len(parts) >= depth:
            groups.setdefault(parts[-depth:], []).append(key)
    return groups


def _match_moves(
    olds: list[str], news: list[str], review
) -> tuple[list[tuple[str, str]], list[str]]:
    """Pair moved copies of one hash and return `(renames, adds to hide)`."""
    if len(olds) == 1 and len(news) == 1:
        return [(olds[0], news[0])], []
    olds, news = sorted(olds), sorted(news)

    def entry(key: str):
        return review.files.get(source_key_review_label(key))

    pairs: list[tuple[str, str]] = []
    taken: set[str] = set()
    depth = 1
    while True:
        # Uniqueness is judged on the whole group, so an earlier pairing
        # cannot make an unrelated leftover look like a match.
        old_groups, new_groups = _by_suffix(olds, depth), _by_suffix(news, depth)
        if not old_groups or not new_groups:
            break
        for suffix, group in old_groups.items():
            match = new_groups.get(suffix, [])
            if len(group) == 1 and len(match) == 1 and not taken & {group[0], match[0]}:
                pairs.append((group[0], match[0]))
                taken.update(pairs[-1])
        depth += 1
    olds = [key for key in olds if key not in taken]
    news = [key for key in news if key not in taken]
    if olds and len(olds) == len(news) and all(entry(k) == entry(olds[0]) for k in olds):
        return pairs + list(zip(olds, news)), []
    # Which copy went where is unknown, so every candidate stays hidden.
    hidden = any(entry(key) is not None and entry(key).skip_index for key in olds)
    return pairs, news if hidden else []


def _has_canonical(store: CorpusStore, key: str, sha256: str) -> bool:
    """True when a duplicate row points at an `ok` row with the same hash."""
    row = store.document_row(key)
    target = str(row.get("duplicate_of") or "") if row is not None else ""
    canonical = store.document_row(target) if target else None
    return (
        canonical is not None
        and canonical["status"] == MANIFEST_STATUS_OK
        and canonical["sha256"] == sha256
    )


def batch_from_reconciliation(
    settings: Settings,
    store: CorpusStore,
    plan: ReconciliationPlan,
    *,
    verify_hashes: bool = False,
) -> ChangeBatch:
    """Turn a verified full-root diff into add/edit/remove ops."""
    if plan.uncertainty:
        raise ChangeError(plan.uncertainty)
    ops: list[ChangeOp] = []
    review = load_review(settings)
    stamp = json.dumps(corpus_stamp(settings, review), sort_keys=True)
    removed = set(plan.prune)
    remove_by_hash: dict[str, list[str]] = {}
    add_by_hash: dict[str, list[str]] = {}
    for key in plan.prune:
        row = store.document_row(key)
        digest = str(row.get("sha256") or "") if row is not None else ""
        if digest:
            remove_by_hash.setdefault(digest, []).append(key)
    for key in plan.missing_documents:
        host = source_key_to_path(key, store._roots)
        try:
            digest, _mtime, _size = file_fingerprint(host)
        except OSError:
            continue
        if digest:
            add_by_hash.setdefault(digest, []).append(key)
    renamed_from: set[str] = set()
    renamed_to: set[str] = set()
    inherit_skip: set[str] = set()
    for digest, olds in remove_by_hash.items():
        news = add_by_hash.get(digest) or []
        if not news:
            continue
        pairs, hide = _match_moves(olds, news, review)
        inherit_skip.update(hide)
        for old, new in pairs:
            ops.append(ChangeOp(CHANGE_RENAME, old, new))
            renamed_from.add(old)
            renamed_to.add(new)
    for key in plan.prune:
        if key not in renamed_from:
            ops.append(ChangeOp(CHANGE_REMOVE, key))
    for key in plan.missing_documents:
        if key not in renamed_to:
            ops.append(ChangeOp(CHANGE_ADD, key, inherit_skip=key in inherit_skip))
    scanned = set(plan.scanned)
    max_bytes = int(settings.ingest_max_file_bytes or 0)
    known = {op.source_key for op in ops} | {op.new_key for op in ops if op.new_key}
    for key in plan.scanned:
        if key in plan.missing_documents or key in known:
            continue
        entry = store.get_manifest(key)
        if entry is None:
            continue
        host = source_key_to_path(key, store._roots)
        row = store.document_row(key)
        try:
            stat = host.stat()
            size = int(stat.st_size)
            mtime = float(stat.st_mtime)
        except OSError:
            ops.append(ChangeOp(CHANGE_EDIT, key))
            known.add(key)
            continue
        stored_mtime = float(row.get("mtime") or 0.0) if row is not None else 0.0
        stored_size = int(row.get("size") or 0) if row is not None else 0
        recent = abs(time.time() - mtime) <= HASH_MTIME_SKEW_S
        if (
            not verify_hashes
            and not recent
            and row is not None
            and stored_size == size
            and stored_mtime == mtime
        ):
            sha256 = str(entry.sha256 or "")
        else:
            try:
                sha256, _mtime, size = file_fingerprint(host)
            except OSError:
                ops.append(ChangeOp(CHANGE_EDIT, key))
                known.add(key)
                continue
        file_review = file_review_for(
            review,
            host,
            raw_docs_dir=settings.raw_docs_dir,
            roots=store._roots,
        )
        want_skip = file_review is not None and file_review.skip_index
        want_prefer = (
            _enabled_prefer(settings, str(file_review.prefer or ""))
            if file_review is not None
            else ""
        )
        want_tags = ",".join(file_review.tags) if file_review is not None else ""
        status = str(entry.status or "")
        error = str(entry.error or "")
        retry = (
            is_transient_error(error)
            or (
                status in {MANIFEST_STATUS_OK, MANIFEST_STATUS_DUPLICATE}
                and is_kept_revision_error(error)
            )
            or (
                status == MANIFEST_STATUS_FAILED
                and error.startswith(SIZE_CAP_ERROR)
                and (max_bytes <= 0 or size <= max_bytes)
            )
            or (
                status == MANIFEST_STATUS_FAILED
                and failed_extract_cap_retry(
                    error,
                    max_pages=int(settings.ingest_max_pages or 0),
                    max_extracted_bytes=int(settings.ingest_max_extracted_bytes or 0),
                )
            )
        )
        unchanged = (
            not retry
            and sha256 == str(entry.sha256 or "")
            and str(entry.stamp or "") == stamp
            and str(entry.review_tags or "") == want_tags
        )
        if want_skip:
            if unchanged and status == MANIFEST_STATUS_SKIPPED:
                continue
        elif (
            unchanged
            and status in {MANIFEST_STATUS_OK, MANIFEST_STATUS_DUPLICATE}
            and (not want_prefer or str(entry.reader or "") == want_prefer)
        ):
            if status == MANIFEST_STATUS_OK or _has_canonical(store, key, sha256):
                continue
        elif unchanged and status == MANIFEST_STATUS_FAILED:
            continue
        ops.append(ChangeOp(CHANGE_EDIT, key))
        known.add(key)
    for key in (
        *plan.orphan_spans,
        *plan.span_mismatches,
        *plan.orphan_needles,
        *plan.needle_mismatches,
    ):
        if key in known:
            continue
        if key in scanned:
            ops.append(ChangeOp(CHANGE_EDIT, key))
            known.add(key)
        elif key not in removed:
            ops.append(ChangeOp(CHANGE_REMOVE, key))
            known.add(key)
    return ChangeBatch(corpus_id=plan.corpus_id, root_id=plan.root_id, ops=tuple(ops))


def ingest_changes(
    settings: Settings,
    batch: ChangeBatch,
    *,
    embeddings=None,
    store: CorpusStore | None = None,
    on_status=None,
    on_progress=None,
    reconcile: bool = False,
    verify_hashes: bool = False,
    allow_mass_delete: bool = False,
) -> int:
    """Apply a ChangeBatch through the incremental writer. Empty batches do not scan."""
    from grain.ingest import Ingestor

    plan = plan_changes(
        settings,
        batch,
        store=store,
        skip_missing=reconcile,
        allow_unreadable=reconcile,
    )
    if not plan.ops:
        if reconcile:
            # A full scan with nothing to apply still reclaims expired storage.
            maintainer = store
            if maintainer is None or not getattr(maintainer, "_writable", False):
                maintainer = open_store_for_write(settings)
            try:
                maintainer.reclaim_expired()
            finally:
                if maintainer is not store:
                    maintainer.close()
        return 0
    close = False
    writer = store
    if writer is not None and not getattr(writer, "_writable", False):
        writer = None
    if writer is None:
        writer = open_store_for_write(settings)
        close = True
    try:
        ingestor = Ingestor(
            settings,
            embeddings=embeddings,
            store=writer,
            plan=plan,
        )
        ingestor._reconcile = reconcile
        ingestor.verify_hashes = verify_hashes
        ingestor.allow_mass_delete = allow_mass_delete
        return ingestor.run(
            rebuild=False, on_status=on_status, on_progress=on_progress
        )
    finally:
        if close:
            writer.close()
