#!/usr/bin/env python3
"""Synthetic lifecycle benchmark for the guarded runner (checkpoint 0B).

Run it only through the isolated runner::

    uv run --no-sync python -m tests._isolation --bench > bench.json

The runner prints a JSON report on stdout and a summary on stderr. Compare two
reports outside the sandbox (stdlib only, reads nothing else)::

    python scripts/bench_lifecycle.py --compare old.json new.json

Corpus content, embed counts and result ids must agree; timings, disk and
memory are reported side by side.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import multiprocessing
import os
import platform
import shutil
import statistics
import sys
import time
import zlib
from pathlib import Path
from typing import Any

SCHEMA = 1
DOCUMENTS = 200
SECTIONS = 6
CYCLES = 20
EMBED_DIM = 64
EDIT_DOCUMENT = 5
WORKER_TIMEOUT_S = 900

QUERIES = (
    "lockout procedure for the conveyor drive",
    "MX-007-2",
    "confined space atmosphere testing",
    "hydraulic press torque inspection",
    "29 CFR 1910.147 energy isolation",
    "bearing lubrication interval",
)

_EQUIPMENT = (
    "conveyor drive", "hydraulic press", "spindle bearing", "air compressor",
    "boiler feed pump", "overhead crane", "packaging line", "cooling tower",
)
_AREAS = (
    "north bay", "south annex", "east foundry", "west mill",
    "press hall", "boiler room", "shipping dock", "tool crib", "assembly wing",
)
_TOPICS = (
    ("Lockout", "Apply a personal lock to each energy isolating device and verify zero energy before servicing."),
    ("Confined space", "Test the atmosphere for oxygen, flammable gas and toxic vapor before entry."),
    ("Torque", "Torque the mounting bolts in a star pattern and record the wrench calibration date."),
    ("Lubrication", "Grease the bearing at the stated interval and wipe excess lubricant from the seals."),
    ("Inspection", "Inspect guards, hoses and fittings for wear, leaks and missing fasteners."),
    ("Records", "Keep signed inspection records for at least one year and review them annually."),
    ("Ventilation", "Provide continuous forced-air ventilation and retest after any interruption."),
)
_DETAILS = (
    "Stop work if any reading is outside the permitted range.",
    "Use only tools rated for the system voltage and pressure.",
    "Notify the shift supervisor before returning the equipment to service.",
    "Replace damaged components with parts of the same rating.",
    "Attach a tag that names the worker and the date.",
)
# Distinct per-document focus phrases ensure strictly ordered top-k scores
# without cutoff ties across rebuilds.
_FOCUS = (
    "conveyor drive lockout energy isolation",
    "confined space atmosphere testing oxygen",
    "hydraulic press torque inspection bolts",
    "bearing lubrication interval grease seals",
    "lockout procedure conveyor drive verification",
    "atmosphere testing confined space ventilation",
    "torque inspection hydraulic press calibration",
    "lubrication interval spindle bearing maintenance",
)


def document_text(index: int, *, edited: bool = False) -> str:
    """Deterministic synthetic maintenance procedure; no randomness."""
    equipment = _EQUIPMENT[index % len(_EQUIPMENT)]
    area = _AREAS[index % len(_AREAS)]
    lines = [f"Maintenance record {index:03d}: {equipment} ({area}).", ""]
    for section in range(SECTIONS):
        title, body = _TOPICS[(index + section) % len(_TOPICS)]
        detail = _DETAILS[(index * 3 + section) % len(_DETAILS)]
        # Vary document length and token mix deterministically so top-k vector
        # and BM25 scores do not tie at the retrieval cutoff.
        filler = " ".join(f"check{index % 17}_{k}" for k in range((index + section) % 5 + 1))
        extra = ""
        if section == 0 and index < len(_FOCUS) * 4:
            repeat = 4 - (index // len(_FOCUS))
            extra = " " + " ".join([_FOCUS[index % len(_FOCUS)]] * repeat) + "."
        if section == 0 and index % 25 == 0:
            # 8 of 200 documents cite 29 CFR 1910.147 (< needle_limit of 25).
            extra += " Compliance reference: 29 CFR 1910.147 energy isolation standard."
        paragraph = (
            f"{title} guidance for the {equipment} in the {area}, unit {index + 100}. "
            f"Refer to document MX-{index:03d}-{section} before starting any maintenance work. "
            f"{body} {detail}{extra} "
            f"Scheduled service interval is {(index % 4 + 1) * 250} operating hours ({filler})."
        )
        if edited and section == 2:
            paragraph += " Revised: verify the guard interlock before restart."
        lines.extend([paragraph, ""])
    return "\n".join(lines)


def write_corpus(raw: Path, documents: int) -> dict[str, int]:
    raw.mkdir(parents=True)
    total = 0
    for index in range(documents):
        suffix = ".md" if index % 3 == 0 else ".txt"
        data = document_text(index).encode("utf-8")
        (raw / f"proc-{index:03d}{suffix}").write_bytes(data)
        total += len(data)
    return {"documents": documents, "bytes": total}


def edit_path(raw: Path) -> Path:
    suffix = ".md" if EDIT_DOCUMENT % 3 == 0 else ".txt"
    return raw / f"proc-{EDIT_DOCUMENT:03d}{suffix}"


class ToyEmbeddings:
    """Token-hash embeddings: stable across processes, no model or GPU."""

    def __init__(self) -> None:
        self.document_texts = 0
        self.document_batches = 0
        self.queries = 0

    @staticmethod
    def vector(text: str) -> list[float]:
        vec = [0.0] * EMBED_DIM
        token = []
        for ch in text.lower() + " ":
            if ch.isalnum():
                token.append(ch)
            elif token:
                vec[zlib.crc32("".join(token).encode()) % EMBED_DIM] += 1.0
                token = []
        norm = sum(x * x for x in vec) ** 0.5
        if not norm:
            return [1.0] + [0.0] * (EMBED_DIM - 1)
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_texts += len(texts)
        self.document_batches += 1
        return [self.vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries += 1
        return self.vector(text)

    def snapshot(self) -> tuple[int, int, int]:
        return (self.document_texts, self.document_batches, self.queries)


def _proc_status(pid: str = "self") -> dict[str, int]:
    """VmRSS/VmHWM in bytes from /proc (Linux)."""
    out: dict[str, int] = {}
    try:
        with open(f"/proc/{pid}/status", encoding="ascii") as fh:
            for line in fh:
                key, _, value = line.partition(":")
                if key in ("VmRSS", "VmHWM"):
                    out[key] = int(value.split()[0]) * 1024
    except OSError:
        pass
    return out


def _reset_peak() -> bool:
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as fh:
            fh.write("5")
        return True
    except OSError:
        return False


def _rss(peak_reset: bool) -> dict[str, Any]:
    status = _proc_status()
    return {
        "current_bytes": status.get("VmRSS"),
        "peak_bytes": status.get("VmHWM"),
        "peak_scope": "phase" if peak_reset else "process",
    }


def disk_usage(root: Path) -> dict[str, int]:
    apparent = allocated = files = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            st = os.lstat(os.path.join(dirpath, name))
            apparent += st.st_size
            allocated += st.st_blocks * 512
            files += 1
    return {"apparent_bytes": apparent, "allocated_bytes": allocated, "files": files}


def table_stats(lance_dir: Path) -> dict[str, dict[str, Any]]:
    """Read-only Lance version/fragment counts for every table."""
    import lancedb

    if not lance_dir.is_dir():
        return {}
    db = lancedb.connect(str(lance_dir))
    listing = db.list_tables()
    names = listing.tables if hasattr(listing, "tables") else list(listing)
    out: dict[str, dict[str, Any]] = {}
    for name in sorted(names):
        tbl = db.open_table(name)
        stats = tbl.stats()
        fragments = stats.get("fragment_stats") or {}
        out[name] = {
            "version": int(tbl.version),
            "versions_retained": len(tbl.list_versions()),
            "rows": int(stats.get("num_rows", 0)),
            "deleted_rows": int(stats.get("num_deleted_rows", 0)),
            "fragments": int(fragments.get("num_fragments", 0)),
            "small_fragments": int(fragments.get("num_small_fragments", 0)),
            "indices": int(stats.get("num_indices", 0)),
            "data_bytes": int(stats.get("total_bytes", 0)),
        }
    return out


def corpus_state(store, tables: dict[str, dict[str, Any]]) -> dict[str, Any]:
    digest = hashlib.sha256()
    spans = sorted((str(row["id"]), str(row["text"])) for row in store.iter_spans())
    for span_id, text in spans:
        digest.update(span_id.encode() + b"\0" + text.encode() + b"\n")
    return {
        "spans": len(spans),
        "manifest": len(store.list_manifest()),
        "needles": (
            int(store._con.execute("SELECT count(*) FROM needles").fetchone()[0])
            if hasattr(store, "_con")
            else tables.get(f"{store.table_name}__needles", {}).get("rows", 0)
        ),
        "digest": digest.hexdigest(),
    }


def _settings(root: Path):
    from mill.config import Settings

    return Settings(
        openai_base_url="http://127.0.0.1:9/v1",
        openai_api_key="local",
        llm_model="bench",
        embedding_model="toy-hash-64",
        raw_docs_dir=root / "raw",
        lance_dir=root / "lance",
        store_backend="lance",
        collection_name="corpus",
        top_k=5,
        min_cosine=0.0,
        chunk_size=400,
        chunk_overlap=50,
        llm_temperature=0.0,
        llm_max_tokens=128,
        llm_thinking_budget=None,
        context_window=2048,
        allow_external_calls=False,
        embedding_refresh=False,
        reranker_model=None,
        language_packs=("en",),
        context_packs=("base", "industrial"),
    )


def _hit_row(hit: dict[str, Any]) -> list[Any]:
    """[id, origin, score, needle]; scores rounded so float noise cannot split ties."""
    if "cosine" in hit:
        origin, score = "vector", round(float(hit["cosine"]), 6)
    elif "bm25" in hit:
        origin, score = "lexical", round(float(hit["bm25"]), 6)
    else:
        origin, score = "needle", None
    return [str(hit["id"]), origin, score, bool(hit.get("needle"))]


def _vram() -> dict[str, Any]:
    torch = sys.modules.get("torch")
    if torch is None:
        return {"available": False, "reason": "torch not loaded"}
    try:
        if not torch.cuda.is_available():
            return {"available": False, "reason": "no CUDA device visible"}
        return {"available": True, "peak_allocated_bytes": int(torch.cuda.max_memory_allocated())}
    except Exception as exc:  # pragma: no cover - driver specific
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def _require_isolation(root: Path) -> None:
    # Only sitecustomize in the isolated interpreter should have armed this
    # module. Do not import the test runner or Mill in standalone --compare.
    runner = sys.modules.get("tests._isolation")
    if runner is None:
        raise RuntimeError("benchmark requires the isolated runner")
    runner.require_bench_isolation(root)


def _hit_ids(hits: list[list[Any]]) -> list[str]:
    ids = [row[0] for row in hits]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate retrieval ID")
    return ids


def _query_cycle(
    mill, cycle: int, first: dict[str, list[list[Any]]] | None
) -> dict[str, list[list[Any]]]:
    mill.reset_index_handle()
    results = {}
    for query in QUERIES:
        hits = [_hit_row(hit) for hit in mill.retrieve(query)]
        ids = _hit_ids(hits)
        if [str(hit["id"]) for hit in mill.resolve(ids)] != ids:
            raise RuntimeError(f"resolution mismatch in cycle {cycle}: {query!r}")
        if first is not None and hits != first[query]:
            raise RuntimeError(f"unstable retrieval results in cycle {cycle}: {query!r}")
        results[query] = hits
    return results


def run_workload(root: Path, documents: int, cycles: int) -> dict[str, Any]:
    """Execute the scenarios in this process. ``root`` must not exist yet."""
    _require_isolation(root)
    if documents <= EDIT_DOCUMENT or cycles < 1:
        raise ValueError(f"need more than {EDIT_DOCUMENT} documents and at least one cycle")
    started = time.perf_counter()
    from grain.ingest import Ingestor
    from grain.store import open_store_for_write
    from mill.runtime import Mill

    import_s = time.perf_counter() - started
    import_peak = _proc_status().get("VmHWM")
    settings = _settings(root)
    root.mkdir(parents=True)
    # Keep both policy lookups local even if the sandbox gains config fixtures.
    for name in ("readers.review.yaml", "needles.yaml"):
        (root / name).write_text("{}\n", encoding="utf-8")
    fixture = write_corpus(settings.raw_docs_dir, documents)
    emb = ToyEmbeddings()
    phases: list[dict[str, Any]] = []

    def ingest_phase(name: str) -> None:
        peak_reset = _reset_peak()
        before = emb.snapshot()
        t0 = time.perf_counter()
        store = open_store_for_write(settings)
        written = Ingestor(settings, embeddings=emb, store=store).run()
        wall = time.perf_counter() - t0
        after = emb.snapshot()
        tables = table_stats(store.path)
        phases.append(
            {
                "name": name,
                "wall_s": wall,
                "written": written,
                "embed_texts": after[0] - before[0],
                "embed_batches": after[1] - before[1],
                "corpus": corpus_state(store, tables),
                "tables": tables,
                "disk": disk_usage(settings.lance_dir),
                "worker_rss": _rss(peak_reset),
            }
        )

    ingest_phase("cold_ingest")
    ingest_phase("noop_ingest")
    edited = edit_path(settings.raw_docs_dir)
    edited.write_text(document_text(EDIT_DOCUMENT, edited=True), encoding="utf-8")
    ingest_phase("one_file_edit")

    peak_reset = _reset_peak()
    mill = Mill(settings)
    mill._embeddings = emb
    before = emb.snapshot()
    cycle_rows: list[dict[str, Any]] = []
    first: dict[str, list[list[Any]]] | None = None
    t0 = time.perf_counter()
    for cycle in range(1, cycles + 1):
        c0 = time.perf_counter()
        results = _query_cycle(mill, cycle, first)
        if first is None:
            first = results
        cycle_rows.append(
            {"wall_s": time.perf_counter() - c0, "rss_bytes": _proc_status().get("VmRSS")}
        )
    wall = time.perf_counter() - t0
    walls = [row["wall_s"] for row in cycle_rows]
    rss = [row["rss_bytes"] for row in cycle_rows if row["rss_bytes"] is not None]
    tables = table_stats(mill.store.path)
    phases.append(
        {
            "name": "query_reload",
            "wall_s": wall,
            "cycles": cycles,
            "queries_per_cycle": len(QUERIES),
            "query_embeds": emb.snapshot()[2] - before[2],
            "first_cycle_s": walls[0] if walls else None,
            "post_warmup_median_s": statistics.median(walls[1:]) if len(walls) > 1 else None,
            "rss_first_cycle_bytes": rss[0] if rss else None,
            "rss_last_cycle_bytes": rss[-1] if rss else None,
            "per_cycle": cycle_rows,
            "results": first or {},
            "stable_across_cycles": True,
            "corpus": corpus_state(mill.store, tables),
            "tables": tables,
            "disk": disk_usage(settings.lance_dir),
            "worker_rss": _rss(peak_reset),
        }
    )
    peaks = [p["worker_rss"]["peak_bytes"] for p in phases if p["worker_rss"]["peak_bytes"] is not None]
    if import_peak is not None:
        peaks.append(import_peak)
    try:
        import lancedb

        lancedb_version = lancedb.__version__
    except Exception:  # pragma: no cover
        lancedb_version = "unknown"
    return {
        "fixture": {
            **fixture,
            "root": str(root),
            "sections_per_document": SECTIONS,
            "edited_document": edited.name,
            "queries": list(QUERIES),
            "embedding": f"toy-hash-{EMBED_DIM}",
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
        "environment": {
            "python": platform.python_version(),
            "lancedb": lancedb_version,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "worker_import_s": import_s,
        "worker_peak_rss_bytes": max(peaks) if peaks else None,
        "phases": phases,
        "vram": _vram(),
    }


def _worker(root: str, documents: int, cycles: int, conn) -> None:
    try:
        with contextlib.redirect_stdout(sys.stderr):
            report = run_workload(Path(root), documents, cycles)
        conn.send(("ok", report))
    except BaseException as exc:
        try:
            conn.send(("error", f"{type(exc).__name__}: {exc}"))
        except OSError:
            pass
        raise
    finally:
        conn.close()


def run_bench(root: Path, *, documents: int = DOCUMENTS, cycles: int = CYCLES) -> dict[str, Any]:
    """Run the workload in a spawned worker and add parent-side measurements."""
    _require_isolation(root)
    if root.exists():
        raise RuntimeError(f"bench root already exists: {root}")
    parent_start = _proc_status()
    ctx = multiprocessing.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=_worker, args=(str(root), documents, cycles, send))
    t0 = time.perf_counter()
    exitcode: int | None = None
    try:
        worker.start()
        send.close()
        if not recv.poll(WORKER_TIMEOUT_S):
            raise RuntimeError(f"bench worker produced no report in {WORKER_TIMEOUT_S} s")
        try:
            status, payload = recv.recv()
        except EOFError:
            worker.join(5)
            raise RuntimeError(
                f"bench worker exited before reporting (exit code {worker.exitcode})"
            ) from None
        worker.join(60)
        exitcode = worker.exitcode
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
            exitcode = worker.exitcode
        if worker.pid is not None:
            worker.close()
        recv.close()
        shutil.rmtree(root, ignore_errors=True)
    if status != "ok":
        raise RuntimeError(f"bench worker failed: {payload}")
    if exitcode != 0:
        raise RuntimeError(f"bench worker exited with code {exitcode}")
    parent_end = _proc_status()
    payload.update(
        {
            "schema": SCHEMA,
            "total_wall_s": time.perf_counter() - t0,
            "parent_rss": {
                "start_bytes": parent_start.get("VmRSS"),
                "end_bytes": parent_end.get("VmRSS"),
                "peak_bytes": parent_end.get("VmHWM"),
            },
        }
    )
    return payload


def result_groups(hits: list[list[Any]]) -> dict[str, Any]:
    """Tie-tolerant view of one query's hits for comparing runs.

    Ids within an equal-(origin, score) tie are compared as a set so rebuild
    row order does not cause false diffs; every group's score and size are
    checked. Needle matches are compared as one set whether they upgraded a
    ranked hit or were appended.
    """
    _hit_ids(hits)
    groups: list[dict[str, Any]] = []
    for span_id, origin, score, _needle in hits:
        if origin == "needle":
            continue
        if groups and (groups[-1]["kind"], groups[-1]["score"]) == (origin, score):
            groups[-1]["ids"].append(span_id)
        else:
            groups.append({"kind": origin, "score": score, "ids": [span_id]})
    ranked = [
        {"kind": g["kind"], "score": g["score"], "size": len(g["ids"]), "ids": sorted(g["ids"])}
        for g in groups
    ]
    needles = sorted(span_id for span_id, _origin, _score, needle in hits if needle)
    return {"ranked": ranked, "needles": needles}


def content_signature(report: dict[str, Any]) -> dict[str, Any]:
    """Fields that must match between runs: fixture, writes, embeds, content, results."""
    phases = {}
    for phase in report["phases"]:
        keep = {"corpus": phase["corpus"]}
        for key in ("written", "embed_texts", "embed_batches", "query_embeds", "stable_across_cycles"):
            if key in phase:
                keep[key] = phase[key]
        if phase["name"] == "query_reload" and phase.get("stable_across_cycles") is not True:
            raise ValueError("unstable or unverified query/reload results")
        if "results" in phase:
            keep["results"] = {q: result_groups(h) for q, h in phase["results"].items()}
        phases[phase["name"]] = keep
    return {"schema": report.get("schema"), "fixture": report["fixture"], "phases": phases}


def storage_signature(report: dict[str, Any]) -> dict[str, Any]:
    return {
        phase["name"]: {
            name: {k: t[k] for k in ("version", "versions_retained", "rows", "fragments", "indices")}
            for name, t in phase["tables"].items()
        }
        for phase in report["phases"]
    }


def _diff(a: Any, b: Any, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for key in sorted(set(a) | set(b), key=str):
            sub = f"{path}.{key}" if path else str(key)
            if key not in a or key not in b:
                out.append(f"{sub}: present only in {'second' if key not in a else 'first'}")
            else:
                out.extend(_diff(a[key], b[key], sub))
        return out
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def compare_reports(a: dict[str, Any], b: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (content differences, storage differences)."""
    try:
        content = _diff(content_signature(a), content_signature(b))
    except ValueError as exc:
        # Two equally invalid reports are not a successful comparison.
        content = [f"invalid benchmark report: {exc}"]
    return content, _diff(storage_signature(a), storage_signature(b))


def _mib(value: Any) -> str:
    return "n/a" if value is None else f"{value / 2**20:.1f} MiB"


def _secs(value: Any) -> str:
    return "n/a" if value is None else f"{value:.3f} s"


def summarize(report: dict[str, Any]) -> str:
    fx = report["fixture"]
    lines = [
        f"bench fixture: {fx['documents']} documents, {fx['bytes']} bytes, "
        f"{len(fx['queries'])} queries, embedding {fx['embedding']}",
        f"worker import {report['worker_import_s']:.2f} s; total {report['total_wall_s']:.2f} s",
    ]
    for phase in report["phases"]:
        corpus = phase["corpus"]
        spans = phase["tables"].get("corpus", {})
        head = (
            f"{phase['name']:<14} {phase['wall_s']:7.2f} s  spans={corpus['spans']} "
            f"needles={corpus['needles']} v={spans.get('version')} "
            f"retained={spans.get('versions_retained')} frags={spans.get('fragments')} "
            f"disk={phase['disk']['allocated_bytes']} B "
            f"rss={_mib(phase['worker_rss']['current_bytes'])} "
            f"peak={_mib(phase['worker_rss']['peak_bytes'])}"
        )
        if "embed_texts" in phase:
            head += f"  written={phase['written']} embeds={phase['embed_texts']}"
        else:
            head += (
                f"  cycles={phase['cycles']} first={_secs(phase['first_cycle_s'])} "
                f"median={_secs(phase['post_warmup_median_s'])} "
                f"rss {_mib(phase['rss_first_cycle_bytes'])} -> "
                f"{_mib(phase['rss_last_cycle_bytes'])} stable={phase['stable_across_cycles']}"
            )
        lines.append(head)
    vram = report["vram"]
    lines.append(
        "vram: "
        + (_mib(vram["peak_allocated_bytes"]) if vram.get("available") else f"unavailable ({vram['reason']})")
    )
    lines.append(
        f"parent rss {_mib(report['parent_rss']['end_bytes'])} "
        f"(peak {_mib(report['parent_rss']['peak_bytes'])}); "
        f"worker peak {_mib(report['worker_peak_rss_bytes'])}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compare", nargs=2, metavar=("FIRST", "SECOND"), type=Path, required=True)
    args = parser.parse_args(argv)
    first, second = (json.loads(p.read_text(encoding="utf-8")) for p in args.compare)
    content, storage = compare_reports(first, second)
    for line in storage:
        print(f"storage differs: {line}")
    for line in content:
        print(f"CONTENT DIFFERS: {line}")
    for name in ("first", "second"):
        report = first if name == "first" else second
        print(f"--- {name}\n{summarize(report)}")
    return 1 if content else 0


if __name__ == "__main__":
    sys.exit(main())
