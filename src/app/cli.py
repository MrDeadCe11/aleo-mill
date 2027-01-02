"""CLI over the Mill data-processing façades (zero LLM required by default).

  aleo-mill doctor [--chat] [--discover]
  aleo-mill status [--json]
  aleo-mill ingest [--rebuild] [--verify-hashes] [--allow-mass-delete]
  aleo-mill watch [--once] [--status] [--json]
  aleo-mill roots list|add|relocate|remove [--prune]
  aleo-mill needles discover|apply|import|export
  aleo-mill query "…" [--k N] [--top-n N] [--full] [--llm-stages S] [--no-log] [--json]
  aleo-mill retrieve "…" [--k N] [--min-cosine F] [--full] [--json]
  aleo-mill resolve ID [ID…] [--json] [--expand] [--expand-budget N]
  aleo-mill config show|set|reset
  aleo-mill readers
  aleo-mill compare-readers [--readers IDS] [--timeout SEC] [--from-sidecars] [--rebuild] [--llm] [--all-readers]
  aleo-mill review status|list|shortlist|set|clear|import|export
  aleo-mill models install|verify|list|prune|export|import
  aleo-mill maintenance check-perms [--fix]
  aleo-mill maintenance purge
  aleo-mill maintenance archive-runs
  aleo-mill runs export --out PATH [--since DAY] [--until DAY]
  aleo-mill runs clear-archive --yes [--through DAY]
  aleo-mill gui
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, NoReturn

import typer

from app.lifecycle import open_mill
from app.open_doc import document_uri, osc8_link
from grain.ingest import corpus_coverage_for, format_coverage
from grain.retrieve import format_context, passage_label
from grain.spans import hits_to_span_refs, to_span, to_span_ref
from grain.store.corpus import (
    apply_private_umask,
    check_private_permissions,
    chmod_owner_only,
    configured_roots,
)
from mill.config import (
    CONFIG_SPECS,
    default_dotenv_path,
    dotenv_file_map,
    format_spec_value,
    load_settings,
    spec_is_overridden,
    parse_llm_stages,
    probe_chat,
    redact_spec_value,
    reset_env_values,
    save_env_values,
    spec_for,
    validate_saved_config_updates,
)
from mill.progress import CliProgress

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Aleo Mill — local grain-to-flour corpus digester",
)


@app.callback()
def _cli_entry() -> None:
    apply_private_umask()


def _status_err(text: str) -> None:
    print(text, file=sys.stderr)


def _fail(message: str) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


def _progress() -> CliProgress:
    return CliProgress()


def _citation_label(
    source: str,
    page: object | None = None,
    path: str | None = None,
) -> str:
    label = str(source or "?")
    if page is not None and str(page) != "":
        label = f"{label} p.{int(page)}"
    target = str(path or "").strip()
    if target and sys.stdout.isatty():
        page_n = int(page) if page is not None and str(page) != "" else None
        return osc8_link(label, document_uri(target, page_n))
    return label


@app.command("doctor")
def doctor(
    chat: bool = typer.Option(
        False,
        "--chat",
        help="Also probe the optional local LLM endpoint.",
    ),
    discover: bool = typer.Option(
        False,
        "--discover",
        help="If configured LLM URL is down, try common local ports.",
    ),
) -> None:
    """Check .env, corpus paths, and (when enabled) the optional LLM endpoint."""
    settings = load_settings()
    typer.echo(f"raw: {settings.raw_docs_dir}")
    typer.echo(
        f"store: {settings.store_backend} ({settings.store_dir} / {settings.collection_name})"
    )
    typer.echo(f"embeddings: {settings.embedding_model}")
    typer.echo(f"reranker: {settings.reranker_model or '(disabled)'}")
    typer.echo(f"ingest_batch_size: {settings.ingest_batch_size}")
    try:
        from grain.store import open_store

        stamp = open_store(settings).read_stamp()
        typer.echo(f"index_stamp: {stamp or '(none)'}")
    except Exception as exc:
        typer.echo(f"index_stamp: (unavailable: {exc})")
    typer.echo(
        f"llm_stages: {', '.join(settings.llm_stages) if settings.llm_stages else '(none — LLM-free)'}"
    )
    _echo_readers(settings)
    typer.echo("models:")
    _echo_models()

    if not chat and not settings.llm_stages:
        return

    typer.echo(f"llm_endpoint: base={settings.openai_base_url} model={settings.llm_model}")
    probe = probe_chat(settings, discover=discover)
    if not probe.ok or probe.settings is None:
        typer.echo(f"llm: FAIL — {probe.error}", err=True)
        raise typer.Exit(code=1)

    resolved = probe.settings
    typer.echo(f"llm: OK — {probe.base_url}")
    typer.echo(f"served_model: {probe.served_model}")
    typer.echo(f"using_model: {resolved.llm_model}")


def _echo_readers(settings) -> None:
    from grain.readers import configured_allow_disable, list_readers, reader_state

    allow, disabled = configured_allow_disable(
        ",".join(settings.readers),
        ",".join(settings.readers_disable),
    )
    allow_set = set(allow) if allow is not None else None
    typer.echo("readers:")
    for reader in list_readers():
        state = reader_state(
            reader, disabled=set(disabled), allow=allow_set,
            allow_external_calls=settings.allow_external_calls,
        )
        typer.echo(f"  {reader.id}: {state}")


@app.command("readers")
def readers_cmd() -> None:
    """List registered document readers and whether each is active, disabled, or unavailable."""
    settings = load_settings()
    _echo_readers(settings)


@app.command("compare-readers")
def compare_readers_cmd(
    readers: str = typer.Option(
        "",
        "--readers",
        help="Allow-list override (same shape as READERS). Empty uses settings.",
    ),
    timeout: int | None = typer.Option(
        None,
        "--timeout",
        min=0,
        help="Per-reader timeout in seconds. Defaults to READER_TIMEOUT_S (0 = off).",
    ),
    out: str = typer.Option(
        "",
        "--out",
        help="Diff JSONL path (default: corpora/<id>/reports/YYYYMMDD-HHMMSS-reader-diff.jsonl).",
    ),
    from_sidecars: bool = typer.Option(
        False,
        "--from-sidecars",
        help="Reflag existing Mill sidecars without re-running readers.",
    ),
    rebuild: bool = typer.Option(
        False,
        "--rebuild",
        help="Re-run every enabled reader even when shadows are current.",
    ),
    llm: bool = typer.Option(
        False,
        "--llm",
        help="Opt-in local LLM shortlist for flagged diffs (advisory; does not index).",
    ),
    all_readers: bool = typer.Option(
        False,
        "--all-readers",
        help="Run every enabled PDF reader instead of the tiered default.",
    ),
) -> None:
    """Compare PDF readers. Reuse current shadows unless --rebuild or files changed."""
    from dataclasses import replace

    from grain.compare import compare_readers, flagged_rows, format_side_by_side
    from grain.readers.review import suggested_path
    from mill.models import ModelError

    settings = load_settings()
    if all_readers:
        settings = replace(settings, compare_all_readers=True)
    bar = _progress()
    try:
        result = compare_readers(
            settings,
            readers_raw=readers or None,
            timeout_s=timeout,
            report_path=None if not out.strip() else Path(out),
            on_status=bar.status,
            on_progress=bar.progress,
            from_sidecars=from_sidecars,
            force=rebuild,
            llm=llm,
        )
    except ModelError as exc:
        bar.close()
        _fail(str(exc))
    finally:
        bar.close()
    typer.echo(f"report: {result.report_path}")
    typer.echo(f"sidecars: {result.structure_dir}")
    typer.echo(
        f"files={result.files} flagged_files={result.flagged_files} "
        f"flagged_pages={result.flagged_pages}"
    )
    if llm:
        header = result.rows[0] if result.rows else {}
        typer.echo(f"suggested: {suggested_path(settings)}")
        typer.echo(
            f"llm_model={header.get('llm_model') or '(none)'} "
            f"suggested={header.get('llm_suggested', 0)} "
            f"pending_llm={header.get('llm_pending', 0)} "
            f"failed={header.get('llm_failed', 0)}"
        )
        if header.get("llm_error"):
            typer.echo(f"llm_error: {header.get('llm_error')}")
    for row in flagged_rows(result.rows):
        if row.get("kind") != "file_flag":
            continue
        typer.echo("---")
        typer.echo(format_side_by_side(row).rstrip())


@app.command("status")
def status_cmd(
    as_json: bool = typer.Option(False, "--json", help="Emit coverage as JSON."),
) -> None:
    """Corpus coverage vs the index."""
    from grain.compare import latest_diff_report, load_diff_rows
    from grain.readers.review import load_review, queue_stats

    from grain.store import open_store
    from grain.structure import ok_sidecar_coverage

    settings = load_settings()
    store = open_store(settings)
    coverage = corpus_coverage_for(settings, store=store)
    _present, missing_sidecars = ok_sidecar_coverage(settings, store)
    review = load_review(settings)
    latest = latest_diff_report(settings=settings)
    stats = (
        queue_stats(
            load_diff_rows(latest),
            review,
            raw_docs_dir=settings.raw_docs_dir,
            roots=configured_roots(settings),
        )
        if latest is not None
        else None
    )
    if as_json:
        payload: dict[str, Any] = {
            "corpus": len(coverage.corpus),
            "ingested": len(coverage.ingested),
            "missing": [str(p) for p in coverage.missing],
            "extra": [str(p) for p in coverage.extra],
            "failed": [str(p) for p in coverage.failed],
            "stale": [str(p) for p in getattr(coverage, "stale", ())],
            "duplicates": [str(p) for p in coverage.duplicates],
            "skipped": [str(p) for p in getattr(coverage, "skipped", ())],
            "sidecars_missing": [str(p) for p in missing_sidecars],
            "review_store": "state.db",
            "review_pending": stats.pending if stats is not None else 0,
            "review_preferred": stats.preferred_files if stats is not None else sum(1 for e in review.files.values() if e.prefer),
            "review_skipped": stats.skipped_files if stats is not None else sum(1 for e in review.files.values() if e.skip_index),
            "corpus_id": getattr(store, "corpus_id", ""),
            "stamp": store.read_stamp() if hasattr(store, "read_stamp") else "",
        }
        from grain.watch import probe_root_health, read_watch_status

        payload["watch"] = read_watch_status(settings)
        payload["roots"] = probe_root_health(settings)
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    typer.echo(format_coverage(coverage))
    if missing_sidecars:
        typer.echo(f"{len(missing_sidecars)} ingested files missing structure sidecars.")
    elif coverage.ingested:
        typer.echo("Structure sidecars are present for indexed files.")
    if stats is not None:
        typer.echo(
            f"Reader review ({latest.name}): {stats.pending} pending "
            f"({stats.pending_files} files, {stats.pending_pages} pages), "
            f"{stats.reviewed}/{stats.total_flagged} reviewed, "
            f"{stats.preferred_files} prefer, {stats.skipped_files} skip_index."
        )
    from grain.watch import format_monitor_status

    typer.echo(format_monitor_status(settings))


@app.command("watch")
def watch_cmd(
    once: bool = typer.Option(False, "--once", help="Catch up once, then exit."),
    status_only: bool = typer.Option(
        False, "--status", help="Print monitor and root health, then exit."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit monitor status as JSON."),
) -> None:
    """Poll corpus roots and ingest settled changes. No listening sockets."""
    from grain.store import init_corpus
    from grain.watch import format_monitor_status, probe_root_health, read_watch_status

    settings = load_settings()
    if status_only or as_json:
        if as_json:
            payload = read_watch_status(settings)
            payload["roots"] = probe_root_health(settings)
            typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
            return
        typer.echo(format_monitor_status(settings))
        return
    try:
        init_corpus(settings)
    except Exception as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    mill, report = open_mill(
        settings,
        warmup=True,
        chat=False,
        embeddings=True,
        reranker=False,
        index=True,
    )
    if report is not None and not report.embeddings_ok:
        mill.close()
        typer.echo("; ".join(report.errors) or "embeddings failed", err=True)
        raise typer.Exit(code=1)
    try:
        mill.watch(once=once, on_status=lambda message: typer.echo(message, err=True))
    except Exception as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    finally:
        mill.close()
    typer.echo(format_monitor_status(settings))


@app.command("ingest")
def ingest_cmd(
    rebuild: bool = typer.Option(False, "--rebuild"),
    verify_hashes: bool = typer.Option(False, "--verify-hashes"),
    allow_mass_delete: bool = typer.Option(False, "--allow-mass-delete"),
) -> None:
    """Chunk + index data/raw into the vector store (no LLM).

    --rebuild wipes the index, runs the PDF reader bakeoff when two or more
    readers are enabled, then indexes reviewed/default flour.
    Incremental ingest reuses current shadows and applies review prefers.
    """
    bar = _progress()
    from grain.store import init_corpus

    try:
        init_corpus(load_settings())
    except Exception as exc:
        bar.close()
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    mill, report = open_mill(
        warmup=True,
        chat=False,
        embeddings=True,
        reranker=False,
        index=True,
        on_status=bar.status,
        on_progress=bar.progress,
    )
    if report is not None and not report.embeddings_ok:
        bar.close()
        typer.echo("; ".join(report.errors) or "embeddings failed", err=True)
        raise typer.Exit(code=1)

    from grain.ingest import RebuildAbortedError
    from grain.store.corpus import CorpusError
    from mill.models import ModelError

    try:
        written = mill.ingest(
            rebuild=rebuild,
            on_status=bar.status,
            on_progress=bar.progress,
            verify_hashes=verify_hashes,
            allow_mass_delete=allow_mass_delete,
        )
        bar.close()
    except (CorpusError, RebuildAbortedError, ModelError) as exc:
        bar.close()
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except Exception:
        bar.close()
        raise
    coverage = corpus_coverage_for(mill.settings, store=mill.store)
    typer.echo(f"Wrote {written} chunks.")
    typer.echo(format_coverage(coverage))


@app.command("query")
def query_cmd(
    question: str = typer.Argument(...),
    k: int | None = typer.Option(None, "--k", min=1, help="Override TOP_K recall pool."),
    top_n: int | None = typer.Option(
        None, "--top-n", min=1, help="Max spans returned after rerank."
    ),
    full: bool = typer.Option(
        False,
        "--full",
        help="Include passage text in output (default is SpanRef ids/source/page/score).",
    ),
    llm_stages: str | None = typer.Option(
        None,
        "--llm-stages",
        help="Override MILL_LLM_STAGES (e.g. 'rewrite,assess' or 'none').",
    ),
    min_cosine: float | None = typer.Option(
        None, "--min-cosine", help="Override MIN_COSINE for this run."
    ),
    filter_min_score: float | None = typer.Option(
        None, "--filter-min-score", help="Override FILTER_MIN_SCORE for this run."
    ),
    reranker_min_score: float | None = typer.Option(
        None, "--reranker-min-score", help="Override RERANKER_MIN_SCORE for this run."
    ),
    max_per_source: int | None = typer.Option(
        None, "--max-per-source", help="Override RETRIEVE_MAX_PER_SOURCE for this run."
    ),
    overlap_weight: float | None = typer.Option(
        None, "--overlap-weight", help="Override FILTER_OVERLAP_WEIGHT for this run."
    ),
    role_penalty_table: float | None = typer.Option(
        None, "--role-penalty-table", help="Override ROLE_PENALTY_TABLE for this run."
    ),
    role_penalty_noise: float | None = typer.Option(
        None, "--role-penalty-noise", help="Override ROLE_PENALTY_NOISE for this run."
    ),
    no_log: bool = typer.Option(
        False, "--no-log", help="Do not record this query in the run log."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit QueryResult as JSON."),
) -> None:
    """Hybrid retrieve + cross-encoder rerank (+ opt-in LLM stages) → viable SpanRefs."""
    stages = parse_llm_stages(llm_stages) if llm_stages is not None else None
    want_chat = bool(stages) if stages is not None else None
    bar = _progress()
    try:
        mill, report = open_mill(
            warmup=True,
            chat=want_chat,
            embeddings=True,
            index=True,
            on_status=bar.status,
            on_progress=bar.progress,
        )
        if report is not None and not report.ok:
            typer.echo("; ".join(report.errors) or "warmup failed", err=True)
            raise typer.Exit(code=1)

        try:
            res = mill.query(
                question,
                k=k,
                top_n=top_n,
                include_text=full,
                llm_stages=stages,
                write_run=not no_log,
                min_cosine=min_cosine,
                filter_min_score=filter_min_score,
                reranker_min_score=reranker_min_score,
                max_per_source=max_per_source,
                overlap_weight=overlap_weight,
                role_penalty_table=role_penalty_table,
                role_penalty_noise=role_penalty_noise,
                on_status=bar.status,
                on_progress=bar.progress,
            )
        except Exception as exc:
            run = getattr(exc, "run", None) or {}
            if as_json:
                payload = {
                    "query": question,
                    "effective_query": run.get("effective_query"),
                    "span_ids": [],
                    "spans": [],
                    "trace": run.get("trace") or [],
                    "run_id": run.get("id"),
                    "outcome": "error",
                    "error": str(exc),
                }
                typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                typer.echo(f"Query error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    finally:
        bar.close()
    if as_json:
        payload = {
            "query": res.query,
            "effective_query": res.effective_query,
            "span_ids": res.span_ids,
            "spans": res.spans,
            "trace": res.trace,
            "run_id": (res.run or {}).get("id") if res.logged else None,
            "corpus_id": res.corpus_id,
            "stamp": res.stamp,
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if not res.spans:
        typer.echo("No viable passages.")
        return
    for span in res.spans:
        score = f"  score={span['score']}" if span.get("score") is not None else ""
        label = _citation_label(
            str(span.get("source") or "?"),
            span.get("page"),
            str(span.get("path") or ""),
        )
        typer.echo(f"- {label}  id={span['id']}{score}")
        if full and span.get("text"):
            typer.echo(f"  {span['text']}\n")


@app.command("retrieve")
def retrieve_cmd(
    question: str = typer.Argument(...),
    k: int | None = typer.Option(None, "--k", min=1, help="Override TOP_K."),
    min_cosine: float | None = typer.Option(
        None, "--min-cosine", help="Override MIN_COSINE for this run."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit SpanRef list as JSON."),
    full: bool = typer.Option(
        False,
        "--full",
        help="Include passage text in JSON (default is id/source/page/score only).",
    ),
) -> None:
    """Raw hybrid retrieval (vector + BM25 + exact tokens, before rerank)."""
    bar = _progress()
    try:
        mill, report = open_mill(
            warmup=True,
            chat=False,
            embeddings=True,
            reranker=False,
            index=True,
            on_status=bar.status,
            on_progress=bar.progress,
        )
        if report is not None and (not report.embeddings_ok or not report.index_ok):
            typer.echo("; ".join(report.errors) or "index warmup failed", err=True)
            raise typer.Exit(code=1)

        try:
            if min_cosine is None:
                hits = mill.retrieve(question, k=k)
            else:
                hits = mill.retrieve(question, k=k, min_cosine=min_cosine)
        except Exception as exc:
            typer.echo(f"Retrieve error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    finally:
        bar.close()
    if as_json:
        typer.echo(
            json.dumps(
                hits_to_span_refs(hits, include_text=full),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if not hits:
        typer.echo("No passages.")
        return
    typer.echo(format_context(hits))
    typer.echo("")
    for hit in hits:
        meta = hit.get("metadata") or {}
        source = str(meta.get("source") or hit.get("source") or "?")
        label = _citation_label(Path(source).name, meta.get("page"), source)
        typer.echo(f"- {label}  id={hit.get('id')}")


@app.command("resolve")
def resolve_cmd(
    ids: list[str] = typer.Argument(..., help="Durable span id(s)."),
    as_json: bool = typer.Option(False, "--json", help="Emit full Spans as JSON."),
    expand: bool = typer.Option(
        False,
        "--expand",
        help="Attach enclosing-section text under the same headings.",
    ),
    expand_budget: int | None = typer.Option(
        None,
        "--expand-budget",
        min=0,
        help="Override EXPAND_MAX_CHARS for this resolve (implies --expand).",
    ),
) -> None:
    """Fetch passage text by durable span id (no embedding, no LLM)."""
    bar = _progress()
    try:
        mill, report = open_mill(
            warmup=True,
            chat=False,
            embeddings=False,
            reranker=False,
            index=True,
            on_status=bar.status,
            on_progress=bar.progress,
        )
        if report is not None and not report.index_ok:
            typer.echo("; ".join(report.errors) or "index warmup failed", err=True)
            raise typer.Exit(code=1)

        use_expand = expand or expand_budget is not None
        if expand_budget is None:
            hits = mill.resolve(ids, expand=use_expand)
        else:
            hits = mill.resolve(ids, expand=use_expand, expand_budget=expand_budget)
    finally:
        bar.close()
    missing = [sid for sid in ids if sid not in {h["id"] for h in hits}]
    if as_json:
        payload: dict[str, Any] = {
            "spans": [to_span(h) for h in hits],
        }
        if missing:
            payload["missing"] = missing
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        if missing:
            raise typer.Exit(code=1)
        return

    if not hits:
        typer.echo("No spans found.", err=True)
        raise typer.Exit(code=1)
    typer.echo(format_context(hits))
    if missing:
        typer.echo(f"missing: {', '.join(missing)}", err=True)
        raise typer.Exit(code=1)


needles_app = typer.Typer(
    help="Discover and apply needles (HITL identifier index).",
    no_args_is_help=True,
)
app.add_typer(needles_app, name="needles")


@needles_app.command("discover")
def needles_discover_cmd(
    min_df: int = typer.Option(2, "--min-df", help="Min docs for Layer-2 candidates."),
    max_df_fraction: float = typer.Option(
        0.2, "--max-df-fraction", help="Max doc fraction for Layer-2 (drop boilerplate)."
    ),
) -> None:
    """Scan the index; write discovered candidates to corpus state.db."""

    bar = _progress()
    try:
        mill, report = open_mill(
            warmup=True,
            chat=False,
            embeddings=False,
            reranker=False,
            index=True,
            on_status=bar.status,
            on_progress=bar.progress,
        )
        if report is not None and not report.index_ok:
            typer.echo("; ".join(report.errors) or "index failed", err=True)
            raise typer.Exit(code=1)
        if mill.store.count() == 0:
            typer.echo("Index is empty — ingest first.", err=True)
            raise typer.Exit(code=1)
        candidates, path = mill.needles_discover(
            min_df=min_df,
            max_df_fraction=max_df_fraction,
            on_status=bar.status,
            on_progress=bar.progress,
        )
    finally:
        bar.close()
    layer1 = sum(1 for c in candidates if c.layer == 1)
    layer2 = sum(1 for c in candidates if c.layer == 2)
    typer.echo(f"Wrote {path}")
    typer.echo(f"candidates: {len(candidates)} (layer1={layer1}, layer2={layer2})")
    typer.echo("Import overrides with: aleo-mill needles import PATH, then: aleo-mill needles apply")


@needles_app.command("apply")
def needles_apply_cmd() -> None:
    """Rebuild needles table from spans + discovered + corpus overrides (no re-embed)."""

    bar = _progress()
    try:
        mill, report = open_mill(
            warmup=True,
            chat=False,
            embeddings=False,
            reranker=False,
            index=True,
            on_status=bar.status,
            on_progress=bar.progress,
        )
        if report is not None and not report.index_ok:
            typer.echo("; ".join(report.errors) or "index failed", err=True)
            raise typer.Exit(code=1)
        if mill.store.count() == 0:
            typer.echo("Index is empty — ingest first.", err=True)
            raise typer.Exit(code=1)

        stats = mill.needles_apply(on_status=bar.status, on_progress=bar.progress)
    finally:
        bar.close()
    typer.echo(
        "Applied needles: "
        f"spans={stats['spans']} written={stats['needles_written']} "
        f"layer2_keys={stats['layer2_keys']} include_keys={stats['include_keys']}"
    )
    typer.echo("overrides: state.db")


review_app = typer.Typer(
    help="Human verification and tagging for PDF reader diffs (corpus state.db).",
    no_args_is_help=True,
)
app.add_typer(review_app, name="review")


def _resolve_diff_report(report: str, settings=None) -> Path:
    from grain.compare import latest_diff_report

    if report.strip():
        path = Path(report)
        if not path.is_file():
            typer.echo(f"Report not found: {path}", err=True)
            raise typer.Exit(code=1)
        return path
    latest = latest_diff_report(settings=settings or load_settings())
    if latest is None:
        typer.echo("No reader-diff report found. Run: aleo-mill compare-readers", err=True)
        raise typer.Exit(code=1)
    return latest


@review_app.command("status")
def review_status_cmd(
    report: str = typer.Option("", "--report", help="Diff JSONL path (default: latest)."),
) -> None:
    """Show pending/reviewed counts and active human overrides."""
    from grain.compare import load_diff_rows
    from grain.readers.review import load_review, queue_stats

    settings = load_settings()
    review = load_review(settings)
    report_path = _resolve_diff_report(report, settings)
    stats = queue_stats(
        load_diff_rows(report_path),
        review,
        raw_docs_dir=settings.raw_docs_dir,
        roots=configured_roots(settings),
    )
    typer.echo(f"report: {report_path}")
    typer.echo("review_store: state.db")
    typer.echo(
        f"flagged={stats.total_flagged} reviewed={stats.reviewed} "
        f"pending={stats.pending} (files={stats.pending_files}, pages={stats.pending_pages})"
    )
    typer.echo(
        f"overrides: prefer={stats.preferred_files} skip_index={stats.skipped_files}"
    )


@review_app.command("list")
def review_list_cmd(
    all_rows: bool = typer.Option(False, "--all", help="Include already-reviewed rows."),
    kind: str = typer.Option("all", "--kind", help="Filter kind: all|file|page."),
    file_filter: str = typer.Option("", "--file", help="Substring match on source path."),
    limit: int = typer.Option(40, "--limit", help="Max rows to print (0 = all)."),
    report: str = typer.Option("", "--report", help="Diff JSONL path (default: latest)."),
) -> None:
    """List flagged reader-diff rows with review status and LLM suggestions."""
    from grain.compare import flagged_rows, load_diff_rows
    from grain.readers.review import (
        effective_status_for_row,
        load_review,
        load_suggestions,
        review_key,
        suggestion_for_row,
    )

    settings = load_settings()
    roots = configured_roots(settings)
    review = load_review(settings)
    suggestions = load_suggestions(settings)
    report_path = _resolve_diff_report(report, settings)
    rows = flagged_rows(load_diff_rows(report_path))

    shown = 0
    for row in rows:
        is_rev, status_label = effective_status_for_row(
            review, row, raw_docs_dir=settings.raw_docs_dir, roots=roots
        )
        if not all_rows and is_rev:
            continue
        rkind = "file" if row.get("kind") == "file_flag" else "page"
        if kind != "all" and rkind != kind:
            continue
        src = str(row.get("source") or "")
        if file_filter and file_filter.lower() not in src.lower():
            continue
        key = review_key(src, raw_docs_dir=settings.raw_docs_dir, roots=roots)
        page_str = f"p.{row['page']}" if row.get("page") is not None else "-"
        reasons = ",".join(row.get("reasons") or [])
        sug = suggestion_for_row(
            suggestions, row, raw_docs_dir=settings.raw_docs_dir, roots=roots
        )
        sug_str = f"  llm={sug.label()}" if sug is not None else ""
        typer.echo(f"[{status_label}] {rkind:4s} {key} {page_str:5s} ({reasons}){sug_str}")
        shown += 1
        if limit > 0 and shown >= limit:
            break
    if shown == 0:
        typer.echo("No matching rows.")


@review_app.command("shortlist")
def review_shortlist_cmd(
    report: str = typer.Option("", "--report", help="Diff JSONL path (default: latest)."),
) -> None:
    """Run the opt-in local LLM shortlist on an existing reader-diff report."""
    from grain.compare import load_diff_rows
    from grain.readers.shortlist import shortlist_readers, stamp_compare_report

    settings = load_settings()
    report_path = _resolve_diff_report(report, settings)
    bar = _progress()
    try:
        result = shortlist_readers(
            settings,
            load_diff_rows(report_path),
            report_path=report_path,
            on_status=bar.status,
            on_progress=bar.progress,
        )
        stamp_compare_report(report_path, result)
    finally:
        bar.close()
    typer.echo(f"suggested: {result.path}")
    typer.echo(
        f"llm_model={result.llm_model or '(none)'} "
        f"suggested={result.suggested} pending_llm={result.pending_llm} "
        f"failed={result.failed}"
    )
    if result.error:
        typer.echo(f"llm_error: {result.error}")


@review_app.command("set")
def review_set_cmd(
    source: str = typer.Argument(..., help="Source file path, relative key, or filename."),
    page: int | None = typer.Option(None, "--page", help="Optional 1-based page number."),
    prefer: str = typer.Option("", "--prefer", help="Preferred reader id (e.g. docling, marker, mineru)."),
    tag: list[str] = typer.Option([], "--tag", help="Tag(s): ok, bad_ocr, needs_rescan, layout_fail, skip_index, or custom."),
    notes: str = typer.Option("", "--notes", help="Free-text operator notes."),
) -> None:
    """Record a human reader override in corpus state.db."""
    from grain.readers.review import (
        load_review,
        save_review,
        set_file_review,
        set_page_review,
    )

    settings = load_settings()
    roots = configured_roots(settings)
    review = load_review(settings)
    if page is not None:
        key = set_page_review(
            review,
            source,
            page,
            prefer=prefer,
            tags=tag,
            notes=notes,
            raw_docs_dir=settings.raw_docs_dir,
            roots=roots,
        )
        scope = f"{key} p.{page}"
    else:
        key = set_file_review(
            review,
            source,
            prefer=prefer,
            tags=tag,
            notes=notes,
            raw_docs_dir=settings.raw_docs_dir,
            roots=roots,
        )
        scope = key
    save_review(review, settings)
    typer.echo(f"Saved {scope} -> state.db")


@review_app.command("clear")
def review_clear_cmd(
    source: str = typer.Argument(..., help="Source file path, relative key, or filename."),
    page: int | None = typer.Option(None, "--page", help="Optional 1-based page number."),
) -> None:
    """Remove a human reader override from corpus state.db."""
    from grain.readers.review import clear_review, load_review, save_review

    settings = load_settings()
    review = load_review(settings)
    changed = clear_review(
        review,
        source,
        page=page,
        raw_docs_dir=settings.raw_docs_dir,
        roots=configured_roots(settings),
    )
    if changed:
        save_review(review, settings)
        typer.echo(f"Cleared override for {source}" + (f" p.{page}" if page is not None else ""))
    else:
        typer.echo("No matching override found.")


@review_app.command("export")
def review_export_cmd(
    path: Path = typer.Argument(..., help="YAML path to write."),
) -> None:
    """Export reader reviews from state.db to YAML."""
    from grain.readers.review import load_review, save_review

    settings = load_settings()
    out = save_review(load_review(settings), path)
    chmod_owner_only(Path(out))
    typer.echo(f"Exported review -> {out}")


@review_app.command("import")
def review_import_cmd(
    path: Path = typer.Argument(..., help="YAML path to read."),
) -> None:
    """Import reader reviews from YAML into state.db."""
    from grain.readers.review import load_review, save_review

    settings = load_settings()
    if not path.is_file():
        typer.echo(f"Review YAML not found: {path}", err=True)
        raise typer.Exit(code=1)
    save_review(load_review(path), settings)
    typer.echo(f"Imported review from {path}")


@needles_app.command("export")
def needles_export_cmd(
    path: Path = typer.Argument(..., help="YAML path to write."),
) -> None:
    """Export needle overrides from state.db to YAML."""
    from grain.needles.review import load_overrides, save_overrides_yaml

    settings = load_settings()
    out = save_overrides_yaml(load_overrides(settings), path)
    chmod_owner_only(Path(out))
    typer.echo(f"Exported overrides -> {out}")


@needles_app.command("import")
def needles_import_cmd(
    path: Path = typer.Argument(..., help="YAML path to read."),
) -> None:
    """Import needle overrides from YAML into state.db."""
    from grain.needles.review import load_overrides, save_overrides_state

    settings = load_settings()
    if not path.is_file():
        typer.echo(f"Overrides YAML not found: {path}", err=True)
        raise typer.Exit(code=1)
    save_overrides_state(settings, load_overrides(path))
    typer.echo(f"Imported overrides from {path}")


config_app = typer.Typer(
    help="Show, set, or reset Mill .env tuning keys.",
    no_args_is_help=True,
)
app.add_typer(config_app, name="config")


def _config_rows(settings, *, group: str | None = None) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for spec in CONFIG_SPECS:
        if group and spec.group != group and spec.gui_section != group:
            continue
        value = redact_spec_value(spec, format_spec_value(settings, spec))
        default = redact_spec_value(spec, spec.default)
        rows.append(
            {
                "key": spec.env_key,
                "group": spec.group,
                "value": value,
                "default": default,
                "overridden": spec_is_overridden(settings, spec),
                "requires_rebuild": spec.requires_rebuild,
                "secret": spec.secret,
            }
        )
    return rows


@config_app.command("show")
def config_show_cmd(
    group: str | None = typer.Option(
        None, "--group", help="Filter by group: retrieval, scoring, ingest, readers, llm, paths."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit config rows as JSON."),
) -> None:
    """Print current effective config values grouped by section."""
    settings = load_settings(dotenv_path=default_dotenv_path())
    rows = _config_rows(settings, group=group)
    if as_json:
        typer.echo(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    current_group = None
    for row in rows:
        if row["group"] != current_group:
            current_group = row["group"]
            typer.echo(f"[{current_group}]")
        flags = []
        if row["overridden"]:
            flags.append("override")
        else:
            flags.append("default")
        if row["requires_rebuild"]:
            flags.append("rebuild")
        typer.echo(
            f"  {row['key']}={row['value']}  ({', '.join(flags)}; default={row['default']})"
        )


@config_app.command("set")
def config_set_cmd(
    assignments: list[str] = typer.Argument(..., help="KEY=VALUE pairs."),
) -> None:
    """Validate and write KEY=VALUE pairs to .env."""
    updates: dict[str, str] = {}
    for item in assignments:
        if "=" not in item:
            typer.echo(f"Expected KEY=VALUE, got {item!r}", err=True)
            raise typer.Exit(code=1)
        key, value = item.split("=", 1)
        updates[key.strip()] = value
    try:
        normalized, rebuild = validate_saved_config_updates(
            updates, dotenv_path=default_dotenv_path()
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    try:
        path = save_env_values(normalized, dotenv_path=default_dotenv_path())
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    for key, val in normalized.items():
        typer.echo(f"{key}={redact_spec_value(spec_for(key), val)}")
    typer.echo(f"wrote {path}")
    if rebuild:
        typer.echo(
            "Rebuild required for: "
            + ", ".join(rebuild)
            + ". Run: aleo-mill ingest --rebuild"
        )


@config_app.command("reset")
def config_reset_cmd(
    keys: list[str] | None = typer.Argument(None, help="Keys to restore to defaults."),
    all_keys: bool = typer.Option(
        False, "--all", help="Reset all non-path, non-secret tuning keys."
    ),
) -> None:
    """Restore keys to CONFIG_SPECS defaults in .env."""
    path = default_dotenv_path()
    before = dotenv_file_map(dotenv_path=path)
    try:
        updates = reset_env_values(
            keys or [],
            all_tuning=all_keys,
            dotenv_path=path,
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    for key, val in updates.items():
        typer.echo(f"{key}={redact_spec_value(spec_for(key), val)}")
    typer.echo(f"reset {len(updates)} key(s)")
    rebuild: list[str] = []
    for key, val in updates.items():
        spec = spec_for(key)
        if not spec.requires_rebuild:
            continue
        previous = before.get(key, spec.default)
        try:
            previous_norm = spec.validate(previous)
        except ValueError:
            previous_norm = previous
        if previous_norm != val:
            rebuild.append(key)
    if rebuild:
        typer.echo(
            "Rebuild required for: "
            + ", ".join(rebuild)
            + ". Run: aleo-mill ingest --rebuild"
        )


models_app = typer.Typer(
    help="Install and check the pinned models. Only `install` uses the network.",
    no_args_is_help=True,
)
app.add_typer(models_app, name="models")


def _echo_models() -> None:
    from mill.models import is_installed, load_components
    from mill.models.manifest import total_bytes

    for c in load_components().values():
        state = "installed" if is_installed(c) else "missing"
        kind = "optional" if c.optional else "required"
        size = total_bytes(c.manifest) / 1e6
        typer.echo(f"  {c.name}: {state}  ({kind}, {size:.0f} MB, {c.digest[:12]}, {c.license})")


def _pick_components(names: list[str] | None, *, include_installed_optional: bool = False) -> list:
    """Use named components or default to required ones. Only verify adds installed extras."""
    from mill.models import get_component, is_installed, load_components

    if names:
        return [get_component(name) for name in dict.fromkeys(names)]
    return [
        c
        for c in load_components().values()
        if not c.optional or (include_installed_optional and is_installed(c))
    ]


@models_app.command("install")
def models_install_cmd(
    component: list[str] | None = typer.Option(
        None, "--component", help="Install only this component. Repeatable. Default: all required."
    ),
) -> None:
    """Download the pinned files, verify them, and publish each set atomically."""
    from mill.models import ModelError, default_store_root, hub
    from mill.models.store import provision_set

    try:
        for c in _pick_components(component):
            if c.notice:
                typer.echo(c.notice)
            _status_err(f"{c.name}: installing")
            path, reused = provision_set(default_store_root(), c.manifest, hub.http_download)
            typer.echo(f"{c.name}: {'already installed' if reused else 'installed'} {path}")
    except (ModelError, OSError) as exc:
        _fail(f"models install: {exc}")


@models_app.command("verify")
def models_verify_cmd(
    component: list[str] | None = typer.Option(None, "--component", help="Repeatable."),
) -> None:
    """Hash every pinned file again, offline."""
    from mill.models import ModelError, check_library, default_store_root
    from mill.models.store import verify_set

    failed = False
    try:
        chosen = _pick_components(component, include_installed_optional=True)
    except ModelError as exc:
        _fail(f"models verify: {exc}")
    for c in chosen:
        try:
            verify_set(default_store_root(), c.manifest)
            check_library(c)
            typer.echo(f"{c.name}: ok")
        except (ModelError, OSError) as exc:
            failed = True
            typer.echo(f"{c.name}: FAIL: {exc}", err=True)
    if failed:
        raise typer.Exit(code=1)


@models_app.command("list")
def models_list_cmd() -> None:
    """Show pinned components, and published sets the current pins do not select."""
    from mill.models import default_store_root, load_components
    from mill.models.store import published_sets

    typer.echo(f"store: {default_store_root()}")
    _echo_models()
    selected = {c.digest for c in load_components().values()}
    for digest in published_sets(default_store_root()):
        if digest not in selected:
            typer.echo(f"  {digest[:12]}: not selected by the current pins")


@models_app.command("prune")
def models_prune_cmd(
    yes: bool = typer.Option(False, "--yes", help="Remove the sets. Without it, only list them."),
) -> None:
    """Remove sets the current pins do not select. Reverting to them needs a new install."""
    from mill.models import ModelError, default_store_root, load_components
    from mill.models.store import prune_sets, published_sets

    keep = {c.digest for c in load_components().values()}
    stale = [d for d in published_sets(default_store_root()) if d not in keep]
    if not yes:
        for digest in stale:
            typer.echo(f"would remove {digest}")
        typer.echo("Nothing removed. Pass --yes to remove." if stale else "Nothing to remove.")
        return
    try:
        removed = prune_sets(default_store_root(), keep)
    except (ModelError, OSError) as exc:
        _fail(f"models prune: {exc}")
    for digest in removed:
        typer.echo(f"removed {digest}")
    if not removed:
        typer.echo("Nothing to remove.")


@models_app.command("export")
def models_export_cmd(
    out: Path = typer.Option(..., "--out", help="Bundle file to create."),
    component: list[str] | None = typer.Option(
        None, "--component", help="Export only this component. Repeatable. Default: all required."
    ),
) -> None:
    """Verify installed sets and write them to one file for a site without a network."""
    from mill.models import ModelError, default_store_root
    from mill.models.store import export_bundle

    try:
        chosen = _pick_components(component)
        path = export_bundle(default_store_root(), [c.manifest for c in chosen], out)
    except (ModelError, OSError) as exc:
        _fail(f"models export: {exc}")
    for c in chosen:
        if c.notice:
            typer.echo(c.notice)
    typer.echo(f"exported {', '.join(c.name for c in chosen)} to {path}")


@models_app.command("import")
def models_import_cmd(
    bundle: Path = typer.Argument(..., help="File written by `models export`."),
) -> None:
    """Install from a bundle, offline. Refuses anything this version does not pin."""
    from mill.models import ModelError, default_store_root, load_components
    from mill.models.store import import_bundle

    by_digest = {c.digest: c for c in load_components().values()}
    try:
        published = import_bundle(
            default_store_root(), bundle, {d: c.manifest for d, c in by_digest.items()}
        )
    except (ModelError, OSError) as exc:
        _fail(f"models import: {exc}")
    for digest, path, reused in published:
        c = by_digest[digest]
        if c.notice:
            typer.echo(c.notice)
        typer.echo(f"{c.name}: {'already installed' if reused else 'installed'} {path}")


roots_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="List, add, relocate, or remove corpus roots.",
)
app.add_typer(roots_app, name="roots")


@roots_app.command("list")
def roots_list_cmd() -> None:
    from grain.store.corpus import bound_corpus_roots, recorded_root_rows, resolve_corpus_id, state_db_path
    from grain.store.sqlite import open_state_db_existing

    settings = load_settings()
    try:
        roots = bound_corpus_roots(settings)
        corpus_id = resolve_corpus_id(settings)
        con = open_state_db_existing(state_db_path(settings.lance_dir, corpus_id))
        try:
            rows = recorded_root_rows(con)
        finally:
            con.close()
    except Exception as exc:
        _fail(str(exc))
        return
    for root_id, path in roots.items():
        status = str((rows.get(root_id) or {}).get("status") or "")
        typer.echo(f"{root_id}\t{path}\t{status}")


@roots_app.command("add")
def roots_add_cmd(root_id: str, path: Path) -> None:
    mill, _report = open_mill(warmup=False, chat=False, embeddings=False, reranker=False, index=False)
    try:
        mill.add_root(root_id, path)
        save_env_values({"CORPUS_ROOTS": mill.settings.corpus_roots})
    except Exception as exc:
        _fail(str(exc))
    finally:
        mill.close()
    typer.echo(f"added {root_id}")


@roots_app.command("relocate")
def roots_relocate_cmd(root_id: str, path: Path) -> None:
    mill, _report = open_mill(warmup=False, chat=False, embeddings=False, reranker=False, index=False)
    try:
        mill.relocate_root(path, root_id=root_id)
        updates: dict[str, str] = {}
        if root_id == "default":
            updates["RAW_DOCS_DIR"] = str(Path(mill.settings.raw_docs_dir).resolve())
        if mill.settings.corpus_roots:
            updates["CORPUS_ROOTS"] = mill.settings.corpus_roots
        if updates:
            save_env_values(updates)
    except Exception as exc:
        _fail(str(exc))
    finally:
        mill.close()
    typer.echo(f"relocated {root_id}")


@roots_app.command("remove")
def roots_remove_cmd(
    root_id: str,
    prune: bool = typer.Option(False, "--prune"),
) -> None:
    mill, _report = open_mill(warmup=False, chat=False, embeddings=False, reranker=False, index=False)
    try:
        mill.remove_root(root_id, prune=prune)
        save_env_values({"CORPUS_ROOTS": mill.settings.corpus_roots})
    except Exception as exc:
        _fail(str(exc))
    finally:
        mill.close()
    typer.echo(f"removed {root_id}")


maintenance_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Inspect or repair owner-only modes, or purge retired corpus storage.",
)
app.add_typer(maintenance_app, name="maintenance")


@maintenance_app.command("check-perms")
def maintenance_check_perms(
    fix: bool = typer.Option(False, "--fix", help="Repair reported modes."),
) -> None:
    """Report owner-only modes. `--fix` repairs them."""
    settings = load_settings()
    issues = check_private_permissions(
        settings, dotenv_path=default_dotenv_path(), fix=False
    )
    if not issues:
        typer.echo("permissions: ok")
        return
    for path, actual, expected in issues:
        typer.echo(f"{oct(actual)} {path} expected {oct(expected)}")
    if not fix:
        raise typer.Exit(code=1)
    remaining = check_private_permissions(
        settings, dotenv_path=default_dotenv_path(), fix=True
    )
    typer.echo(f"repaired: {len(issues) - len(remaining)}")
    if remaining:
        raise typer.Exit(code=1)


@maintenance_app.command("purge")
def maintenance_purge() -> None:
    """Reclaim retired versions, generations, caches and report rows now."""
    from grain.store.corpus import CorpusError
    from grain.store.maintenance import purge

    settings = load_settings()
    try:
        report = purge(settings)
    except (CorpusError, OSError) as exc:
        _fail(f"maintenance purge: {exc}")
    typer.echo(f"lance versions removed: {report.lance_versions}")
    typer.echo(f"retired generations removed: {report.generations}")
    typer.echo(f"parse cache removed: {report.parse_cache}")
    typer.echo(f"compare cache removed: {report.compare_cache}")
    typer.echo(
        f"compare reports: {report.reports_pruned} pruned, "
        f"{report.reports_removed} removed, {report.report_rows} rows dropped"
    )
    typer.echo("state.db: checkpointed and vacuumed")


@maintenance_app.command("archive-runs")
def maintenance_archive_runs() -> None:
    """Move run logs older than RUN_RETENTION_DAYS to verified daily archives."""
    from grain.store.corpus import CorpusError
    from mill.runs import RunArchiveError, archive_runs

    settings = load_settings()
    try:
        report = archive_runs(settings)
    except (CorpusError, RunArchiveError, OSError) as exc:
        _fail(f"maintenance archive-runs: {exc}")
    if report.disabled:
        typer.echo("run archival is off (RUN_RETENTION_DAYS=0)")
        return
    typer.echo(f"days archived: {len(report.days)}")
    typer.echo(f"runs archived: {report.rows}")


runs_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Export query run logs or clear archived ones.",
)
app.add_typer(runs_app, name="runs")


@runs_app.command("export")
def runs_export(
    out: Path = typer.Option(..., "--out", help="Bundle file (.zip) to create."),
    since: str | None = typer.Option(None, "--since", help="First UTC day, YYYY-MM-DD."),
    until: str | None = typer.Option(None, "--until", help="Last UTC day, YYYY-MM-DD (inclusive)."),
) -> None:
    """Write live and archived runs to a verified bundle."""
    from grain.store.corpus import CorpusError
    from mill.runs import RunArchiveError, export_runs

    settings = load_settings()
    try:
        report = export_runs(settings, out, since=since, until=until)
    except (CorpusError, RunArchiveError, OSError) as exc:
        _fail(f"runs export: {exc}")
    typer.echo(f"exported {report.rows} runs over {len(report.days)} days -> {report.path}")
    typer.echo(f"sha256: {report.sha256}")
    if report.cleared is not None:
        typer.echo(f"archived days cleared: {len(report.cleared.days)}")
        if report.cleared.kept:
            typer.echo(f"kept because they changed: {', '.join(report.cleared.kept)}")


@runs_app.command("clear-archive")
def runs_clear_archive(
    yes: bool = typer.Option(False, "--yes", help="Confirm permanent deletion."),
    through: str | None = typer.Option(
        None, "--through", help="Last UTC day to clear, YYYY-MM-DD. Default: all."
    ),
) -> None:
    """Permanently delete archived run logs. Live runs are kept."""
    from grain.store.corpus import CorpusError
    from mill.runs import RunArchiveError, archived_days, clear_run_archive

    settings = load_settings()
    try:
        if not yes:
            days = archived_days(settings, through)
            rows = sum(count for count, _sha in days.values())
            _fail(
                f"runs clear-archive: this permanently deletes {rows} runs over "
                f"{len(days)} archived days; re-run with --yes"
            )
        report = clear_run_archive(settings, through=through)
    except (CorpusError, RunArchiveError, OSError) as exc:
        _fail(f"runs clear-archive: {exc}")
    if report.recovered:
        typer.echo(f"interrupted clears finished: {len(report.recovered)}")
    typer.echo(f"days cleared: {len(report.days)}")
    typer.echo(f"runs cleared: {report.rows}")


@app.command("gui")
def gui_cmd() -> None:
    """Open the Mill config & corpus workbench."""
    from app.gui import main

    main()


if __name__ == "__main__":
    app()
