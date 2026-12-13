"""CLI over the Mill data-processing façades (zero LLM required by default).

  aleo-mill doctor [--chat] [--discover]
  aleo-mill status [--json]
  aleo-mill ingest [--rebuild]
  aleo-mill query "…" [--k N] [--top-n N] [--full] [--llm-stages S] [--json]
  aleo-mill retrieve "…" [--k N] [--full] [--json]
  aleo-mill resolve ID [ID…] [--json]
  aleo-mill gui
"""

from __future__ import annotations

import json
import sys
from typing import Any

import typer

from app.lifecycle import open_mill
from grain.ingest import corpus_coverage, format_coverage
from grain.retrieve import format_context, passage_label
from grain.spans import hits_to_span_refs, to_span_ref
from mill.config import load_settings, parse_llm_stages, probe_chat

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Aleo Mill — local grain-to-flour corpus digester",
)


def _status_err(text: str) -> None:
    print(text, file=sys.stderr)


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
    typer.echo(f"index: {settings.chroma_dir} / {settings.collection_name}")
    typer.echo(f"embeddings: {settings.embedding_model}")
    typer.echo(f"reranker: {settings.reranker_model or '(disabled)'}")
    typer.echo(
        f"llm_stages: {', '.join(settings.llm_stages) if settings.llm_stages else '(none — LLM-free)'}"
    )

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


@app.command("status")
def status_cmd(
    as_json: bool = typer.Option(False, "--json", help="Emit coverage as JSON."),
) -> None:
    """Corpus coverage vs the index."""
    settings = load_settings()
    coverage = corpus_coverage(
        settings.raw_docs_dir,
        settings.chroma_dir,
        settings.collection_name,
    )
    if as_json:
        payload = {
            "corpus": len(coverage.corpus),
            "ingested": len(coverage.ingested),
            "missing": [str(p) for p in coverage.missing],
            "extra": [str(p) for p in coverage.extra],
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    typer.echo(format_coverage(coverage))


@app.command("ingest")
def ingest_cmd(
    rebuild: bool = typer.Option(False, "--rebuild"),
) -> None:
    """Chunk + index data/raw into the vector store (no LLM)."""
    mill, report = open_mill(
        warmup=True,
        chat=False,
        embeddings=True,
        reranker=False,
        index=True,
        on_status=_status_err,
    )
    if report is not None and not report.embeddings_ok:
        typer.echo("; ".join(report.errors) or "embeddings failed", err=True)
        raise typer.Exit(code=1)

    written = mill.ingest(rebuild=rebuild, on_status=_status_err)
    coverage = corpus_coverage(
        mill.settings.raw_docs_dir,
        mill.settings.chroma_dir,
        mill.settings.collection_name,
    )
    typer.echo(f"Wrote {written} chunks.")
    typer.echo(format_coverage(coverage))


@app.command("query")
def query_cmd(
    question: str = typer.Argument(...),
    k: int | None = typer.Option(None, "--k", help="Override TOP_K recall pool."),
    top_n: int | None = typer.Option(None, "--top-n", help="Max spans returned after rerank."),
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
    as_json: bool = typer.Option(False, "--json", help="Emit QueryResult as JSON."),
) -> None:
    """Hybrid retrieve + cross-encoder rerank (+ opt-in LLM stages) → viable SpanRefs."""
    stages = parse_llm_stages(llm_stages) if llm_stages is not None else None
    want_chat = bool(stages) if stages is not None else None
    mill, report = open_mill(
        warmup=True,
        chat=want_chat,
        embeddings=True,
        index=True,
        on_status=_status_err,
    )
    if report is not None and not report.ok:
        typer.echo("; ".join(report.errors) or "warmup failed", err=True)
        raise typer.Exit(code=1)

    res = mill.query(
        question,
        k=k,
        top_n=top_n,
        include_text=full,
        llm_stages=stages,
        on_status=_status_err,
    )
    if as_json:
        payload = {
            "query": res.query,
            "effective_query": res.effective_query,
            "span_ids": res.span_ids,
            "spans": res.spans,
            "trace": res.trace,
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if not res.spans:
        typer.echo("No viable passages.")
        return
    for span in res.spans:
        page = f" p.{span['page']}" if "page" in span else ""
        score = f"  score={span['score']}" if span.get("score") is not None else ""
        typer.echo(f"- {span['source']}{page}  id={span['id']}{score}")
        if full and span.get("text"):
            typer.echo(f"  {span['text']}\n")


@app.command("retrieve")
def retrieve_cmd(
    question: str = typer.Argument(...),
    k: int | None = typer.Option(None, "--k", help="Override TOP_K."),
    as_json: bool = typer.Option(False, "--json", help="Emit SpanRef list as JSON."),
    full: bool = typer.Option(
        False,
        "--full",
        help="Include passage text in JSON (default is id/source/page/score only).",
    ),
) -> None:
    """Raw hybrid retrieval (vector + BM25 + exact tokens, before rerank)."""
    mill, report = open_mill(
        warmup=True,
        chat=False,
        embeddings=True,
        reranker=False,
        index=True,
        on_status=_status_err,
    )
    if report is not None and (not report.embeddings_ok or not report.index_ok):
        typer.echo("; ".join(report.errors) or "index warmup failed", err=True)
        raise typer.Exit(code=1)

    hits = mill.retrieve(question, k=k)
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
        typer.echo(f"- {passage_label(hit)}  id={hit.get('id')}")


@app.command("resolve")
def resolve_cmd(
    ids: list[str] = typer.Argument(..., help="Durable span id(s)."),
    as_json: bool = typer.Option(False, "--json", help="Emit full Spans as JSON."),
) -> None:
    """Fetch passage text by durable span id (no embedding, no LLM)."""
    mill, report = open_mill(
        warmup=True,
        chat=False,
        embeddings=False,
        reranker=False,
        index=True,
        on_status=_status_err,
    )
    if report is not None and not report.index_ok:
        typer.echo("; ".join(report.errors) or "index warmup failed", err=True)
        raise typer.Exit(code=1)

    hits = mill.resolve(ids)
    missing = [sid for sid in ids if sid not in {h["id"] for h in hits}]
    if as_json:
        payload: dict[str, Any] = {
            "spans": [to_span_ref(h, include_text=True) for h in hits],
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


@app.command("gui")
def gui_cmd() -> None:
    """Open the Mill config & corpus workbench."""
    from app.gui import main

    main()


if __name__ == "__main__":
    app()
