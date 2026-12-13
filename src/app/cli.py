"""CLI over the same Mill façades as the GUI.

  aleo-mill doctor
  aleo-mill status
  aleo-mill ingest [--rebuild]
  aleo-mill retrieve "…" [--k N] [--json] [--full]
  aleo-mill resolve ID [ID…] [--json]
  aleo-mill ask "…" [--show-context] [--json]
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
from mill.ask import Answer
from mill.config import load_settings, probe_chat
from mill.runs import citations_from_contexts

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Aleo Mill — local corpus digester",
)


def _status_err(text: str) -> None:
    print(text, file=sys.stderr)


def _answer_dict(answer: Answer, *, include_contexts: bool) -> dict[str, Any]:
    citations = (
        list(answer.run.get("citations") or [])
        if answer.run
        else citations_from_contexts(answer.contexts)
    )
    payload: dict[str, Any] = {
        "question": answer.question,
        "text": answer.answer,
        "outcome": answer.outcome,
        "citations": citations,
        "kept_ids": list(answer.kept_ids),
    }
    if include_contexts:
        payload["contexts"] = hits_to_span_refs(answer.contexts, include_text=True)
    return payload


@app.command("doctor")
def doctor(
    discover: bool = typer.Option(
        False,
        "--discover",
        help="If configured URL is down, try common local ports.",
    ),
) -> None:
    """Check .env and whether the local chat endpoint is reachable."""
    settings = load_settings()
    typer.echo(f"settings: base={settings.openai_base_url} model={settings.llm_model}")
    typer.echo(f"embeddings: {settings.embedding_model}")
    typer.echo(f"index: {settings.chroma_dir} / {settings.collection_name}")
    typer.echo(f"raw: {settings.raw_docs_dir}")
    typer.echo(
        "note: span ids are hashed; rebuild the index once if it still uses path:page:ord ids"
    )

    probe = probe_chat(settings, discover=discover)
    if not probe.ok or probe.settings is None:
        typer.echo(f"chat: FAIL — {probe.error}", err=True)
        raise typer.Exit(code=1)

    resolved = probe.settings
    typer.echo(f"chat: OK — {probe.base_url}")
    typer.echo(f"served_model: {probe.served_model}")
    typer.echo(f"using_model: {resolved.llm_model}")
    if resolved.llm_thinking_budget is not None:
        typer.echo(f"thinking_budget: {resolved.llm_thinking_budget}")


@app.command("status")
def status_cmd(
    as_json: bool = typer.Option(False, "--json", help="Emit coverage as JSON."),
) -> None:
    """Corpus coverage vs the index (no chat server required)."""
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
    """Chunk + index data/raw into the vector store."""
    mill, report = open_mill(
        warmup=True,
        chat=False,
        embeddings=True,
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
    """Retrieval only (no LLM)."""
    mill, report = open_mill(
        warmup=True,
        chat=False,
        embeddings=True,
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


@app.command("ask")
def ask_cmd(
    question: str = typer.Argument(...),
    show_context: bool = typer.Option(
        False,
        "--show-context",
        help="Resolve kept_ids and include full passage text.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit Answer as JSON."),
) -> None:
    """Evidence-first ask via the warmed Mill (same path as the GUI)."""
    mill, report = open_mill(
        warmup=True,
        chat=True,
        embeddings=True,
        index=True,
        on_status=_status_err,
    )
    if report is not None and not report.ok:
        need = []
        if not report.chat_ok:
            need.append("chat")
        if not report.embeddings_ok:
            need.append("embeddings")
        if not report.index_ok:
            need.append("index")
        if need:
            typer.echo(
                f"Warmup failed ({', '.join(need)}): "
                + ("; ".join(report.errors) or "unknown"),
                err=True,
            )
            raise typer.Exit(code=1)

    answer = mill.ask(question, on_status=_status_err)
    if show_context and answer.kept_ids:
        answer.contexts = mill.resolve(answer.kept_ids)

    if as_json:
        typer.echo(
            json.dumps(
                _answer_dict(answer, include_contexts=show_context),
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    typer.echo(answer.answer)
    if answer.outcome != "ready":
        typer.echo(f"\n[outcome: {answer.outcome}]", err=True)
    if answer.kept_ids:
        typer.echo(f"\nkept_ids: {', '.join(answer.kept_ids)}", err=True)
    if show_context and answer.contexts:
        typer.echo("\n--- context ---")
        typer.echo(format_context(answer.contexts))


@app.command("gui")
def gui_cmd() -> None:
    """Open the chat window."""
    from app.gui import main

    main()


if __name__ == "__main__":
    app()
