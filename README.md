# Aleo Mill

Local grain-to-flour corpus digester for the **Aleo** private local AI family. Point it at raw documents on disk; grind an index; return ranked, durable `SpanRef`s and resolve quotes on demand.

**Mill is pure data processing — not a chatbot.** It runs LLM-free by default (hybrid vector + BM25 + local cross-encoder reranker). Optional LLM stages (`rewrite`, `assess`) are opt-in via `MILL_LLM_STAGES` when a local OpenAI-compatible server is configured. Conversational chat and form apps (Binder, Proof, etc.) live in separate repos and consume Mill's `query` / `retrieve` / `resolve` contract.

Docs: [docs/ALEO.md](docs/ALEO.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/PLAN.md](docs/PLAN.md) · [docs/EMBEDDINGS.md](docs/EMBEDDINGS.md)

## Repo layout

```
mill/
├── src/
│   ├── grain/          # ingest, embeddings, BM25 lexical, reranker, spans, retrieve
│   ├── mill/           # config, Mill runtime, query pipeline, optional LLM client, runs
│   └── app/            # CLI + Config & Corpus Workbench GUI
├── data/
│   ├── raw/            # read-only grain on disk
│   ├── processed/      # Chroma index (gitignored)
│   └── runs/           # stamped query exhaust (gitignored)
├── config/             # context windows, thinking budgets (for opt-in LLM stages)
└── tests/
```

## CLI

```bash
cp .env.example .env
uv sync

uv run aleo-mill doctor
uv run aleo-mill status
uv run aleo-mill ingest --rebuild
uv run aleo-mill query "lockout/tagout" --json
uv run aleo-mill resolve <span_id> --json
```

## Workbench GUI

```bash
uv run aleo-mill gui
```

Configure `.env` settings, toggle opt-in LLM stages, ingest/rebuild the corpus, run test queries, and inspect resolved spans.
