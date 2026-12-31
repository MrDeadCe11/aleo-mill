# Aleo Mill

Local, generalized grain-to-flour document digester for the **Aleo** private local AI family. Point it at raw documents on disk; grind an index; return ranked, durable `SpanRef`s and resolve quotes on demand.

**Mill is pure data processing — not a chatbot.** The default pipeline runs LLM-free (hybrid vector + BM25 + local cross-encoder reranker). Optional LLM stages (`rewrite`, `assess`) are opt-in via `MILL_LLM_STAGES` when a local OpenAI-compatible server is configured. Conversational UIs, form tools (**Binder**), PII culling (**Sieve**), and offline grading (**Proof**) live in separate sibling repos and consume Mill's `status` / `ingest` / `retrieve` / `query` / `resolve` contract.

Docs: [docs/ALEO.md](docs/ALEO.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/PLAN.md](docs/PLAN.md) · [docs/EMBEDDINGS.md](docs/EMBEDDINGS.md) · [docs/CORPUS.md](docs/CORPUS.md)

## Repo layout

```
mill/
├── src/
│   ├── grain/          # readers, ingest, embeddings, LanceDB store + FTS, reranker, spans, retrieve
│   ├── mill/           # config, Mill runtime, query pipeline, optional LLM client, runs
│   └── app/            # CLI + Config & Corpus Workbench GUI
├── data/
│   ├── raw/            # read-only grain on disk (gitignored docs)
│   ├── processed/      # local vector/FTS index and per-corpus query log (gitignored)
│   └── runs/           # eval scorecards (gitignored)
├── config/             # context windows, thinking budgets (for opt-in LLM stages)
├── evals/              # seed regression prompts
├── scripts/            # optional public-domain seed doc fetcher
└── tests/
```

## CLI

```bash
cp .env.example .env
uv sync
uv run aleo-mill models install   # one download; everything after loads offline

uv run aleo-mill doctor
uv run aleo-mill status
uv run aleo-mill ingest --rebuild
uv run aleo-mill retrieve "your topic" --json
uv run aleo-mill query "your question" --json
uv run aleo-mill resolve <span_id> --json
uv run aleo-mill config show
```

## Workbench GUI

```bash
uv run aleo-mill gui
```

Configure `.env` settings, toggle opt-in LLM stages, ingest or rebuild the corpus, run test queries, and inspect resolved spans.
