# Aleo Mill

Local corpus digester for the **Aleo** private local AI family. Point it at grain on disk; grind an index; answer with citations or refuse. Chat is one client — the same `ask` / `retrieve` surface is meant for background tools (Binder, Proof, …).

Product map: [docs/ALEO.md](docs/ALEO.md). Workshop: [docs/PLAN.md](docs/PLAN.md), [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md). Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Corpus: [docs/CORPUS.md](docs/CORPUS.md). Embeddings: [docs/EMBEDDINGS.md](docs/EMBEDDINGS.md).

Safety procedures under `data/raw/` are the first proof grain, not the product ceiling.

## Repo layout

```
mill/
├── src/
│   ├── grain/          # ingest + retrieve (no LLM)
│   │   ├── ingest.py
│   │   ├── embeddings.py
│   │   └── retrieve.py
│   ├── mill/           # evidence-first ask + exhaust
│   │   ├── config.py
│   │   ├── llm.py
│   │   ├── prompts.py
│   │   ├── evidence.py
│   │   ├── budget.py
│   │   ├── graph.py
│   │   ├── ask.py
│   │   └── runs.py
│   └── app/            # CLI + chat GUI
│       ├── cli.py
│       └── gui.py
├── data/
│   ├── raw/            # grain on disk (osha, niosh, custom/)
│   ├── processed/      # Chroma index (gitignored)
│   └── runs/           # stamped turn exhaust (gitignored)
├── evals/              # seed questions (Proof grades runs later)
├── config/             # context windows, thinking budgets
├── docs/
└── scripts/            # fetch seed PDFs, etc.
```

| Package | Job |
|---|---|
| `grain` | Load → chunk → embed → index; `retrieve` returns spans only |
| `mill` | `ask` graph (search → filter → pack → judge → assess → render); append `data/runs/` |
| `app` | `aleo-mill` CLI and GUI over the same contract |

Installable project name is still `aleo-mill`. Sibling Aleo products live under `~/Projects/ai-projects/aleo/` as separate repos — [docs/ALEO.md](docs/ALEO.md).

## Runtime

- Chat: local OpenAI-compatible API (e.g. Qwen one-click → `http://127.0.0.1:8888/v1`)
- Embeddings: local (on-box)
- Store: Chroma under `data/processed/chroma` by default

```bash
cp .env.example .env
uv sync
# uv run aleo-mill doctor
# uv run aleo-mill ingest
# uv run aleo-mill ask "What is lockout/tagout?"
```

## Chat window

```bash
uv run aleo-mill gui
uv run python -m app
uv run python gui.py
```

## Seed data

- `data/raw/osha` + `data/raw/niosh` — public-domain seed PDFs
- `data/raw/custom/` — drop site-shaped manuals here
- `evals/questions.jsonl` — grounded + must-refuse prompts
- `scripts/fetch_seed_docs.py` — re-download seed pubs if needed
