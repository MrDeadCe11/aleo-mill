# Architecture — Aleo Mill

**Aleo Mill** digests a local corpus (grain → flour) and exposes a query surface. Chat GUI/CLI is the first client; later Aleo tools (Binder, Proof, …) call the same `status` / `ingest` / `retrieve` / `ask` contract in the background. Product map: [ALEO.md](ALEO.md).

Safety docs under `data/raw/` are the first grain. Package: `aleo_mill` (`aleo-mill` CLI).

```
data/raw/**/*.pdf
        │
        ▼
   [1] load + chunk          ← ingest.py
        │
        ▼
   [2] embed chunks          ← embeddings.py  (local model; not the chat LLM)
        │
        ▼
   [3] vector store          ← data/processed/…  (you choose: Chroma, Qdrant, …)
        │
 question
        │
        ▼
   [4] vector top-k + exact token   ← query.py  (one call, no LLM)
        │
        ▼
   [5] prompt + cite         ← query.py / graph.py
        │
        ▼
   [6] chat LLM              ← llm.py
        │
        ▼
     answer (+ sources)  →  chat client | Binder | Proof | …
```

## Components (`src/aleo_mill/`)

| Module | Job | You decide |
|---|---|---|
| `config.py` | Load settings from `.env` | Required keys, defaults |
| `embeddings.py` | Turn text → vectors on-box | Model is pinned from [EMBEDDINGS.md](EMBEDDINGS.md); batch size and device follow the machine |
| `llm.py` | Call OpenAI-compatible chat API | Model id, timeouts, max tokens |
| `ingest.py` | Load files → chunk → embed → persist | Chunk size/overlap; PDF library; store |
| `query.py` | Retrieve → build prompt → answer | Prompt; refuse policy; citation format |
| `cli.py` | `ingest` / `ask` / `retrieve` / `doctor` | CLI library or plain argparse |

## Hard constraints (product)

1. **Chat model stays local** — `OPENAI_BASE_URL` points at the Qwen one-click kit (`http://127.0.0.1:8888/v1`). No cloud LLM.
2. **Embeddings stay local** — do not send chunks to a remote embed API.
3. **Answer only from retrieved context** — if context is weak/missing, refuse. Site-specific questions not in the corpus must not be invented.
4. **Citations** — every grounded answer should point at source file (and page when available).

## Data layout

```
data/raw/osha/      # public seed PDFs (already downloaded)
data/raw/niosh/
data/raw/custom/    # site-shaped docs YOU add (EAP, LOTO for named machines, …)
data/processed/     # vector index — create this in ingest; gitignored
evals/questions.jsonl
```

## Out of scope (v1)

- Multimodal / figure understanding (RAG-Anything lives in `~/Tools` for later)
- Auth, multi-user, FastAPI serve (later portfolio piece; Mill Stage-2 daemon is loopback/Unix socket only)
- Fine-tuning
