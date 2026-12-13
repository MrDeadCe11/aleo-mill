# Architecture — Aleo Mill

**Aleo Mill** digests a local corpus (grain → flour) and exposes a query surface. Chat GUI/CLI is the first client; later Aleo tools (Binder, Proof, …) call the same `status` / `ingest` / `retrieve` / `ask` contract in the background. Product map: [ALEO.md](ALEO.md).

Safety docs under `data/raw/` are the first grain. Packages: `grain`, `mill`, `app` (`aleo-mill` CLI).

```
data/raw/**/*.pdf
        │
        ▼
   [1] load + chunk          ← grain/ingest.py
        │
        ▼
   [2] embed chunks          ← grain/embeddings.py  (local; not the chat LLM)
        │
        ▼
   [3] vector store          ← data/processed/…
        │
 question
        │
        ▼
   [4] vector top-k + exact token   ← grain/retrieve.py
        │
        ▼
   [5] evidence graph + cite ← mill/graph.py + mill/ask.py
        │
        ▼
   [6] chat LLM              ← mill/llm.py
        │
        ▼
     answer (+ sources)  →  app | Binder | Proof | …
```

## Components (`src/grain`, `src/mill`, `src/app`)

| Package / module | Job |
|---|---|
| `mill/config.py` | Settings from `.env` |
| `grain/embeddings.py` | Text → vectors on-box |
| `grain/ingest.py` | Load → chunk → embed → persist |
| `grain/retrieve.py` | Vector top-k + exact token (no LLM) |
| `mill/llm.py` | Local OpenAI-compatible chat |
| `mill/graph.py` + `ask.py` | Evidence-first turn + façade / exhaust |
| `app/cli.py`, `app/gui.py` | Headless + chat clients |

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
