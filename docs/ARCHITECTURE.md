# Architecture — Aleo Mill

**Aleo Mill** digests a local corpus (grain → flour) and exposes a deterministic, LLM-free query surface by default. Consumer apps (chat, Binder, Proof, Tin) call Mill's `status` / `ingest` / `query` / `retrieve` / `resolve` contract and never re-ingest.

```
data/raw/**/*.pdf
        │
        ▼
   [1] load + OCR + chunk + hashed span_id    ← grain/ingest.py, grain/spans.py
        │
        ▼
   [2] embed chunks (local)                   ← grain/embeddings.py
        │
        ▼
   [3] Chroma + in-memory BM25 index          ← data/processed/chroma, grain/lexical.py
        │
   query
        │
        ▼
   [4] hybrid retrieve (vector + BM25 + exact)← grain/retrieve.py
        │
        ▼
   [5] filter + local cross-encoder rerank    ← mill/evidence.py, grain/rerank.py
        │
        ▼
   [6] [opt-in] LLM rewrite / applicability   ← mill/pipeline.py (MILL_LLM_STAGES)
        │
        ▼
   SpanRefs (+ resolve by id) + data/runs/    → CLI | Workbench GUI | Binder | Proof | Chat app
```

## Components (`src/grain`, `src/mill`, `src/app`)

| Module | Job |
|---|---|
| `grain/spans.py` | Content-addressed `span_id` (`sha256(source, page, ordinal, text)[:16]`), `SpanRef` helpers |
| `grain/ingest.py` | Load/OCR → chunk → dedup by `span_id` → embed → persist |
| `grain/embeddings.py` | Local SentenceTransformer embedder (offline-first HF cache) |
| `grain/lexical.py` | In-memory Okapi BM25 index over Chroma chunks |
| `grain/rerank.py` | Local CrossEncoder reranker (offline-first HF cache) |
| `grain/retrieve.py` | Hybrid retrieval: vector top-k + BM25 top-k + exact identifier `$contains` |
| `mill/config.py` | Offline `.env` loader + `save_env_values` + optional `probe_chat` |
| `mill/runtime.py` | Long-lived `Mill` runtime caching embeddings, reranker, BM25, Chroma, optional LLM client |
| `mill/pipeline.py` | `run_query()` → `QueryResult` (`SpanRef`s + `span_ids` + stamped `Run`) |
| `mill/runs.py` | Append-only JSONL exhaust under `data/runs/YYYYMMDD.jsonl` |
| `app/cli.py`, `app/gui.py` | Headless CLI + Config & Corpus Workbench GUI |

## Hard constraints

1. **Runs LLM-free by default** — works on any local CPU box with no chat server running.
2. **Everything stays on-box** — embeddings, reranker, index, and optional LLM calls never leave the machine.
3. **Durable Span IDs** — consumers pass `span_id`s instead of raw text blobs and call `resolve` out of band.
4. **No prose synthesis in Mill** — Mill returns ranked, viable spans; consumer apps own chat/form presentation.
