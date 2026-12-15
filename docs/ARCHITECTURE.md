# Architecture — Aleo Mill

**Aleo Mill** digests local documents (grain → flour) and exposes a deterministic, LLM-free query surface by default. Downstream apps (chat UIs, Binder, Proof, Tin) call Mill's `status` / `ingest` / `retrieve` / `query` / `resolve` contract and never re-ingest.

For roadmap and planned upgrades (`SpanStore`/LanceDB, `needles` table, Docling adapter, OCR-aware flour): [PLAN.md](PLAN.md). Family map: [ALEO.md](ALEO.md).

```
data/raw/**/*  (PDF, EPUB, DOCX, PPTX, HTML, TXT/MD, CSV/TSV, images)
        │
        ▼
   [1] read + OCR fallback + chunk + span_id   ← grain/readers.py, grain/ingest.py, grain/spans.py
        │
        ▼
   [2] embed chunks (local)                    ← grain/embeddings.py
        │
        ▼
   [3] SpanStore → LanceDB + native FTS        ← data/processed/lance, grain/store.py
       (next: files manifest + needles + structure sidecar tables)
        │
   query
        │
        ▼
   [4] hybrid retrieve (vector + BM25 + exact) ← grain/retrieve.py
        │
        ▼
   [5] filter + local cross-encoder rerank     ← mill/evidence.py, grain/rerank.py
        │
        ▼
   [6] [opt-in] LLM rewrite / applicability    ← mill/pipeline.py (MILL_LLM_STAGES)
        │
        ▼
   SpanRefs (+ resolve by id) + data/runs/     → CLI | Workbench GUI | Binder | Proof | Chat apps
```

## Components (`src/grain`, `src/mill`, `src/app`)

| Module | Job |
|---|---|
| `grain/readers.py` | Extension-dispatched document readers (PDF + Tesseract OCR, EPUB, DOCX, PPTX, HTML, TXT/MD, CSV/TSV, images) |
| `grain/spans.py` | Content-addressed `span_id` (`sha256(source, page, ordinal, text)[:16]`), `SpanRef` builders |
| `grain/ingest.py` | Walk corpus → read → chunk → dedup/prune orphans per file → embed → persist; corpus coverage |
| `grain/embeddings.py` | Local SentenceTransformer embedder (offline-first HF cache) |
| `grain/store.py` | `SpanStore` protocol + `LanceStore` (LanceDB Arrow vectors + disk-backed native FTS + exact search) |
| `grain/rerank.py` | Local CrossEncoder reranker (offline-first HF cache) |
| `grain/retrieve.py` | Hybrid retrieval: vector top-k + FTS top-k + bounded exact identifier lookup |
| `mill/config.py` | Offline `.env` loader, `save_env_values`, optional `probe_chat` |
| `mill/runtime.py` | Long-lived `Mill` runtime caching embeddings, reranker, `SpanStore` handle, optional LLM client |
| `mill/evidence.py` | Per-query `EvidenceStore`, query normalization, candidate filtering |
| `mill/budget.py` | Token window packing for opt-in LLM stages |
| `mill/pipeline.py` | `run_query()` → `QueryResult` (`SpanRef`s + `span_ids` + stamped `Run`) |
| `mill/llm.py`, `mill/prompts.py` | Opt-in local OpenAI-compatible structured JSON client (`rewrite`, `assess`) |
| `mill/runs.py` | Append-only JSONL exhaust under `data/runs/YYYYMMDD.jsonl` |
| `app/cli.py`, `app/gui.py`, `app/lifecycle.py` | Headless CLI (`aleo-mill`) + Config & Corpus Workbench GUI |

## Plugin seams

Mill is built as replaceable local stages with in-tree defaults. Third-party tools (e.g. Docling, LanceDB) sit *behind* Mill adapters so domain packs can compose per-corpus capabilities without vendor lock-in. Full rules: [PLAN.md — Plugin architecture](PLAN.md#plugin-architecture-language--and-domain-agnostic-core).

| Seam | Today | Planned direction |
|---|---|---|
| Document reader | `reader=` on ingest; dispatch in `grain/readers.py` | Registered readers by extension/corpus + optional Docling adapter |
| OCR / HTR | Tesseract print in `readers.py` | Multi-hypothesis `alts`, boxes, quality flags, English form handwriting; external HTR packs |
| Normalizer / hygiene | Minimal whitespace cleanup | Pluggable Unicode NFKC, de-hyphenation, header/footer strip, chunk `role` tagging |
| Embeddings | `LocalEmbeddings` (`EMBEDDING_MODEL`) | Embedder interface; stamped on index + `Run` |
| Store (vector + FTS) | `SpanStore` protocol → `LanceStore` (LanceDB + native FTS) | Future local backends register behind `SpanStore` (`STORE_BACKEND`) + manifest/`needles`/nested metadata |
| Exact / needles | `IDENTIFIERS` regex + `$contains` | `needles` table + two-layer discovery + human-curated `needles.yaml` + domain extractors |
| Rerank | `LocalReranker` (`RERANKER_MODEL`) | Reranker interface |
| Retrieval backend | `embeddings` | Backend switch (`embeddings` \| `pageindex`) sharing post-retrieve stages |

## Hard constraints

1. **LLM-free by default** — runs on any local CPU box with no chat server.
2. **Everything stays on-box** — readers, OCR, embeddings, reranker, index, and optional LLM calls never send corpus bytes off the machine.
3. **Durable Span IDs** — downstream callers pass `span_id`s and call `resolve` out of band instead of duplicating text blobs.
4. **No prose synthesis in Mill** — Mill returns ranked, verifiable spans (or empty/low-quality signals); consumer apps own chat, formatting, and domain workflows.
5. **No silent drops** — failed files, duplicates, and unreadable pages are recorded explicitly rather than quietly skipped.
6. **Pluggable without lock-in** — stage backends swap behind Mill's canonical document/span contract and stamp every index and `Run`.
