# Architecture — Aleo Mill

**Aleo Mill** digests local documents (grain → flour) and exposes a deterministic, LLM-free query surface by default. Downstream apps (chat UIs, Binder, Proof, Tin) call Mill's `status` / `ingest` / `retrieve` / `query` / `resolve` contract and never re-ingest.

For roadmap and planned upgrades (reader modules, structure sidecars, OCR-aware flour): [PLAN.md](PLAN.md). Family map: [ALEO.md](ALEO.md).

```
data/raw/**/*  (PDF, EPUB, DOCX, PPTX, HTML, TXT/MD, CSV/TSV, images)
        │
        ▼
   [1] DocumentReader modules → MillDocument
        ← grain/readers/ (register_reader; digester never imports vendors)
        │
        ▼
   [2] hygiene + chunk + span_id
        ← grain/hygiene.py, grain/ingest.py, grain/spans.py
        │
        ▼
   [3] embed chunks (local)                    ← grain/embeddings.py
        │
        ▼
   [4] SpanStore → LanceDB spans generation + SQLite state.db
        ← data/processed/lance/corpora/<id>/, grain/store/
        │
   query
        │
        ▼
   [5] hybrid retrieve (vector + FTS + needles) ← grain/retrieve.py
        │
        ▼
   [6] filter + per-source cap + local rerank   ← mill/evidence.py, grain/rerank.py
        │
        ▼
   [7] [opt-in] LLM rewrite / applicability    ← mill/pipeline.py (MILL_LLM_STAGES)
        │
        ▼
   SpanRefs (+ resolve by id) + corpora/<id>/audit.db → CLI | Workbench GUI | Binder | Proof | Chat apps
```

## Components (`src/grain`, `src/mill`, `src/app`)

| Module | Job |
|---|---|
| `grain/readers/` | `DocumentReader` registry; `builtin/` extractors; optional PDF modules each in their own file (`docling.py`, `marker.py`, `mineru.py`, `unstructured.py`, `pymupdf4llm.py`) |
| `grain/hygiene.py` | NFKC/ligature/de-hyphen, Unicode tokenize, layout roles, header/footer strip, path guards, diversity |
| `grain/packs/` | `language/` + `context/` packs; `LANGUAGE_PACKS` (default `en`) / `CONTEXT_PACKS` (default `base`). Each `Mill` owns its merged hygiene; packs are not process-global |
| `grain/spans.py` | Content-addressed `span_id`, `SpanRef` builders |
| `grain/expand.py` | Query-time `resolve(..., expand=True)` section context, heading-bounded. Reads neighbors outward from the hit in `(page, ordinal, id)` order, in small batches, until the section or char budget ends |
| `grain/bbox.py` | On-demand `resolve()` page-local boxes from the active structure sidecar |
| `grain/ingest.py` | Digester: walk each configured corpus root → **reader interface** → extract caps (`INGEST_MAX_PAGES`, `INGEST_MAX_EXTRACTED_BYTES`) → structure-aware chunk (window fallback) → manifest → batched embed → Layer-1 needles. Unavailable roots are isolated; `--verify-hashes` forces a full rehash |
| `grain/changes.py` | `ChangeBatch` validation, reconciliation diffs, and `ingest_changes` incremental apply; empty batches do not scan |
| `grain/watch.py` | Polling-first `aleo-mill watch` monitor. Stat scans are the source of truth; optional inotify hints run only on local filesystems. Settled changes coalesce into `ChangeBatch`es for `Mill.ingest_changes` |
| `grain/embeddings.py` | Local SentenceTransformer embedder, loaded by path from the verified model store |
| `grain/store/` | `SpanStore` protocol + `CorpusStore` (Lance `spans` generation, SQLite documents/needles/meta) |
| `grain/needles/` | Layer-1 extractors, Layer-2 discover over streamed spans, HITL overrides, apply, query matcher. Indexing and queries share `canonical_needle_key` (normalize, exclude, alias, exclude canonical) |
| `grain/rerank.py` | Local CrossEncoder reranker, loaded the same way |
| `grain/procenv.py` | Allowlisted child-process environments (`tool`, `worker`, `desktop` profiles); one-way Hugging Face offline switch; library telemetry always off |
| `grain/retrieve.py` | Hybrid retrieval: vector + FTS + needle lookup. A hit found by both cosine and BM25 keeps both scores |
| `mill/config.py` | Offline, non-exporting `.env` loader, `CONFIG_SPECS` registry, `save_env_values`, LLM endpoint policy and HTTP clients, optional `probe_chat` |
| `mill/models/` | Pinned model components (`pins.json`), verified store, install, export/import. Stdlib only |
| `mill/stamp.py` | `index_stamp_for` (re-embed gate) vs `stamp_for` (Run exhaust) |
| `mill/runtime.py` | Long-lived `Mill` caching embeddings, reranker, store, needle policy. `Mill.close` releases those handles and persistent reader workers |
| `mill/evidence.py` | Per-query `EvidenceStore`, filtering |
| `mill/pipeline.py` | `run_query()` → `QueryResult` + stamped `Run`. Retrieve uses `max(k, top_n)`. With reranking, the candidate pool is at least `RERANK_POOL_MIN`. A count cap that drops candidates is recorded on the run attempt. Optional LLM stages call `complete_result` only |
| `mill/runs.py` | Append-only runs in `corpora/<id>/audit.db`; verified daily archives under `runs/archive/`, export and clearing |
| `app/cli.py`, `app/gui.py`, `app/lifecycle.py` | CLI + Workbench GUI (config/packs, drop-folder import, query). Step 4: Readers panel (active / disabled / unavailable), compare/diff, review queue |

## Plugin seams

Same pattern across packs, needles, and readers: **protocol + `register_*` + config selects any or all**.

| Seam | Today | Planned direction |
|---|---|---|
| Document reader | Builtin + optional PDF modules; isolated readers reuse one allowlisted worker until timeout, crash, reader error, or a 2 GiB RSS cap. Sequential compare writes bakeoff shadows under `corpora/<id>/compare_cache/`; ingest writes the active parse to content-addressed `corpora/<id>/parse_cache/`; review decisions (YAML import/export) and advisory `--llm` suggestions live in `state.db`. Compare preview scales a page down when it would exceed 4,000,000 pixels. OCR, Docling, Unstructured, and MinerU knobs are rebuild-required stamp fields and enter `reader_cfg_hash`. Human `prefer` and page overrides skip `READERS_DISABLE`. `PDF_READER_PREFERENCE` ranks PDF readers (default mains docling, marker, mineru; unstructured last). Rebuild and incremental ingest compare new or changed PDFs with a tiered reader set unless `COMPARE_ALL_READERS` is on. Bakeoff skips `skip_index` and oversized files before extraction. Ambiguous table or identifier disagreements stay in `reader_reviews` for a human | Human curation remains the index authority |
| OCR / HTR | Tesseract print in `grain/readers/builtin/` | Multi-hypothesis `alts`, boxes, quality, English form handwriting |
| Normalizer / hygiene | `grain/hygiene.py` + `grain/packs/` | Script normalizers (polytonic Greek, …) via `register_language` / `register_context` |
| Embeddings | `LocalEmbeddings` | Embedder interface; in index stamp |
| Store | `SpanStore` → `CorpusStore`: LanceDB strictly for `spans` (vectors + FTS + scalar BTree, batched writes); stdlib SQLite WAL `state.db` (meta, roots, documents, needles, curation, active pointer), plus `registry.json`, keyed by `source_key` (`root_id:rel`). `CORPUS_ROOTS` binds multiple host folders. Queries read local state when a root is offline. `LANCE_DIR` stays on local disk. Separate `audit.db` for runs with rolling `.jsonl.gz` archives, verified export and tombstoned clearing | — |
| Exact / needles | `grain/needles/` + HITL overrides in `state.db` | Domain extractors via `register_extractor` |
| Rerank | `LocalReranker` | Reranker interface |
| Retrieval backend | `embeddings` | Later `pageindex` |

## Hard constraints

1. **LLM-free by default** — runs on any local CPU box with no chat server.
2. **Everything stays on-box** — readers, OCR, embeddings, reranker, index, and optional LLM calls never send corpus bytes off the machine.
3. **Durable Span IDs** — downstream callers pass `span_id`s and call `resolve` out of band.
4. **No prose synthesis in Mill** — ranked, verifiable spans only.
5. **No silent drops** — failed files, duplicates, and stripped running headers are recorded explicitly.
6. **Pluggable without lock-in** — stage backends swap behind Mill's canonical document/span contract; index stamp vs run stamp stay separate.
