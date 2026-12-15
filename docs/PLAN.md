# Build plan: Aleo Mill

This repo is **Aleo Mill** — a generalized, local-only document digester. Point it at raw grain on disk, grind an index, and return ranked, durable `SpanRef`s (with on-demand quote/geometry resolution and stamped run exhaust).

**Mill is pure data processing — not a chatbot.** The default pipeline runs with zero chat LLM (`retrieve` → filter → local cross-encoder rerank). Optional LLM stages (`rewrite`, `assess`) are opt-in and return structured JSON IDs, never prose chat. Conversational UIs, form fill/review (**Binder**), PII/retention culling (**Sieve**), and offline grading (**Proof**) live in sibling repos — see [ALEO.md](ALEO.md). Current system layout: [ARCHITECTURE.md](ARCHITECTURE.md).

## Scope

| In Mill | Not Mill |
|---|---|
| Multi-format ingest, hygiene, chunking, indexing | Prose chat / conversational assistant |
| `status`, `ingest`, `retrieve`, `query`, `resolve` | Offline eval scoring & promotion (**Proof**) |
| Hybrid retrieval (vector + FTS + needles) + local rerank + opt-in LLM stages | Form templates, field mapping, review UI (**Binder**) |
| Append-only stamped `Run` exhaust (`data/runs/`) | Upstream PII/retention redaction (**Sieve**) |
| Scalable local `SpanStore` (`ChromaStore` → `LanceStore`) | Shared runtime package (**Millstone**, later) |
| Pluggable stage interfaces + built-in defaults | Audit trail product (**Bakelog**, later) |
| OCR-aware flour (`bbox`, `alts`, `quality`, English form handwriting) | Domain packs / script-specific HTR / facsimile UIs (siblings) |

## Flour shapes (inter-app contract)

Mill produces three shapes. Downstream Aleo apps consume them and never re-ingest.

| Shape | From | Consumers |
|---|---|---|
| **`SpanRef` / `Span`** | `retrieve`, `query`, `resolve` | Binder, Tin, Proof, chat clients |
| **`QueryResult`** | `query` | CLI `--json`, Workbench GUI, headless callers |
| **`Run`** | every `query` → `data/runs/YYYYMMDD.jsonl` | Proof (later Bakelog) |

**`SpanRef` (thin handoff):** `id` (16-hex content-addressed `span_id`), `source`, `page` (or `locator` + `locator_type`), `score`, optional `text`. Full `Span` (from `resolve`) adds `text`, `headings`, `role`, and optional OCR-aware fields (`bbox`, `alts`, `quality`). Consumers ignore unknown fields.

**`QueryResult`:** `query`, `effective_query`, `spans` (ordered `SpanRef`s), `span_ids`, `trace`, `run`.

**`Run` (exhaust):** one JSON object per query. No API keys, no full settings dumps. Mill only **appends**; it never modifies `evals/`.

```json
{
  "id": "uuid",
  "ts": "ISO-8601",
  "question": "...",
  "effective_query": "...",
  "trace": ["search", "filter", "rerank"],
  "queries_run": ["..."],
  "retrievals": [{"query": "...", "hit_ids": ["..."], "distances": [0.2]}],
  "kept": ["a1b2c3d4e5f60718"],
  "citations": [{"source": "manual.pdf", "page": 4}],
  "outcome": "ready",
  "prompt_tokens": [],
  "completion_tokens": [],
  "retrieval_count": 1,
  "stamp": {
    "store_backend": "lance",
    "retrieval_backend": "embeddings",
    "embedding_model": "...",
    "reranker_model": "...",
    "llm_stages": [],
    "llm_model": null
  },
  "label": null
}
```

**`label` (optional overlay):** Mill leaves `null`. Proof or a human reviewer may attach it later:

```json
{
  "verdict": "pass|fail|unset",
  "fail_stage": "retrieved|filtered|reranked|assessed|refuse|null",
  "source": "proof|human|auto",
  "notes": ""
}
```

## Plugin architecture (language- and domain-agnostic core)

Mill core stays domain- and script-blind. Heavy stages sit behind replaceable interfaces with built-in defaults; domain packs register per corpus without forking Mill.

| Stage | Built-in default | Plugin replaces / extends |
|---|---|---|
| **Document reader** | `grain/readers.py` by extension (`pypdf`, EPUB, DOCX, PPTX, HTML, TXT/MD, CSV/TSV, images) | Optional Docling adapter; custom formats / IIIF / TEI |
| **OCR / HTR** | Tesseract print (`-l` configurable) + **English form-handwriting engine** | Extra OCR engines for `alts`; manuscript HTR packs |
| **Normalizer** | Unicode NFKC + de-hyphenation + ligature cleanup | Script normalizers (polytonic Greek, diacritics, domain folds) |
| **Confusion / fuzzy table** | Generic OCR confusion hook (Slice C) | Per-script OCR/HTR confusion weights |
| **Chunker** | Structure-aware heading/item split with window fallback | Domain chunkers (forms, tables, TEI, manuscript lines) |
| **Embedder** | Local SentenceTransformer (`EMBEDDING_MODEL`) | Alternate local embedding backends |
| **SpanStore (vector + FTS)** | Chroma → **LanceDB** (`STORE_BACKEND`) | Alternate local stores behind `SpanStore` |
| **Exact / needles** | Two-layer programmatic discovery + `needles` table + `needles.yaml` | Domain needle extractors (codes, tags, shelfmarks, citations) |
| **Reranker** | Local CrossEncoder (`RERANKER_MODEL`) | Alternate local rerankers |
| **Retrieval backend** | `embeddings` (later `pageindex`) | Alternate candidate generators behind the same post-retrieve path |

**Rules:**
1. **Stable flour contract** — plugins may add optional Span fields; they must not break `id`/`source`/`page`/`text`/`score` or the `status`/`ingest`/`retrieve`/`query`/`resolve` surface.
2. **Stamp everything** — active store, reader/OCR engines, embedder, reranker, normalizer, and retrieval backend are stamped on the index and every `Run`; mismatch requires `--rebuild`.
3. **On-box only** — all plugins execute locally; corpus bytes never leave the machine.
4. **Explicit discovery** — configure via env / corpus config / entry points, not import magic; one active backend per stage per process unless explicitly multi (e.g. OCR `alts`, needle extractors).
5. **No parser lock-in; per-corpus composition** — third-party parsers (such as Docling) sit *behind* Mill's reader adapter and translate into Mill's own canonical document/span structures at the boundary. Vendor types never leak into Mill core, `SpanStore`, or downstream contracts. A corpus profile can mix readers by file type (e.g. Docling for complex PDFs, built-in readers for EPUB/CSV, custom plugins for TEI/IIIF) and attach corpus-specific stages (handwriting HTR, OCR `alts`, normalizers, needle extractors, custom chunkers) on top of or instead of Docling.

## Retrieval backends

Candidate generation is configurable; post-retrieve filtering, reranking, and `Run` exhaust stay shared.

| Mode | When | Cost | Tradeoff |
|---|---|---|---|
| **`embeddings`** (default) | Day-to-day / thrift / large corpora | Local embed + ANN + FTS + needles | Similarity ≠ applicability (mitigated by rerank / opt-in `assess`) |
| **`pageindex`** (later) | Setup / accuracy on long structured manuals | Local LLM tree navigation | Weak models navigate poorly; scans need OCR first |

One active `RETRIEVAL_BACKEND` per process; separate on-disk stores (`data/processed/lance/` vs `data/processed/pageindex/`); local-only endpoints; `needles` lookup stays active beside either backend.

## Lessons from Docling & haiku.rag (vs. Mill today)

Docling (MIT document parser) and haiku.rag (embedded local digester on LanceDB + Docling) solve provenance and structure problems Mill has not addressed yet.

| Area | Mill today | Docling / haiku.rag | Action for Mill |
|---|---|---|---|
| **Intermediate format** | Flat page text (`{path, page_number, content}`) | Lossless structured JSON (items, tables, headings, `prov`) | Stop discarding layout before chunking; persist a per-source structure sidecar when readers emit layout/boxes. |
| **Chunking** | Page-local character windows (`pack_blocks`) | Structure-aware `HybridChunker` (item/heading boundaries + token cap) | Add heading breadcrumbs (`headings: list[str]`) and item/heading-aware chunking before falling back to char windows. |
| **Provenance & boxes** | Chunk metadata has `source`, `page`, `ordinal` | Two-layer: thin chunk refs → resolve `bbox` on demand against stored structure + original | Keep `SpanRef` thin; resolve `bbox` geometry and item refs via `resolve()`. Document one page-local coordinate origin. |
| **Context expansion** | Returns matched chunk as-is | Section-aware `expand_context` bounded by budget | Add `resolve(..., expand=True)` to pull enclosing section context so governing qualifiers stay attached. |
| **Storage & FTS** | Chroma + in-memory Python BM25 | Embedded LanceDB (Arrow + Tantivy FTS + nested metadata + snapshots) | Migrate behind `SpanStore` to `LanceStore` (see Storage & scale below). |
| **Default query path** | **LLM-free** (hybrid + rerank; LLM opt-in) | Agentic LLM RAG | Keep Mill's LLM-free default; downstream apps own chat/prose. |
| **OCR uncertainty & forms** | Planned below: `alts`, confusion fuzzy, `quality`, form handwriting | Single-string OCR; no confusion table or form blank-vs-failed semantics | Build Mill's OCR-aware flour — this is the gap standard RAG misses. |

**Docling integration rule:** ship Docling as an optional extra behind `grain/readers.py` (so lightweight installs stay lean and fast), translate into Mill's canonical document model at the boundary, and support air-gapped execution via prefetched weights (`docling-tools models download` + `DOCLING_ARTIFACTS_PATH`).

## Storage & scale plan (DB upgrade)

Six bottlenecks in the current stack will break on large corpora (10k+ files / 1M+ chunks) or block OCR-aware metadata:

1. **In-memory BM25 (`grain/lexical.py`)** — loads every chunk and metadata into Python RAM on startup.
2. **Unbatched embed + upsert (`grain/ingest.py`)** — embeds whole files in one call and hits Chroma's SQLite batch ceiling.
3. **No file manifest** — re-reads, re-chunks, and re-OCRs every file on disk before checking chunk hashes.
4. **Full-collection metadata scan (`_stored_sources`)** — `status` scans every chunk just to list indexed files.
5. **Unbounded exact search (`$contains`)** — no `limit` and full-corpus substring scan.
6. **Chroma flat metadata** — scalar-only (`str|int|float|bool`) cannot natively store `headings`, `bbox`, `alts`, or `quality`.

### Upgrade steps

1. **Extract `SpanStore` interface (`grain/store.py`)** — remove direct `chromadb.Collection` coupling from `runtime`, `ingest`, `retrieve`, and `lexical`:
   - `vector_search(qvec, k, filters)` · `lexical_search(query, k, filters)` · `needle_search(keys, limit)` · `resolve(ids)`
   - `upsert_batch(chunks)` · `delete_source(source)` · `list_sources()` · `count()`
   - `get_manifest()` · `upsert_manifest(entry)` · `delete_manifest(source)`
   - `read_stamp()` · `write_stamp(stamp)`
2. **File manifest + batched ingest + bounded exact lookup** — store `source → {sha256, mtime, size, chunk_count, doc_date, status, duplicate_of, stamp}` so unchanged files skip open/OCR and `status` is O(files); embed & upsert in fixed batches (64–256 chunks).
3. **Wrap Chroma as `ChromaStore`** — proves the seam without breaking existing indexes.
4. **Implement `LanceStore` (LanceDB under `data/processed/lance/`)**:
   - Single embedded directory (no daemon): Arrow columnar vectors + disk-backed **Tantivy Unicode BM25 FTS** + native nested structs/lists (`headings`, `bbox`, `alts`, `quality`, `doc_item_refs`) + `files` manifest table + `documents` structure sidecar table + `needles` table + MVCC snapshots/vacuum.
   - Select via `STORE_BACKEND=lance|chroma` (defaulting to `lance` once proven; stamped on index + `Run`).

## Needles table & two-layer discovery (human-in-the-loop)

Replace the hardcoded `IDENTIFIERS` regex + full-collection `$contains` scan with a dedicated indexed **`needles` table** built programmatically per corpus and reviewable by a human.

### Two-layer programmatic discovery

1. **Layer 1 — Per-chunk shape & plugin extractors (at ingest, zero corpus state):**
   - Generic structural shapes: alphanumeric codes/tags mixing letters+digits with `-`, `.`, `/`, `_` (`P-104B`, `SOP-412`, `1910.147`, `50-00-0`, `ISO-9001`, `VFD-09`) and short all-caps acronyms (`LOTO`, `SDS`, `RFC`, `API`).
   - Pluggable domain extractors (`extract(text) -> list[Needle(kind, raw, key)]`) for regulatory codes, SKUs, equipment tags, legal citations, manuscript shelfmarks.
   - Runs on canonical text **and** OCR `alts` (`is_alt=True`).
2. **Layer 2 — Corpus-profiled discovery (post-ingest pass per corpus):**
   - Repeated identifier / proper phrases (`Bay 4`, `North Boiler`, `Module X`, `Project Alpha`) filtered to a document-frequency sweet spot (`df >= 2` to drop OCR typos; `df <= 20%` of docs to drop boilerplate).
   - Table / form label values when readers preserve structure (`Equipment ID:`, `Model:`, `Document #:`).
   - Recurring non-dictionary tokens (proprietary gear, chemical/part codes). Excludes `low`/`unreadable` OCR spans.

### Human-in-the-loop review workflow

- Mill writes discovered candidates + stats (`df`, sample `raw` forms, `kind`) to a generated file (`data/processed/<store>/needles.discovered.yaml`).
- A human curates a separate override file (`config/needles.yaml` or `<corpus>/needles.yaml`) so re-running discovery never clobbers manual edits:
  - `include:` — force-add missed terms/tags/phrases, with optional `aliases:` mapping variants to one `key`.
  - `exclude:` — blocklist noisy/boilerplate candidates.
- CLI: `aleo-mill needles discover` → human reviews/edits `needles.yaml` → `aleo-mill needles apply` rebuilds the `needles` table without re-embedding chunks.

### `needles` table schema & query flow

| Column | Type | Role |
|---|---|---|
| `key` | `string` (indexed) | Normalized lookup key (shared `normalize_needle()`) |
| `raw` | `string` | Surface form as found |
| `kind` | `string` | `code` \| `acronym` \| `entity_num` \| `header_val` \| `custom` \| plugin kind |
| `span_id` | `string` | Foreign key into `spans` |
| `source` | `string` | Source path (for `delete_source` cleanup) |
| `is_alt` | `bool` | `false` = canonical text; `true` = OCR alt |
| `confidence` | `float` | `1.0` for native text; OCR confidence for scanned alts |

**Query time:** run the exact same `normalize_needle()` + Layer-1 extractors + compiled Layer-2/override matcher on the query → indexed lookup on `needles.key` with a hard `limit` → optional confusion-table fallback (`O↔0`, `I/l↔1`) ranked below exact hits → resolve `span_id`s and merge before rerank.

## Noise, hygiene & sharp corners

Core rule: **strip repetition, tag structure, score quality — never silently throw away pages.** Silent drops hide missing clauses or unreadable fields; explicit tags (`role`, `quality.tier`, `duplicate_of`, manifest `status`) let retrieval ignore noise by default while keeping `status`, Binder, and Proof honest.

1. **Filesystem & hostile inputs:** skip hidden paths (`.git`, `.DS_Store`), Office lockfiles (`~$*.docx`), and symlinks resolving outside `RAW_DOCS_DIR`; content-hash exact duplicate files (`duplicate_of`); cap file size/pages/timeouts and handle password-protected/corrupt/non-UTF-8 files with explicit manifest `failed` rows.
2. **Reading & layout:** trigger OCR on **mixed native + image PDF pages** (low text density or large embedded images, not only `not text.strip()`); skip DOCX tracked deletions (`w:del` / `w:moveFrom`); detect/correct scan rotation (OSD + deskew); repeat table headers across split chunks; track `locator_type` (`page` | `section` | `sheet:row` | `slide` | `chapter`) for non-paginated formats; flag `has_visuals=True` when figures/schematics/equations are present.
3. **Text hygiene & chunking:** Unicode-aware tokenization (replace ASCII-only `[a-z0-9]+`) + Normalizer (NFKC, de-hyphenation, ligatures, soft hyphens); strip per-document running headers/footers/watermarks (>50% page repetition); tag chunk `role` (`body` | `toc` | `cover` | `index` | `table` | `footnote` | `boilerplate`) and down-rank non-body by default; preserve cross-page conditions via structure-aware chunking + `expand`.
4. **Indexing & retrieval hygiene:** per-file atomic commits across `spans`/`needles`/`manifest`; optional per-source diversity cap so one giant file cannot flood `top_n`; store document dates/revisions in the manifest; down-rank `low` OCR quality and surface `unreadable` pages explicitly. (Upstream PII/retention culling belongs to **Aleo Sieve**.)

## OCR-aware flour (generic scanned & form corpora)

Generic upgrades for any scanned, photographed, or mixed-print/handwriting corpus (manuals, filled forms, papers, manuscripts via sibling packs):

1. **OCR alternatives (`alts`):** preserve alternate readings (multi-engine / native text layer) on the span and in `needles` (`is_alt=True`) so lexical/needle search hits any hypothesis while canonical `text` drives display and `span_id`.
2. **OCR-aware fuzzy lookup:** weighted confusion table (`O↔0`, `I/l↔1`, pluggable per script) beside exact needles/BM25 with exact-first ranking — not unweighted edit-distance soup.
3. **Page boxes (`bbox`):** word/line page-local geometry with one documented coordinate origin (native PDF positions, Tesseract TSV, or Docling `prov`) resolved on demand via `resolve()` so clients can highlight exact spans on the source page.
4. **Honest quality flags (`quality`):** stamp `tier` (`native` | `multi_pass` | `first_pass` | `low` | `unreadable`), `confidence`, and `engines` on spans and runs. Down-rank or fail closed when only thin OCR exists; never pretend low-quality scans are native text.
5. **English form handwriting (in current Mill stack):** printed template OCR **plus** a local handwriting-capable English engine for filled blanks, emitting boxes + confidence and distinguishing *intentionally blank field* from *unreadable / OCR failed* (consumed by Binder).

| Optional Span field | Shape |
|---|---|
| `bbox` | `{x, y, w, h, page_w?, page_h?}` (or list of item/word boxes) |
| `alts` | `[{text, engine?, score?}, …]` |
| `quality` | `{tier, confidence?, engines?}` |

**Done when:** a scan with wrong primary OCR but right alt retrieves via needle/BM25; a known confusion (`O`/`0`) hits without embeddings; `resolve()` returns highlight geometry; low-quality scans are flagged/down-ranked; a filled English form yields handwriting spans with boxes/confidence and distinct blank vs unreadable findings.

## Out of Mill (handoffs & future sibling packs)

- **Binder:** blank/filled form templates, field maps, row-level review consuming Mill spans (including English form handwriting). Uploads stay outside Mill's reference index.
- **Proof:** offline grading of `data/runs/` by `stamp`, failure-stage histograms, explicit promotion into eval suites.
- **Scale / external observation tools:** gated external observations (sensors, weather, etc.) rendered beside corpus spans; observation ≠ documentary rule.
- **Greek HTR / patristic pack (future sibling under `aleo/`):** registers script-trained Greek HTR (e.g. kraken), polytonic normalizer, Greek confusion table, and rights-clear IIIF/TEI adapters into Mill's plugin seams. Independent of Mill's English form handwriting. Open datasets when ready:
  - Print OCR GT: [Patrologia Graeca GT v2](https://zenodo.org/records/20008699) (CC BY 4.0) · [calfa-co/Patrologia-Graeca](https://github.com/calfa-co/Patrologia-Graeca)
  - Print/edition grain: [PG OCRized](https://zenodo.org/records/15780625) · [PTA data](https://pta.bbaw.de/en/project/data)
  - Manuscript HTR GT: [PTA/GreekHTR](https://github.com/PatristicTextArchive/GreekHTR) · [Palatine Anthology GT](https://htr-united.github.io/share.html?id=548220461) · [NOMIKOS](https://huggingface.co/datasets/nomikos-project/greek-manuscript-htr) · [Vat. gr. 2228 / Phil. gr. 130](https://zenodo.org/records/19425687) + own line transcripts (check image rights separately; Pinakes is catalog-only; TLG is licensed).

## Build order

1. **Baseline replay** — run current `query` pipeline over `evals/questions.jsonl` to freeze recall, refusal, and latency in stamped `data/runs/` before changing storage.
2. **Storage, scale & ingest hygiene** — extract `SpanStore`, add file manifest (`sha256`, `failed`, `duplicate_of`, dates) + batched embed/upsert + immediate hygiene fixes (hidden/symlink guards, Unicode tokenizer, mixed native+image PDF OCR, skip DOCX `w:del`, NFKC/de-hyphenation, header/footer strip, chunk `role` tags, per-source diversity cap), wrap `ChromaStore`, then land `LanceStore` (LanceDB vectors + Tantivy FTS + nested metadata + manifest/structure/`needles` tables) behind `STORE_BACKEND`.
3. **Needles & HITL review** — build Layer-1 + Layer-2 programmatic needle discovery, `needles.discovered.yaml` / `needles.yaml` override loop, and `aleo-mill needles discover|apply`.
4. **Provenance & structure** — persist per-source structure sidecars, add heading breadcrumbs + structure-aware chunking + `resolve(..., expand=True)` + on-demand `bbox` resolution, and wire the optional Docling reader plugin (behind Mill's adapter, air-gap ready).
5. **OCR-aware flour** — `alts`, confusion-table fuzzy lookup, `quality.tier` gating, and the local **English form-handwriting** engine (exposing OCR/HTR + confusion plugin seams).
6. **Later** — `pageindex` retrieval backend; sibling packs (Sieve, Binder, Proof, Greek HTR, archive/email/XLSX readers as real grain demands them).

If a query finds the right page but drops a governing condition, fix chunking / context expansion / hygiene before adding new backends or downstream apps. Every new Mill stage extends the `Run` / index `stamp` so Proof can compare runs cleanly.
