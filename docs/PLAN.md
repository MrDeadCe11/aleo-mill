# Build plan: Aleo Mill

This repo is **Aleo Mill** — a generalized, local-only document digester. Point it at raw grain on disk, grind an index, and return ranked, durable `SpanRef`s (with on-demand quote/geometry resolution and stamped run exhaust).

**Mill is pure data processing — not a chatbot.** The default pipeline runs with zero chat LLM (`retrieve` → filter → local cross-encoder rerank). Optional LLM stages (`rewrite`, `assess`) are opt-in and return structured JSON IDs, never prose chat. Conversational UIs, form fill/review (**Binder**), PII/retention culling (**Sieve**), and offline grading (**Proof**) live in sibling repos — see [ALEO.md](ALEO.md). Current system layout: [ARCHITECTURE.md](ARCHITECTURE.md).

## Scope

| In Mill | Not Mill |
|---|---|
| Multi-format ingest, hygiene, chunking, indexing | Prose chat / conversational assistant |
| `status`, `ingest`, `retrieve`, `query`, `resolve`, `config` | Offline eval scoring & promotion (**Proof**) |
| Hybrid retrieval (vector + FTS + needles) + local rerank + opt-in LLM stages | Form templates, field mapping, review UI (**Binder**) |
| Append-only stamped `Run` exhaust (`data/runs/`) | Upstream PII/retention redaction (**Sieve**) |
| Scalable local `SpanStore` (`LanceStore` + future backends) | Shared runtime package (**Millstone**, later) |
| Pluggable stage interfaces + built-in defaults | Audit trail product (**Bakelog**, later) |
| OCR-aware flour (`bbox`, `alts`, `quality`, English form handwriting) | Domain packs / script-specific HTR / facsimile UIs (siblings) |

## Flour shapes (inter-app contract)

Mill produces three shapes. Downstream Aleo apps consume them and never re-ingest.

| Shape | From | Consumers |
|---|---|---|
| **`SpanRef` / `Span`** | `retrieve`, `query`, `resolve` | Binder, Tin, Proof, chat clients |
| **`QueryResult`** | `query` | CLI `--json`, Workbench GUI, headless callers |
| **`Run`** | every `query` → `data/runs/YYYYMMDD.jsonl` | Proof (later Bakelog) |

**`SpanRef` (thin handoff):** `id` (16-hex content-addressed `span_id`), `source`, `path` (corpus file path for opening the document), `page` (or `locator` + `locator_type`), `score`, optional `text`. Full `Span` (from `resolve`) adds `text`, `headings`, `role`, and optional OCR-aware fields (`bbox`, `alts`, `quality`). `resolve(..., expand=True)` may add `expanded_text` and `expanded_ids`. Consumers ignore unknown fields.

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
  "retrievals": [{
    "query": "...",
    "hit_ids": ["a1b2c3d4e5f60718"],
    "distances": [0.2],
    "candidates": [{"id": "a1b2c3d4e5f60718", "source": "manual.pdf", "page": 4}],
    "filter_survivors": ["a1b2c3d4e5f60718"],
    "rerank_scores": {"a1b2c3d4e5f60718": 2.5},
    "selected": ["a1b2c3d4e5f60718"]
  }],
  "query_settings": {"top_k": 10, "top_n": 4, "reranker_min_score": -4.0, "filter_overlap_weight": 0.55, "role_penalty_table": 0.55, "role_penalty_noise": 0.25},
  "kept": ["a1b2c3d4e5f60718"],
  "citations": [{"source": "manual.pdf", "page": 4}],
  "outcome": "ready|empty|error",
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

`filter_survivors` records what was eligible for final selection after filtering
and diversity caps. `selected` is before optional applicability assessment.
The [local auditor](CORPUS.md#local-run-audit) grades saved evidence without
re-querying Mill; old runs without stage evidence remain readable, including
historical `outcome: "refuse"` rows. A failed query appends `outcome: "error"`
with the same `id` the caller can audit.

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
| **Document reader** | `grain/readers/` plugin package: each reader is its own module behind a shared `DocumentReader` interface; digester (`ingest`) only calls that interface. Built-in modules for EPUB/DOCX/PPTX/HTML/TXT/CSV/images + legacy pypdf. Optional PDF modules: **Docling**, **Marker**, **MinerU**, **Unstructured**, **PyMuPDF4LLM**. Default: run all **enabled** PDF modules sequentially; disable any that prove redundant. | Custom formats / IIIF / TEI; `register_reader` |
| **OCR / HTR** | Tesseract print (`-l` configurable, TSV boxes + quality) | Optional handwriting `DocumentReader` (`role="supplement"`, added later); extra OCR engines for `alts`; manuscript HTR packs |
| **Normalizer / packs** | Unicode NFKC + de-hyphen; `LANGUAGE_PACKS` + `CONTEXT_PACKS` (default `en` + `base`) | Domain packs (`industrial`, `research`, …) via config; `register_language` / `register_context` |
| **Confusion / fuzzy table** | Generic OCR confusion hook (Slice C) | Per-script OCR/HTR confusion weights |
| **Chunker** | Structure-aware heading/item split with window fallback | Domain chunkers (forms, tables, TEI, manuscript lines) |
| **Embedder** | Local SentenceTransformer (`EMBEDDING_MODEL`) | Alternate local embedding backends |
| **SpanStore (vector + FTS)** | **LanceDB** (`LanceStore` via `STORE_BACKEND`) | Alternate local stores behind `SpanStore` |
| **Exact / needles** | Two-layer programmatic discovery + `needles` table + `needles.yaml` | Domain needle extractors (codes, tags, shelfmarks, citations) |
| **Reranker** | Local CrossEncoder (`RERANKER_MODEL`) | Alternate local rerankers |
| **Retrieval backend** | `embeddings` (later `pageindex`) | Alternate candidate generators behind the same post-retrieve path |

**Rules:**
1. **Stable flour contract** — plugins may add optional Span fields; they must not break `id`/`source`/`page`/`text`/`score` or the `status`/`ingest`/`retrieve`/`query`/`resolve` surface.
2. **Stamp everything** — active store, reader/OCR engines, embedder, reranker, normalizer, and retrieval backend are stamped on the index and every `Run`; mismatch requires `--rebuild`.
3. **On-box only** — all plugins execute locally; corpus bytes never leave the machine.
4. **Explicit discovery** — configure via env / corpus config / entry points, not import magic; one active backend per stage per process unless explicitly multi (readers, OCR `alts`, needle extractors).
5. **No parser lock-in; per-corpus composition** — document readers are modules behind one Mill `DocumentReader` interface (`id`, `extensions`, `available()`, `read(path) → MillDocument`). The digester never imports Docling/Marker/etc. directly. Register with `register_reader` (same pattern as `register_language` / `register_extractor`). Default PDF ingest runs every **enabled** module sequentially; config can disable a module (or a whole set) when it proves redundant, without uninstalling. Each module maps vendor output into Mill's canonical document/span structures at the boundary — vendor types never leak into Mill core, `SpanStore`, or flour. Optional heavy PDF modules stay optional deps. Custom plugins (TEI/IIIF) and corpus-specific stages attach the same way. Ingest is a one-time cost; slower model-backed parse is acceptable.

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

## Storage & scale plan (DB upgrade)

Six bottlenecks in the current stack will break on large corpora (10k+ files / 1M+ chunks) or block OCR-aware metadata:

1. **In-memory BM25 (`grain/lexical.py`)** — loads every chunk and metadata into Python RAM on startup.
2. **Unbatched embed + upsert (`grain/ingest.py`)** — embeds whole files in one call and hits Chroma's SQLite batch ceiling.
3. **No file manifest** — re-reads, re-chunks, and re-OCRs every file on disk before checking chunk hashes.
4. **Full-collection metadata scan (`_stored_sources`)** — `status` scans every chunk just to list indexed files.
5. **Unbounded exact search (`$contains`)** — no `limit` and full-corpus substring scan.
6. **Chroma flat metadata** — scalar-only (`str|int|float|bool`) cannot natively store `headings`, `bbox`, `alts`, or `quality`.

### Upgrade steps

1. **Extract `SpanStore` interface (`grain/store.py`) + `LanceStore` (done):**
   - `vector_search` · `lexical_search` (disk-backed Lance native FTS) · `exact_search` (bounded) · `resolve` · `upsert` · `delete_ids`/`delete_source` · `list_sources` · `count` · `rebuild` · `finalize_ingest`.
   - Selected via `STORE_BACKEND=lance` (`open_store()` registry leaves room for future local backends without touching `ingest`, `retrieve`, or `Mill`).
2. **File manifest + batched ingest + hygiene + `needles` table (done):**
   - **File manifest:** `{collection}__files` (`sha256`, `mtime`, `size`, `chunk_count`, `doc_date`, `status`, `duplicate_of`, index `stamp`, `error`); unchanged ok/duplicate skip; failed rows retry; coverage is O(files).
   - **Batched ingest + index stamp:** `INGEST_BATCH_SIZE`; `{collection}__meta` holds **index stamp** (embedder, chunk knobs, `index_version` from `mill.version`) separate from Run stamp (reranker / LLM stages).
   - **Hygiene:** path guards, mixed PDF OCR, DOCX `w:del` skip, NFKC/ligature/safe de-hyphen, Unicode tokenize, margin header/footer strip, roles, per-source diversity after filter.
   - **Needles:** `grain/needles/` Layer-1 + Layer-2 discover/apply + `config/needles.yaml` HITL; retrieve uses `needle_search`. Nested metadata / structure sidecars → Step 4.
3. **Private-data hardening & storage split (planned, Phases 2–4):**
   - **LanceDB for spans only:** keep Lance strictly on `generations/spans_g<N>/lance` with an explicit PyArrow schema, native FTS on `text`, scalar BTree indexes on `id` and `source_key`, and bounded Arrow batch writes (eliminating per-document table versions).
   - **Stdlib SQLite WAL (`STRICT`, `synchronous=FULL`, `PRAGMA user_version`, `0600`) for everything else:** `corpora/<id>/state.db` (`corpus_meta`, `corpus_roots`, `active_state`, `documents`, `needles`, curation/needle tables, crash-recovery `pending_ops`) and a separate `corpora/<id>/audit.db` (`runs`, `run_archives`, `run_tombstones` + verified rolling daily `.jsonl.gz` archives), indexed by atomic `corpora/registry.json`.
   - **Relative identity & pure derived cache:** replace absolute paths in `source` and `span_id` with canonical `source_key` (`<root_id>:<rel_path>`) resolved via `corpus_roots` only at OS boundaries; move active sidecars to a versioned, content-addressed `parse_cache/` with no duplicated mutable review notes; apply needle updates as a pure SQLite transaction without touching Lance.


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

1. **Filesystem & hostile inputs:** skip hidden paths (`.git`, `.DS_Store`), Office lockfiles (`~$*.docx`), and symlinks resolving outside `RAW_DOCS_DIR` (later: outside the configured multi-root allowlist); content-hash exact duplicate files (`duplicate_of`); cap file size/pages/timeouts and handle password-protected/corrupt/non-UTF-8 files with explicit manifest `failed` rows.
2. **Reading & layout:** trigger OCR on **mixed native + image PDF pages** (low text density or large embedded images, not only `not text.strip()`); skip DOCX tracked deletions (`w:del` / `w:moveFrom`); detect/correct scan rotation (OSD + deskew); repeat table headers across split chunks; track `locator_type` (`page` | `section` | `sheet:row` | `slide` | `chapter`) for non-paginated formats; flag `has_visuals=True` when figures/schematics/equations are present.
3. **Text hygiene & chunking:** Unicode-aware tokenization (replace ASCII-only `[a-z0-9]+`) + Normalizer (NFKC, de-hyphenation, ligatures, soft hyphens); strip per-document running headers/footers/watermarks (>50% page repetition); tag chunk `role` (`body` | `toc` | `cover` | `index` | `table` | `footnote` | `boilerplate`) and down-rank non-body by default; preserve cross-page conditions via structure-aware chunking + `expand`.
4. **Indexing & retrieval hygiene:** per-file atomic commits across `spans`/`needles`/`manifest`; optional per-source diversity cap so one giant file cannot flood `top_n`; store document dates/revisions in the manifest; down-rank `low` OCR quality and surface `unreadable` pages explicitly. (Upstream PII/retention culling belongs to **Aleo Sieve**.)

## OCR-aware flour (generic scanned & form corpora)

Generic upgrades for any scanned, photographed, or mixed-print/handwriting corpus (manuals, filled forms, papers, manuscripts via sibling packs):

1. **OCR alternatives (`alts`):** preserve alternate readings (multi-engine / native text layer) on the span and in `needles` (`is_alt=True`) so lexical/needle search hits any hypothesis while canonical `text` drives display and `span_id`.
2. **OCR-aware fuzzy lookup:** weighted confusion table (`O↔0`, `I/l↔1`, pluggable per script) beside exact needles/BM25 with exact-first ranking — not unweighted edit-distance soup.
3. **Page boxes (`bbox`):** word/line page-local geometry with one documented coordinate origin (native PDF positions, Tesseract TSV, or Docling `prov`) resolved on demand via `resolve()` so clients can highlight exact spans on the source page.
4. **Honest quality flags (`quality`):** stamp `tier` (`native` | `multi_pass` | `first_pass` | `low` | `unreadable`), `confidence`, and `engines` on spans and runs. Down-rank or fail closed when only thin OCR exists; never pretend low-quality scans are native text.
5. **English form handwriting (optional reader module, added later):** printed template OCR **plus** an optional local handwriting-capable `DocumentReader` (`role="supplement"` for mixed printed forms, or `prefer:` for purely handwritten pages), emitting boxes + confidence and distinguishing *intentionally blank field* from *unreadable / OCR failed* (consumed by Binder). Step 5 builds the contract and plugin seam without installing a handwriting engine yet.

| Optional Span field | Shape |
|---|---|
| `bbox` | `{x, y, w, h, page_w?, page_h?}` (or list of item/word boxes) |
| `alts` | `[{text, engine?, score?}, …]` |
| `quality` | `{tier, confidence?, engines?}` |
| `field_state` | `"filled" \| "blank" \| "unreadable"` (optional; used by form/handwriting readers) |

**Done when:** a scan with wrong primary OCR but right alt retrieves via needle/BM25; a known confusion (`O`/`0`) hits without embeddings; `resolve()` returns highlight geometry; low-quality scans are flagged/down-ranked; and a stub optional handwriting reader proves `filled` vs `blank` vs `unreadable` spans flow through ingest, sidecar, and `resolve()` with no core changes required when the real module is added later.

## Out of Mill (handoffs & future sibling packs)

- **Binder:** blank/filled form templates, field maps, row-level review consuming Mill spans (including English form handwriting). Uploads stay outside Mill's reference index.
- **Proof:** offline grading of `data/runs/` by `stamp`, failure-stage histograms, explicit promotion into eval suites.
- **Scale / external observation tools:** gated external observations (sensors, weather, etc.) rendered beside corpus spans; observation ≠ documentary rule.
- **Greek HTR / patristic pack (future sibling under `aleo/`):** registers script-trained Greek HTR (e.g. kraken), polytonic normalizer, Greek confusion table, and rights-clear IIIF/TEI adapters into Mill's plugin seams. Independent of Mill's English form handwriting. Open datasets when ready:
  - Print OCR GT: [Patrologia Graeca GT v2](https://zenodo.org/records/20008699) (CC BY 4.0) · [calfa-co/Patrologia-Graeca](https://github.com/calfa-co/Patrologia-Graeca)
  - Print/edition grain: [PG OCRized](https://zenodo.org/records/15780625) · [PTA data](https://pta.bbaw.de/en/project/data)
  - Manuscript HTR GT: [PTA/GreekHTR](https://github.com/PatristicTextArchive/GreekHTR) · [Palatine Anthology GT](https://htr-united.github.io/share.html?id=548220461) · [NOMIKOS](https://huggingface.co/datasets/nomikos-project/greek-manuscript-htr) · [Vat. gr. 2228 / Phil. gr. 130](https://zenodo.org/records/19425687) + own line transcripts (check image rights separately; Pinakes is catalog-only; TLG is licensed).

## Build order

1. **Baseline replay** — (done) LLM-free replay of `evals/questions.jsonl`: 16/21 pass on 2026-12-19. Scorecard `data/runs/20261219-baseline-scorecard.json`; record `data/runs/BASELINE.md`. Misses stay frozen for later comparison.
2. **Storage, scale & ingest hygiene** — (done) `SpanStore` + `LanceStore`, file manifest, batched embed/upsert, hygiene, Layer-1 needles table. Nested metadata / structure sidecars still with Step 4.
3. **Needles & HITL review** — (done) Layer-1 + Layer-2 discovery, `needles.discovered.yaml` / `config/needles.yaml`, `aleo-mill needles discover|apply`, query-time phrase/override matcher.
4. **Provenance & structure** — (done) `grain/readers/` modules + `DocumentReader` interface; sequential PDF bakeoff, human review, sidecars, headings, structure-aware chunking, `resolve(..., expand=True)`, on-demand `bbox`. Step 4 replay on 2026-12-23: 15/21. Scorecard `data/runs/20261223-step4-scorecard.json`. Misses stay informational. Detail below.
5. **OCR-aware flour** — Tesseract TSV boxes/quality, `alts`, confusion-table fuzzy lookup, `quality.tier` gating, and the optional **handwriting reader seam** (`role="supplement"` + `form_field`/`field_state` contract; actual handwriting module added later). Detail below.
6. **Later** — multi-root corpus sites (one Mill box, many network folders); `pageindex` retrieval backend; sibling packs (Sieve, Binder, Proof, Greek HTR, archive/email/XLSX readers as real grain demands them).

If a query finds the right page but drops a governing condition, fix chunking / context expansion / hygiene before adding new backends or downstream apps. Every new Mill stage extends the `Run` / index `stamp` so Proof can compare runs cleanly.

## Step 4 — Provenance & structure

`grain/readers/` is a plugin package (same modular idea as `grain/packs/` and `grain/needles/`): builtin extractors plus optional PDF modules behind `DocumentReader`. Structured files chunk on heading / item / table boundaries; thin files still use page-local `pack_blocks` windows. `resolve` returns the matched chunk. Step 4 keeps layout through ingest and bakeoff-picks which PDF modules to ship as defaults.

### Reader modules (plugin seam)

```
grain/readers/
  base.py           # DocumentReader protocol + MillDocument / MillItem (canonical)
  __init__.py       # register_reader, get_reader, list_readers, read_document
  builtin/          # always-on light modules (no optional heavy deps)
    pypdf.py        # legacy PDF + Tesseract (until baseline proves out)
    epub.py, docx.py, pptx.py, html.py, text.py, csv.py, image.py
  docling.py        # optional
  marker.py         # optional
  mineru.py         # optional
  unstructured.py   # optional
  pymupdf4llm.py    # optional (traditional PDF baseline)
```

**Interface (digester-facing only):**

| Member | Role |
|---|---|
| `id: str` | Stable name stamped on manifest / index (`docling`, `marker`, …) |
| `extensions: frozenset[str]` | What this module claims (e.g. `{".pdf"}`) |
| `available() -> bool` | False if optional dep / models missing — never crash the registry |
| `read(path) -> MillDocument` | Vendor parse → **Mill** items/pages/boxes only |

`ingest` / compare / CLI call `read_document(path, readers=…)` or `get_reader(id).read(path)`. They do not import vendor SDKs. Missing optional modules report `unavailable`; other modules keep working.

**Config — all enabled by default; disable when redundant:**

| Mode | Config shape | Behavior |
|---|---|---|
| Default PDF ingest | all registered PDF modules that are installed **and** enabled | Run each **sequentially**; shadow sidecars; diff → LLM shortlist → human pick what gets indexed |
| Disable redundant | `READERS_DISABLE=marker,unstructured` (or `READERS=.pdf:docling,mineru,pymupdf4llm`) | Dropped from the sequential pass; module stays installed for later re-enable |
| Thrift / single-reader | `READERS=.pdf:docling` + `PDF_READER_FALLBACK=pymupdf4llm` | One primary; light fallback on per-file failure |
| Corpus split | per-corpus or per-glob overrides later | e.g. all readers, or MinerU-only for `**/scans/**` — same interface |
| Missing dep | module `available()` is False | Skipped with an explicit unavailable note; not the same as disabled |

Stamp enabled reader id(s) on the index and each file’s manifest. Multi-reader ingest does **not** multi-index Lance by default: peers write shadow Mill sidecars; the chosen (or human-preferred) flour is what gets embedded. Readers run **one after another** so GPU/RAM stay single-pipeline; no parallel reader processes.

**Selection pipeline (compare mode):**

1. **Sequential parse** — for each file, run each **enabled** reader to completion (or timeout/fail), then the next. Persist Mill shadow sidecars per `reader_id`. Disabled and unavailable readers are skipped and recorded.
2. **Diff flag** — programmatic compare at **page** and **file** grain. Flag when readers disagree (empty vs non-empty page, large char-count delta, heading/table/figure count delta, item-role mismatch, hard error/timeout). Agreement with only noise-level deltas stays unflagged.
3. **Local LLM shortlist** — opt-in (`MILL_LLM_STAGES` includes a reader-select stage, or a dedicated flag). Local chat only; corpus bytes stay on-box. For each flagged page/file, LLM sees Mill text samples (not vendor objects) and returns structured JSON: chosen `reader_id`, confidence, reason codes. Never silent auto-promote into the live index.
4. **Human verification + tagging** — final authority, same HITL pattern as needles. Reviewer confirms or overrides LLM picks and tags bad ingests (`ok` | `prefer:<reader>` | `bad_ocr` | `needs_rescan` | `layout_fail` | `skip_index` | …) in a curated file (`config/readers.review.yaml` or corpus override) that re-runs never clobber. Workbench/CLI surfaces the queue; untagged diffs stay pending.

Default production ingest runs all enabled readers, then indexes the flour chosen by review (LLM suggestion is advisory). Per-file `prefer:` / `skip_index` from the review file win. If only one reader is enabled, ingest is that reader (+ optional fallback) with no diff queue.

**PDF modules in the bakeoff:**

| Module | Role | What we expect to learn |
|---|---|---|
| **docling** | Primary candidate | Structured items, tables, headings, boxes, OCR; MIT-friendly default if quality holds |
| **marker** | Strong alternative | Markdown / reading-order fidelity; model + weight license cost |
| **mineru** | Complex layout + OCR | Scans, dense tables, multi-column vs Docling on hard PDFs |
| **unstructured** | Semantic elements | Typed elements → Mill roles; hi_res vs fast |
| **pymupdf4llm** | Traditional baseline | Fast born-digital floor others must not fall under |
| **pypdf** (builtin) | Legacy until baseline lands | Current extract + Tesseract; then emergency-only or removed |

**License / ops gate (record in the compare report):** Docling MIT; Unstructured Apache-2.0; Marker code Apache-2.0 but model weights have a revenue-threshold RAIL; MinerU Apache-2.0-plus conditions; PyMuPDF4LLM AGPL-3.0 or Artifex commercial. A quality win Mill cannot ship does not become the production default. Local weights only; fail closed on missing models. Optional extras stay out of core required deps.

**Workbench GUI (Step 4):** every reader control that exists on CLI/config also lands in the GUI — no reader-only env editing by hand.

| Surface | What the GUI shows / does |
|---|---|
| Config → Readers | Every registered module: **active** (enabled + available), **disabled**, or **unavailable** (missing dep/models). Toggle enable/disable; writes `READERS` / `READERS_DISABLE` (same as `.env`). Builtin non-PDF readers listed separately; they stay on unless a later pack replaces them. |
| Ingest | Uses the GUI’s enabled set. Sequential pass; status line names the current file + reader id. Fallback / unavailable recorded, never silent. |
| Compare / diffs | Run compare from the GUI; open the diff report; side-by-side Mill samples for flagged pages/files. |
| LLM shortlist | Opt-in control; show suggestion or `pending_llm`. Does not write the live index. |
| Review queue | Flagged items, accept / override / tag; saves `readers.review.yaml` (re-runs never clobber). Pending count on status. |

**Out of Step 4:** `alts`, confusion table, `quality.tier`, English handwriting, `pageindex`, OCR-accuracy retune. Do not chase the Step 1 baseline misses here. LLM reader-select is **not** on the default query path; day-to-day `query` stays LLM-free unless `MILL_LLM_STAGES` already opted in for rewrite/assess.

Build order is 0 → 10. Interface + modules (+ GUI reader toggles) → sequential compare/diff → local LLM shortlist → human tags in GUI/CLI → sidecars and structure features → rebuild/replay.

### Phase 0 — Canonical structure + `DocumentReader` contract (done)
- Define `MillDocument` / `MillItem`: ordered items (`heading` / `paragraph` / `table` / `list` / `figure` / …), `headings` breadcrumb, optional page-local `prov` / `bbox`, `locator` + `locator_type`.
- Define `DocumentReader` protocol + `register_reader` / `get_reader` / `list_readers` in `grain/readers/`.
- Document one bbox origin. Modules convert into that origin; clients see Mill geometry only.
- Stamp `reader` and the single repo `INDEX_VERSION` (`mill.version`) on the index. One constant only — no parallel hygiene/normalizer/structure counters. Leave `INDEX_VERSION` unchanged until production; during development assume every code change requires `ingest --rebuild`.
- Flat / thin structure is allowed; invented structure is not.
- Move today’s `readers.py` call sites behind the package without changing flour yet (builtin modules can still emit thin page text wrapped as Mill items).

**Done when:** schema + protocol + registry tests exist; digester reads only through the interface; a file with no layout still produces today’s SpanRefs.

### Phase 1 — Reader modules (builtin + PDF candidates) (done)
- Split builtin format readers into `grain/readers/builtin/*` (including legacy `pypdf`).
- Add optional PDF modules behind the same interface, in this wire-up order:
  1. **pymupdf4llm** — traditional baseline
  2. **docling** — primary (`do_ocr=True`, local OCR; air-gap models)
  3. **unstructured** — local partition only (no cloud API)
  4. **marker** — local only (no hosted Datalab API)
  5. **mineru** — local pipeline for complex layout / OCR
- Each optional module: lazy-import vendor code inside `available()` / `read()`; if missing, `available() is False`.
- Digester resolves reader(s) from config for the file’s extension; on primary failure, try configured fallback once; record `reader` + `fallback_from` on the manifest. Do not skip the file.
- Workbench **Config → Readers:** list every registered module with state **active** / **disabled** / **unavailable**. Toggle enable/disable and save (writes the same keys as `.env`). Ingest/compare from the GUI honor that set. Unavailable rows stay visible and are not toggle-on until the dep is present.

**Done when:** digester can ingest via any installed module by config; default run uses every enabled PDF module sequentially; GUI and `READERS_DISABLE` (or an explicit allow-list) can drop a redundant module without uninstalling; Docling + baseline (or legacy pypdf) each produce Mill structure for a seed PDF; unavailable modules are listed in GUI + CLI, not fatal.

### Phase 2 — Sequential compare + diff flags (done)
- Default: all enabled PDF readers. `--readers` / `READERS_DISABLE` narrow the set. Runs **sequentially**: one reader fully done (or failed/timed out) before the next starts; one file at a time by default. No thread/process fan-out across readers — minimize peak GPU/RAM.
- Set `READER_TIMEOUT_S` in `.env` or GUI Config to cap each fresh ingest or compare read, including worker startup. Compare CLI `--timeout SEC` overrides it; `0` disables the deadline. Compare keeps the latest `*-reader-diff.jsonl` in `data/runs`. Rebuild drops bakeoff shadows before the next flour is written.
- Write Mill shadow sidecars under `data/processed/.../structure/<reader_id>/` (Mill JSON only).
- Emit a diff report (`data/runs/…-reader-diff.jsonl` or equivalent):
  - Compare **stripped words** (Markdown/HTML/table chrome removed), not raw formatting.
  - **File-level flags:** reader error/timeout, empty doc vs peers, preferred reader (`docling` first) disagreeing with the majority on stripped words, or token drop/inflate vs the median peer (e.g. repeated colspan cells). Heading/table markup differences alone do not flag.
  - **Page-level flags:** known hot pages (e.g. NIOSH-87 page 5), plus empty-vs-non-empty pages on files that already failed the file compare. File-level prefer covers word disagreement.
  - Files whose words agree record `file_agree` with the default prefer (`docling` when it succeeded). Human `prefer:` still wins.
- Unflagged pages/files = agreement within noise; only flagged rows enter the LLM/human queues. Default `compare-readers` reuses current shadows, re-reads only missing or stale files, and serves the latest matching report when nothing changed. `compare-readers --from-sidecars` reflags without re-running readers. `compare-readers --rebuild` forces a fresh read. `ingest --rebuild` still forces the bakeoff.
- Metrics kept for every reader × file even when unflagged: pages with text, chars, wall time, errors.
- GUI: start sequential compare/ingest with the current enabled set; progress shows file + reader id; open the diff list and side-by-side samples.

**Done when:** sequential compare completes on the seed PDFs without overlapping reader processes; CLI and GUI both surface the diff artifact for every flagged page and file with side-by-side Mill text samples.

### Phase 3 — Local LLM shortlist (opt-in) (done)
- For each flagged page/file, call the **local** chat endpoint with structured output only: `{reader_id, confidence, reason_codes[], notes}`. Inputs are Mill text excerpts + metric deltas, never vendor SDK objects.
- Off by default; enable explicitly for compare. Stamp the LLM model on the compare run. Fail closed if the local server is down — leave items `pending_llm`, do not invent picks.
- LLM suggestions write to a generated file (`data/processed/.../readers.suggested.yaml`) that humans can override; re-running compare may refresh suggestions but must not clobber human tags.

**Done when:** flagged diffs have LLM suggestions or an explicit `pending_llm` / error; GUI review rows show that suggestion; no live-index mutation from this stage alone.

### Phase 4 — Human verification + tagging (done)
- HITL queue on **CLI and Workbench**: show flagged pages/files, peer samples, LLM suggestion, accept / override / tag. GUI is the primary operator surface; CLI stays scriptable.
- Curated override file (`config/readers.review.yaml` or `<corpus>/readers.review.yaml`):
  - `prefer:` — force reader id for a source or page range
  - `tags:` — `ok` | `bad_ocr` | `needs_rescan` | `layout_fail` | `skip_index` | custom
  - `notes:` — free text for operators
- Re-running compare/discover never overwrites this file (same rule as `needles.yaml`).
- Manifest / status surfaces: pending review, human-tagged skip, prefer-reader overrides applied on next ingest.
- Documents that do not ingest correctly stay indexed only if a human allows; `skip_index` keeps them out of spans until fixed.

**Done when:** a human can clear the seed-corpus diff queue from the GUI (and CLI); enabled reader set, indexed flour, and any per-file prefers are set from verified tags, not from raw LLM output. Redundant modules can be disabled in the GUI without removing the plugin.

### Phase 5 — Structure sidecars (done)
- Persist the Mill structure for the **active** (or human-preferred) reader per source (`…/structure/<hash>.json` or a Lance sidecar table). Other formats write what the built-in reader emitted.
- `rebuild` recreates sidecars. `delete_source` / `status` drop them with the file.
- Store Mill JSON only. No vendor objects on disk in the processed tree. Manifest records `reader` (and `fallback_from` / review tag when used).

**Done when:** ingest writes a sidecar per successful source; rebuild recreates them; deleting a source removes them.

### Phase 6 — Heading breadcrumbs on spans (done)
- Attach `headings: list[str]` to stored spans and to the full Span from `resolve()`.
- Keep `SpanRef` thin (`id` / `source` / `path` / `page` / `score`).
- Nested Lance metadata carries headings. Thin-structure spans (baseline / failed structure) get `[]`.

**Done when:** `resolve(id)` returns headings when the active reader supplied them; query JSON stays SpanRef-shaped.

### Phase 7 — Structure-aware chunking (done)
- Split on heading / item / table boundaries first. Fall back to today’s char windows + overlap when a file has no usable structure (baseline-thin PDFs, scans with only page text, plain TXT).
- Do not split a governing condition off its clause when a heading or item boundary exists.
- Repeat table headers across split table chunks when the sidecar has them.
- `span_id`s will change → `--rebuild`.

**Done when:** a structured PDF yields heading- or item-bounded chunks; NIOSH scans and non-PDF files still ingest; window fallback still covers unstructured text.

### Phase 8 — `resolve(..., expand=True)` (done)
- From a hit, pull the enclosing section (neighbors under the same headings), bounded by a budget.
- Default `expand=False` so CLI / GUI / query stay unchanged unless asked.
- This is the “right page, dropped qualifier” fix. Expand is a no-op when `headings` are empty.
- CLI `resolve --expand` attaches `expanded_text` / `expanded_ids`. Query JSON stays SpanRef-shaped.

**Done when:** expand returns more than the hit chunk and stops at section / budget; default resolve is unchanged; thin-structure docs do not invent a section.

### Phase 9 — On-demand `bbox` (done)
- `resolve()` attaches page-local boxes from the sidecar when the active reader supplied `prov`.
- Baseline / thin adapters may leave `bbox` as `null`.
- Do not put boxes on every SpanRef, and do not embed bbox in the vector row unless lookup needs it.
- OCR TSV word boxes wait for Step 5.

**Done when:** resolve of a structure-rich span returns geometry a client can highlight when the reader had boxes; missing boxes are explicit `null`, not invented.

### Phase 10 — Rebuild + replay (done)
- `--rebuild` runs the sequential PDF reader bakeoff (shadows + diff report; no LLM), then indexes flour chosen by `readers.review.yaml` prefers (else default preference order) under the structure / chunker stamp. Incremental ingest reuses current bakeoff shadows when present, otherwise first-success, and prunes Lance versions so only the latest flour remains. Set the production `INDEX_VERSION` here if the shipped flour contract needs a bump.
- Replay `evals/questions.jsonl` and compare booklet-level scores to the 16/21 freeze in `data/runs/BASELINE.md`.
- Record the new scorecard beside the Step 1 baseline. Misses stay informational; do not retune.

**Done when:** new stamp is recorded; replay scorecard exists beside the Step 1 baseline.

Recorded 2026-12-23: index stamp `index_version=1`, MiniLM, 12,429 chunks, 40/40 files, review prefers applied. Replay **15/21**. Scorecard `data/runs/20261223-step4-scorecard.json`. Baseline was 16/21. Gained `elec-1` and `confined-1`. Lost `ppe-1`, `fall-2`, and `refuse-2`. Still failing: `fall-1`, `excav-1`, `refuse-1`. `INDEX_VERSION` stayed `1`.

## Step 5 — OCR-aware flour

Upgrade scanned and noisy-document flour (`bbox`, `alts`, `quality`, confusion-table lookup) while keeping the **handwriting engine out of Step 5** as an optional `DocumentReader` module that can be added later without changing `ingest`, `store`, `compare`, or `resolve`.

### Handwriting as an optional reader module (seam, not engine yet)

Single-winner PDF selection works for purely handwritten pages, but fails on **printed forms with handwritten fill-ins** (a print reader mangles handwriting; a handwriting reader loses printed layout/tables). To avoid a rewrite when a handwriting module lands later:

- **Reader roles (`primary` vs `supplement`):**
  - `primary` (current behavior): readers compete in preference/bakeoff order to produce the base `MillDocument`.
  - `supplement`: excluded from primary PDF word-diff compare by default; when installed and enabled, runs sequentially *after* the primary reader on matching files/pages (images, scanned PDFs, or pages with embedded images) and merges its items (`kind="form_field"`, `bbox`, `quality`, `alts`, `field_state="filled"|"blank"|"unreadable"`) into the same `MillDocument`.
  - For purely handwritten documents, a human can still pick a handwriting reader directly via `prefer: <reader_id>` in `readers.review.yaml`.
- **Registry, config, and GUI grouping:** stop splitting readers solely by `extensions == {".pdf"}` (`grain/readers/__init__.py` and `src/app/gui.py`), since a handwriting reader will claim both `.pdf` and image extensions. Group by reader metadata (`builtin`, `optional PDF`, `supplement / OCR`) so `READERS` / `READERS_DISABLE` and the GUI Readers panel toggle it cleanly and show `unavailable` when its dep/model is not installed.
- **Sequential & stamped:** unload the primary reader before running any supplement reader, enforce `READER_TIMEOUT_S`, and stamp both `reader` and active supplement reader(s) on the manifest, sidecar, and index stamp.

**Out of Step 5:** installing or running any handwriting model/dependency (TrOCR, PaddleOCR, etc.), and form template alignment/field mapping (Binder).

Build order is 0 → 5.

### Phase 0 — OCR-aware flour schema & reader role seam
- Extend `MillItem` and `grain/readers/codec.py` with optional, backward-compatible fields:
  - `alts: tuple[MillAlt, ...] = ()` (`text`, `engine`, `score`)
  - `quality: MillQuality | None = None` (`tier`: `native | multi_pass | first_pass | low | unreadable`, `confidence`, `engines`)
  - `field_state: str | None = None` (`filled | blank | unreadable`)
  - Add `"form_field"` to `ITEM_KINDS`.
- Add reader metadata (`role: "primary" | "supplement"`, `optional` / group) on `DocumentReader` and update registry, config, GUI Readers panel grouping, and `compare.py` so supplement readers stay out of primary PDF word-diff compare and merge sequentially after the primary reader during ingest.
- Keep `SpanRef` unchanged; expose `quality`, `alts`, and `field_state` on full `Span` via `resolve()`.

**Done when:** existing sidecars and tests load unchanged; codec round-trips `alts`, `quality`, and `field_state`; a stub `supplement` reader flows cleanly through registry, GUI grouping, ingest merge, sidecar, and `resolve()`.

### Phase 1 — Builtin OCR upgrade (Tesseract TSV, language, rotation, quality)
- Upgrade `grain/readers/builtin/ocr.py` (used by `pypdf` fallback and `image`):
  - Make Tesseract language configurable (`OCR_LANG`, default `eng`) and stamp it on the index.
  - Parse Tesseract TSV output for line/word `bbox` (converted to Mill top-left `pt` origin) and confidence scores instead of plain stdout.
  - Run OSD/deskew on rotated scans before OCR; never silently drop pages that fail OCR.
  - Emit honest `quality` per item/page (`native`, `first_pass`, `low`, or an explicit `unreadable` item when OCR yields nothing/garbage on an image page).
- When a PDF page has both a native text layer and OCR text, keep the stronger reading as canonical `text` and preserve the other in `alts`.
- Wire `grain/bbox.py` so `resolve()` returns OCR line/word boxes from the active sidecar the same way it returns Docling `prov` boxes.

**Done when:** a scanned or rotated test PDF/image produces Mill items with top-left `bbox`, confidence-backed `quality.tier`, and explicit `unreadable` signaling; `resolve()` returns highlight geometry without inventing boxes.

### Phase 2 — Multi-hypothesis `alts` in storage, FTS, and needles
- Persist span `quality` (`tier`, `confidence`, `engines`) on `LanceStore` spans (migrating legacy tables with default columns like `role`/`headings`) and store `alts` on the active sidecar (plus indexed search text / `needles`).
- Populate `alts` from mixed native + OCR reads and (when enabled) disagreeing bakeoff peer reads without altering canonical `text` or `span_id`.
- Feed `alts` into Layer-1 needle extraction using the existing `Needle(is_alt=True, confidence=...)` columns in `grain/needles/model.py`, and include `alts` text in lexical/FTS recall while keeping canonical `text` for display and `span_id`.
- Exclude `low` and `unreadable` spans from Layer-2 corpus-profiled needle discovery so OCR typos do not pollute `needles.discovered.yaml`.

**Done when:** a scan whose primary OCR corrupts a code/term but whose `alt` has the right string retrieves via needle and lexical search, while `span_id` and displayed text remain canonical.

### Phase 3 — Confusion-table fuzzy lookup (plugin hook)
- Add a confusion-table hook on `grain/packs/` (`LanguagePack` / `ActiveHygiene`) with a small built-in English/Latin print-OCR default (`O↔0`, `I/l↔1`, `S↔5`, `B↔8`, `rn↔m`) and a clear seam for script-specific packs later.
- In `grain/retrieve.py`, run bounded, weighted confusion variants after exact `needle_search` (cap variant fan-out; never unweighted edit-distance soup).
- Rank exact needle hits above `is_alt` hits, and `is_alt` hits above confusion-table hits.
- Record hit match kind (`exact` | `alt` | `confusion`) in the `Run` retrieval trace so `aleo-mill-audit` can inspect it.

**Done when:** querying `1910.147` finds a scan indexed as `19l0.147` (or `P-104B` vs `P-1O4B`) without embeddings, and exact hits always outrank confusion hits.

### Phase 4 — Quality gating, ranking, and honest exhaust
- Down-rank `low` OCR quality hits in filtering/scoring (`mill/evidence.py`), and keep `unreadable` items from returning as grounded evidence (fail closed when only `unreadable` OCR exists).
- Surface `low` / `unreadable` page counts in `FileManifest`, `aleo-mill status`, and the GUI so operators know which files need rescanning.
- Stamp `ocr_lang`, active OCR/supplement engines, and hit `quality.tier` summary onto `Run` records in `mill/pipeline.py` so `aleo-mill-audit` can flag low-quality or unreadable retrievals offline.

**Done when:** native text outranks `low` OCR at equal similarity; an unreadable-only page surfaces in `status` and fails closed on query; `Run` exhaust records quality tiers.

### Phase 5 — Handwriting reader contract & Step 5 verification
- Document the optional handwriting reader contract (and optional placeholder registration if desired) so a later English form-handwriting module only implements `DocumentReader` (`role="supplement"`, `available()`, `read()` emitting `form_field` items with `bbox`, `alts`, `quality`, and `field_state`).
- Add contract tests with a fake handwriting reader verifying:
  - `available() == False` surfaces cleanly as `unavailable` in CLI/GUI without breaking ingest.
  - `filled` vs `blank` vs `unreadable` items survive ingest → sidecar → `resolve()`, keeping intentionally blank fields distinct from unreadable failures.
  - Enabling a `supplement` reader does not disrupt `compare-readers` primary PDF diffs and honors sequential unload + `READER_TIMEOUT_S`.
- Verify on scanned fixtures (including NIOSH scans) and replay `evals/questions.jsonl` to confirm no regressions on born-digital docs. Decide whether to bump `INDEX_VERSION` once the Step 5 schema settles.

**Done when:** all Step 5 tests pass with zero handwriting dependencies installed, and adding a real handwriting module later requires one reader file and no core `ingest`/`store`/`compare`/`resolve` rewrites.

## Later — Multi-root corpus sites

Today Mill takes one `RAW_DOCS_DIR`. A single parent with mounted subfolders already works. When grain lives across many network shares/call sites and one digester box can see them all:

- Config: `RAW_DOCS_DIRS` (list) or a site map (`plant-a: /mnt/…`, `qa: /mnt/…`) instead of a single root.
- Digester walks each root **sequentially** (same hardware budget as sequential readers). Stamp `site` (or root id) on manifest / spans; query may filter by site or search all.
- Path guards allowlist every configured root; symlink escape outside those roots still fails closed.
- Per-site failures (missing mount, stale NFS, permission) mark that site `unavailable` and continue — do not abort the whole ingest.
- Content-hash `duplicate_of` still collapses the same bytes seen on two shares.
- Not multi-Mill federation and not a job broker: one box, many folders. Federated query across separate Mill instances stays a Millstone/later concern.

Do this after the `grain/readers/` seam is stable; it is independent of which PDF module wins the bakeoff.
