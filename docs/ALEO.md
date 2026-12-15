# Aleo — product map (Mill repo)

This repository is **Aleo Mill**: the local corpus digester. **Aleo** is the private local AI family (brand + parent folder). There is no org yet.

Canonical idea note: `~/Documents/Obsidian Vault/Ideas/Aleo — Private Local AI.md`

## Positioning

Point Mill at a directory of grain. It ingests, indexes, and keeps flour on-box. Chat is one client. Later Aleo tools call the same Mill surface in the background — they do not re-ingest.

```
raw grain (read-only)
        │
        ▼
   [optional] Aleo Sieve → cleaned staging dir
        │
        ▼
   Aleo Mill  (ingest / index / retrieve / ask)
        │
        ▼
   flour: Spans + Answer + data/runs/*.jsonl
        │
        ├── chat GUI / CLI
        ├── Aleo Binder
        └── Aleo Proof
```

Safety procedures under `data/raw/` are the first proof grain, not the product boundary. Mill accepts any local `RAW_DOCS_DIR` + named collection.

## Layout

Sibling repos under `~/Projects/ai-projects/aleo/` — **not a monorepo**.

| Layer | Path | Git |
|---|---|---|
| Family folder | `~/Projects/ai-projects/aleo/` | not a git root |
| This product | `~/Projects/ai-projects/aleo/mill/` | this repo |
| Later | `aleo/sieve/`, `aleo/binder/`, `aleo/proof/`, `aleo/patristic/` (or similar), … | separate repos when started |

Extract **Millstone** (shared runtime/client) only when two tools need weekly lockstep shared types, or a third repo would copy the same plumbing.

## Mill contract (background + chat)

| Operation | Role |
|---|---|
| `status` | Corpus coverage vs index |
| `ingest(paths, rebuild)` | Chunk + embed + persist |
| `retrieve(question, k)` | Spans only, no LLM |
| `ask(question)` | Evidence-first graph → cited answer or refuse |

**Flour shapes:** `Span` (id, source, page, text, score; optional `bbox`, `alts`, `quality` after OCR-aware Slice C); `Answer` (question, text, outcome in `ready|partial|refuse|clarify`, citations, contexts); append-only exhaust under `data/runs/YYYYMMDD.jsonl` stamped with `retrieval_backend`, `embedding_model`, `llm_model`.

**Execution stages**

1. **Now:** Python package + CLI (`aleo-mill doctor|status|ingest|retrieve|ask [--json]`) for cron, timers, or subprocess callers.
2. **Later:** local-only daemon on `127.0.0.1` or a Unix socket (never `0.0.0.0`) when two+ tools need warm index/model state concurrently.

Background callers get the same refuse and citation rules as chat. Mill never invents procedures or site rules.

## Disk boundaries

- **Raw grain (`RAW_DOCS_DIR`):** read-only to Mill and Sieve. Never mutate in place.
- **Sieve output:** separate cleaned directory + cull/redaction manifest. Mill points at the cleaned dir when Sieve is used.
- **Mill state:** `data/processed/chroma/` and `data/processed/pageindex/` (separate stores; one active per process via `RETRIEVAL_BACKEND`; stamp + rebuild on mismatch) + `data/runs/` (gitignored; no API keys or full settings dumps).
- **Binder workspace:** templates, uploads, field maps, generated outputs — outside Mill’s reference index so drafts cannot self-validate.

## Product names (milling / baking)

| Product | Job |
|---|---|
| **Mill** | Digester + local query surface |
| **Sieve** | PII / retention / egress cull → cleaned staging |
| **Binder** | Forms → structured fill + row review via Mill spans |
| **Proof** | Grade exhaust; promote failures into evals offline |
| **Starter** | Shift notes + logs → searchable handoff |
| **Tin** | Permit / LOTO packet assembly from site docs |
| **Scale** | Sensor/export numbers next to defining procedure |
| **Formula** | Internal RFCs / ADRs → cited Q&A |
| **Score** | SOP pack diff with page-level citations |
| **Millstone** | Shared local runtime (models, stamps, air-gap) |
| **Bakelog** | Audit: who asked what, which spans |

## Mapping [PLAN.md](PLAN.md) slices

| PLAN content | Product |
|---|---|
| Measurement loop / exhaust | Mill hooks → **Proof** |
| Slice A — cited Q&A, bounded second search, budget | **Mill** core |
| Slice C — OCR alts, OCR-aware fuzzy, page boxes, quality flags, **English form handwriting** | **Mill** core (generic flour; required for JSA uploads) |
| Plugin seams — reader, OCR/HTR, embedder, vector store, lexical/fuzzy, needles, rerank | **Mill** core (defaults in-tree; packs register) |
| Slice B — JSA outline / procedure Q&A | **Mill** (first grain) |
| Site JSA templates + review (was plan Slice C) | **Binder** (consumes Mill) |
| Gated weather (was plan Slice D) | Optional external tool; observation ≠ rule (pattern for **Scale**) |
| Greek HTR / patristic pack (future) | Sibling under `aleo/` — registers HTR/normalizer plugins; not Mill core |

## Roadmap

### Phase 1 — Mill (this repo)

Finish Slice A (exhaust + Retriever stamp; `embeddings` default, `pageindex` later). Wire CLI for headless use. Ship Slice C (OCR alternatives, OCR-aware fuzzy, page boxes, honest quality flags, **English form-handwriting OCR/HTR**) and expose plugin seams for reader / OCR-HTR / embedder / vector store / lexical / needles / rerank (built-in defaults; external packs register). Finish Slice B on the safety corpus. GUI remains the first interactive client over the same `ask()` contract.

**Done when:** point at a corpus; chat or headless `ask` returns cited answers or a clean refuse; every turn writes a stamped run record; scanned grain (including filled English forms) can be retrieved via alts/boxes/quality/handwriting without a domain plugin; a stage can be swapped without forking Mill.

### Phase 2 — Sieve (`aleo/sieve`)

Local policy (PII, retention, blocklist); dry-run then apply to staging + manifest. Guard: no in-place raw mutation; OCR or flag unscanned pages; no cloud DLP.

### Phase 3 — Binder (`aleo/binder`)

Templates/drafts → field map, filled copy, or review findings. Guard: uploads excluded from reference index; no silent row shifts; no compliance sign-off.

### Phase 4 — Proof (`aleo/proof`)

Score runs by backend/model stamp; explicit offline promotion into `evals/`. Starts as Mill-side scorer; splits when Binder needs the same loop.

### Later

Starter → Tin → Scale → Formula → Score; then Millstone / Bakelog when a second tool would otherwise duplicate runtime or audit.

**English form handwriting (current Mill stack):** part of Slice C / OCR-HTR defaults — local engine for filled JSA and site-form scans (blanks + print), with boxes and blank-vs-unreadable quality. Required for Binder upload analysis; not deferred.

**Greek HTR / patristic (future sibling):** after Mill plugin seams + Slice C — a pack that trains/runs Greek manuscript (or print) HTR, normalizes polytonic text, supplies a Greek confusion table, and optionally a facsimile viewer. Registers into Mill’s OCR/HTR slots; Mill stays language-agnostic. Independent of Binder/JSA English handwriting. No public MiDRASH twin for Greek MSS yet.

Open resources (detail + table in [PLAN.md](PLAN.md) Greek handoff):

- **Train print OCR:** Patrologia Graeca OCR GT — [Zenodo](https://zenodo.org/records/20008699) (CC BY 4.0), [GitHub](https://github.com/calfa-co/Patrologia-Graeca).
- **Mill grain (print / editions):** PG OCRized texts — [Zenodo](https://zenodo.org/records/15780625), [gregoriproject.com](https://gregoriproject.com); PTA XML — [pta.bbaw.de](https://pta.bbaw.de/en/project/data).
- **Train manuscript HTR:** [PTA/GreekHTR](https://github.com/PatristicTextArchive/GreekHTR); Palatine Anthology GT ([HTR-United](https://htr-united.github.io/share.html?id=548220461), [Zenodo model](https://zenodo.org/records/10932742)); [NOMIKOS](https://huggingface.co/datasets/nomikos-project/greek-manuscript-htr); [Vat.gr / Phil.gr GT](https://zenodo.org/records/19425687). Prefer + own line transcripts. Check IIIF/image rights separately from annotation licenses.
- **Not training corpora:** Pinakes (catalog); TLG (licensed).

## Sticky constraints

1. Chat and embeddings stay local (gated external tools never receive the corpus).
2. Answer only from retrieved evidence; refuse when unsupported.
3. Citations point at file + page (or form field).
4. One active retrieval backend per process; stamp the index; rebuild on mismatch.
5. Brand test: tool under constraints, not innovation theater.

## Package / CLI

| Item | Value |
|---|---|
| Folder | `~/Projects/ai-projects/aleo/mill` |
| Packages | `grain`, `mill`, `app` |
| Console script | `aleo-mill` |
