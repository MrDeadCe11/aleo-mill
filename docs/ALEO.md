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
| Later | `aleo/sieve/`, `aleo/binder/`, `aleo/proof/`, … | separate repos when started |

Extract **Millstone** (shared runtime/client) only when two tools need weekly lockstep shared types, or a third repo would copy the same plumbing.

## Mill contract (background + chat)

| Operation | Role |
|---|---|
| `status` | Corpus coverage vs index |
| `ingest(paths, rebuild)` | Chunk + embed + persist |
| `retrieve(question, k)` | Spans only, no LLM |
| `ask(question)` | Evidence-first graph → cited answer or refuse |

**Flour shapes:** `Span` (id, source, page, text, score); `Answer` (question, text, outcome in `ready|partial|refuse|clarify`, citations, contexts); append-only exhaust under `data/runs/YYYYMMDD.jsonl` stamped with `retrieval_backend`, `embedding_model`, `llm_model`.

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
| Slice B — JSA outline / procedure Q&A | **Mill** (first grain) |
| Slice C — site JSA templates + review | **Binder** (consumes Mill) |
| Slice D — gated weather | Optional external tool; observation ≠ rule (pattern for **Scale**) |

## Roadmap

### Phase 1 — Mill (this repo)

Finish Slice A (exhaust + Retriever stamp; `embeddings` default, `pageindex` later). Wire CLI for headless use. Finish Slice B on the safety corpus. GUI remains the first interactive client over the same `ask()` contract.

**Done when:** point at a corpus; chat or headless `ask` returns cited answers or a clean refuse; every turn writes a stamped run record.

### Phase 2 — Sieve (`aleo/sieve`)

Local policy (PII, retention, blocklist); dry-run then apply to staging + manifest. Guard: no in-place raw mutation; OCR or flag unscanned pages; no cloud DLP.

### Phase 3 — Binder (`aleo/binder`)

Templates/drafts → field map, filled copy, or review findings. Guard: uploads excluded from reference index; no silent row shifts; no compliance sign-off.

### Phase 4 — Proof (`aleo/proof`)

Score runs by backend/model stamp; explicit offline promotion into `evals/`. Starts as Mill-side scorer; splits when Binder needs the same loop.

### Later

Starter → Tin → Scale → Formula → Score; then Millstone / Bakelog when a second tool would otherwise duplicate runtime or audit.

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
