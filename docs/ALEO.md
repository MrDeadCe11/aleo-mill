# Aleo — product map (Mill repo)

This repository is **Aleo Mill**: the local corpus digester. **Aleo** is the private local AI family (brand + parent folder). There is no org yet.

Canonical idea note: `~/Documents/Obsidian Vault/Ideas/Aleo — Private Local AI.md`

## Positioning

Point Mill at any local directory of grain. It ingests, indexes, and returns durable, verifiable flour on-box — **with zero chat LLM by default**. Downstream Aleo tools (chat clients, Binder, Proof, Tin, …) call Mill's query surface in the background; they do not re-ingest.

```
raw grain (read-only)
        │
        ▼
   [optional] Aleo Sieve → cleaned staging dir
        │
        ▼
   Aleo Mill  (status / ingest / retrieve / query / resolve)
        │
        ▼
   flour: SpanRefs + Spans + data/runs/*.jsonl
        │
        ├── CLI / Workbench GUI / chat clients
        ├── Aleo Binder
        └── Aleo Proof
```

Public safety PDFs under `data/raw/` are only a convenient seed test corpus, not the product boundary. Mill is a generalized document digester for any local `RAW_DOCS_DIR`.

## Layout

Sibling repos under `~/Projects/ai-projects/aleo/` — **not a monorepo**.

| Layer | Path | Git |
|---|---|---|
| Family folder | `~/Projects/ai-projects/aleo/` | not a git root |
| This product | `~/Projects/ai-projects/aleo/mill/` | this repo |
| Later siblings | `aleo/sieve/`, `aleo/binder/`, `aleo/proof/`, domain packs (e.g. `aleo/patristic/`), … | separate repos when started |

Extract **Millstone** (shared runtime/client) only when two tools need weekly lockstep shared types, or a third repo would copy the same plumbing.

## Mill contract

| Operation | Role |
|---|---|
| `status` | Corpus coverage + manifest health vs index |
| `ingest(paths, rebuild)` | Read → hygiene → chunk → embed → persist |
| `retrieve(query, k)` | Raw hybrid candidates (vector + FTS + needles), no LLM |
| `query(text, …)` | Retrieve → filter → local rerank (+ opt-in LLM stages) → `QueryResult` + stamped `Run` |
| `resolve(ids, …)` | Fetch full `Span` text, provenance, and (when available) `bbox` / expanded section context |

**Execution stages**
1. **Now:** Python packages (`grain`, `mill`, `app`) + CLI (`aleo-mill doctor|status|ingest|retrieve|query|resolve|config|gui`) for headless callers, cron, or subprocesses. `aleo-mill-audit` inspects saved run exhaust and scorecards without opening the index or running an LLM.
2. **Later:** local-only daemon on `127.0.0.1` or a Unix socket (never `0.0.0.0`) when multiple tools need warm models concurrently.

Full flour schemas, plugin seams, storage upgrade, and OCR-aware plans live in [PLAN.md](PLAN.md).

## Disk boundaries

- **Raw grain (`RAW_DOCS_DIR`):** read-only to Mill and Sieve. Never mutate in place.
- **Sieve output:** separate cleaned directory + cull/redaction manifest. Mill points at the cleaned dir when Sieve is used.
- **Mill state:** `data/processed/<store>/` (e.g. `lance/`, `pageindex/` — separate stores per backend; stamp + rebuild on mismatch) + `data/runs/` (gitignored; no API keys or full settings dumps).
- **Chat state:** local turn history, feedback, and audit reports live outside Mill's reference corpus. Join chat turns and findings to Mill exhaust by run ID; don't rewrite the raw exhaust.
- **Binder workspace:** templates, uploads, field maps, generated outputs — outside Mill's reference index so drafts cannot self-validate.

## Product names (milling / baking)

| Product | Job |
|---|---|
| **Mill** | Generalized local corpus digester + LLM-free query/resolve surface |
| **Local chat** (name TBD) | Local cited answers, turn feedback, and background audits of retrieval vs. answer behavior |
| **Sieve** | PII / retention / egress cull → cleaned staging |
| **Binder** | Forms → structured fill + row review via Mill spans |
| **Proof** | Grade run exhaust by stamp; promote failures into evals offline |
| **Starter** | Shift notes + logs → searchable handoff |
| **Tin** | Permit / LOTO packet assembly from site docs |
| **Scale** | Local sensor/export observations beside defining procedures (observation ≠ rule) |
| **Formula** | Internal RFCs / ADRs → cited Q&A |
| **Score** | Document pack diff with page-level citations |
| **Millstone** | Shared local runtime (models, stamps, air-gap) |
| **Bakelog** | Audit: who asked what, which spans |

## Roadmap

### Phase 1 — Mill (this repo)

Complete baseline evals, scale storage (`SpanStore` → `LanceStore` with Tantivy FTS + file manifest + `needles` table with human-in-the-loop review), structured provenance (`grain/readers/` modules; sequential all-enabled readers, disable if redundant → diff → local LLM shortlist → human tag; sidecar, headings, `expand`), ingest hygiene, and OCR-aware flour (`alts`, confusion fuzzy, `bbox`, `quality`, English form handwriting). Detail: [PLAN.md](PLAN.md).

**Done when:** point Mill at any large, messy local corpus; headless `query`/`resolve` returns durable, verifiable spans (including scanned & filled-form docs) or fails closed cleanly; every query writes a stamped `Run`; any stage can be swapped per corpus without forking Mill.

### Phase 2 — Local chat (next Aleo product)

Run the chat model on-box. Consume Mill `query` and `resolve` results for evidence; record each turn's Mill run IDs, the span IDs actually cited, and explicit user feedback. Schedule `aleo-mill-audit` in the background or run it on demand, and surface findings in a review queue. Separate “Mill didn't return the evidence” from “chat had the evidence but didn't cite it.” An optional local answer review can add suggestions; reviewed labels and regressions go to Proof.

**Done when:** cited local answers link back to Mill spans, the chat can call the deterministic auditor as a subprocess and consume its JSON, and audits don't block the answer or change the index, retrieval settings, or eval labels. Auditor commands: [CORPUS.md](CORPUS.md#local-run-audit).

### Phase 3 — Sieve (`aleo/sieve`)

Local policy (PII, retention, blocklist); dry-run then apply to staging + manifest. Guard: no in-place raw mutation; OCR or flag unscanned pages; no cloud DLP.

### Phase 4 — Binder (`aleo/binder`)

Form templates & completed-form drafts → field map, filled copy, or row review via Mill spans (consuming Mill's English form handwriting + boxes). Guard: uploads excluded from reference index; no silent row shifts; no compliance sign-off.

### Phase 5 — Proof (`aleo/proof`)

Score `data/runs/` by backend/model stamp, consume reviewed audit findings, and explicitly promote verified cases into offline regression suites.

### Later

Starter → Tin → Scale → Formula → Score; domain plugin packs (e.g. Greek manuscript HTR / patristic pack registering into Mill's plugin seams); Millstone / Bakelog when multiple tools would otherwise duplicate runtime or audit.

## Sticky constraints

1. All indexing, retrieval, reranking, and optional LLM stages stay local (gated external tools never receive the corpus).
2. Return verifiable spans from indexed evidence; fail closed when evidence is missing or unreadable.
3. Citations resolve to source + locator (page/section/bbox).
4. One active store and retrieval backend per process; stamp the index and every `Run`; rebuild on mismatch.
5. Brand test: tool under constraints, not innovation theater.

## Package / CLI

| Item | Value |
|---|---|
| Folder | `~/Projects/ai-projects/aleo/mill` |
| Packages | `grain`, `mill`, `app` |
| Console script | `aleo-mill` |
