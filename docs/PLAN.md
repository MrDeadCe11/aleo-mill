# Build plan: Aleo Mill

This repo is **Aleo Mill** — point it at local grain, grind an index, answer with citations or refuse. Safety procedures under `data/raw/` are the first proof grain, not the product ceiling.

Family map, sibling repos, and later products (Sieve, Binder, Proof, …): [ALEO.md](ALEO.md). Workshop details: [IMPLEMENTATION.md](IMPLEMENTATION.md).

**This plan covers Mill only.** Scoring exhaust and promoting evals is **Proof**. Site form fill/review is **Binder**. Mill’s job for those apps is a stable query surface and append-only flour on disk.

## Scope

| In Mill | Not Mill |
|---|---|
| Ingest, index, `retrieve`, `ask` | Offline scorer / data-scientist agent (**Proof**) |
| Evidence-first graph + token budget | Promoting failures into `evals/` (**Proof**) |
| Append stamped run exhaust | Form templates, field maps, draft review (**Binder**) |
| CLI + GUI over the same contract | Shared runtime extraction (**Millstone**, later) |
| Seed `evals/questions.jsonl` as fixtures Mill can replay | Who-asked audit product (**Bakelog**, later) |

## Starting point

In place: settings, local OpenAI-compatible chat, cached local embeddings, PDF ingest with OCR fallback, Chroma vector + identifier retrieval, single-turn `ask()`, GUI chat.

Partial: LangGraph modules (`graph.py`, `evidence.py`, `budget.py`) and graph unit tests exist, but live `ask()` still does retrieve → one chat call. CLI stubs (`doctor`, `ingest`, `retrieve`, `ask`) are mostly unwired; `gui` works.

Keep the existing index. A graph change does not require re-ingestion. Today `TOP_K` limits vector candidates, not input tokens: exact identifier matches can add more.

## Flour shapes (inter-app contract)

Mill produces three shapes. Other Aleo apps consume them; they do not re-ingest.

| Shape | From | Consumers |
|---|---|---|
| **`Span`** | `retrieve` / graph hits | Binder, Tin, Proof |
| **`Answer`** | `ask` | GUI, CLI `--json`, any headless caller |
| **`Run`** | every completed turn → `data/runs/YYYYMMDD.jsonl` | Proof (later Bakelog) |

**`Span`:** `id`, `source`, `page`, `text`, `score` (plus whatever metadata already on the hit).

**`Answer`:** `question`, `text`, `outcome` in `ready|partial|refuse|clarify`, `citations`, `contexts` (spans used or considered).

**`Run` (exhaust):** one JSON object per turn. No API keys, no full settings dump. Chat/GUI only **append**; they never rewrite `evals/`.

```json
{
  "id": "uuid",
  "ts": "ISO-8601",
  "question": "...",
  "intent": "qa",
  "eval_id": null,
  "trace": ["search", "filter", "pack", "judge", "assess", "render"],
  "queries_run": ["..."],
  "retrievals": [{"query": "...", "hit_ids": ["..."], "distances": [0.2]}],
  "offered": ["E1", "E2"],
  "kept": ["E2"],
  "decision_path": [
    {"decision": "ready", "gap": "", "next_query": ""}
  ],
  "answer": "...",
  "citations": [{"source": "osha3120", "page": 4}],
  "outcome": "ready",
  "prompt_tokens": [1200],
  "completion_tokens": [80],
  "retrieval_count": 1,
  "stamp": {
    "retrieval_backend": "embeddings",
    "embedding_model": "...",
    "llm_model": "..."
  },
  "label": null
}
```

**`label` (optional overlay):** Mill leaves `null`. GUI thumbs or Proof may fill it later. Shape stays small so apps agree:

```json
{
  "verdict": "pass|fail|unset",
  "fail_stage": "retrieved|offered|selected|rendered|refuse|null",
  "source": "thumb|proof|auto",
  "notes": ""
}
```

Proof grades runs by `stamp`, proposes promotions into `evals/questions.jsonl`, and may write labels back onto run records. That loop improves the next Mill change; it does not retrain or auto-edit the digester.

## Retrieval backends

The graph always consumes candidate passages with stable IDs, text, source, and page. How candidates are found is a **backend**, not a chat-model setting.

| Mode | When | Cost | Failure mode |
|---|---|---|---|
| **`embeddings`** (default) | Day-to-day / thrift | One embed + ANN | Similarity ≠ applicability (filter/judge) |
| **`pageindex`** (later) | Rich setup / long manuals | LLM tree navigation | Weak chat models navigate poorly; scanned PDFs need OCR first |

Rules:

1. One active backend per process (`RETRIEVAL_BACKEND`). No silent fallback that mixes spaces.
2. Separate on-disk stores (`data/processed/chroma/…` vs `data/processed/pageindex/…`).
3. Local PageIndex only for v1 (same chat URL). Exact-token `$contains` stays beside either backend.
4. Same post-retrieve path: filter → pack → judge → assess → render. Stamp the backend on every `Run`.

Swapping MiniLM for another embedding model stays inside `embeddings` (`EMBEDDING_MODEL` + rebuild). PageIndex is a different strategy.

**Build order:** ship Slice A on `embeddings`. Add a `Retriever` interface + stamp when wiring exhaust. PageIndex only after a strong enough local chat model is the setup default—or treat PageIndex-on-small-models as experiment, not the thrift path.

## Mill slices

### A. Cited Q&A with a bounded second search

1. Point `ask()` at the graph (`run_turn`). Keep corpus status/ingest as direct paths, never model-selected tools. Preserve `on_status` for the GUI.
2. Wire `search → filter → pack → judge → assess` with a per-turn evidence store. `assess` exits: **ready** → render; **need evidence** → one focused local follow-up by default; **need user input** → clarify and retain the pending gap. Repeated query, no new evidence, invalid model output, or exhausted budget → partial or abstain.
3. Pack only whole, applicable excerpts (and their qualifiers). References identify **kept** evidence, not every retrieved candidate.
4. Count chat requests against the served model’s context window; reserve completion (including reasoning). If it won’t fit, use already validated excerpts or ask for a narrower question—don’t guess capacity from the model name.
5. Append a complete stamped `Run` on every terminal outcome (ready, refuse, partial, clarify, abort). Optional GUI thumb writes a `label` only; no scorer in this repo.
6. Wire CLI: `doctor`, `status`, `ingest`, `retrieve`, `ask` (with `--json` for `Answer` / spans). GUI stays the interactive client over the same façade.

**Done when:** one query succeeds on the first pass, another needs exactly one follow-up, and a third stops with a named gap. Exact-token matches cannot overflow the prompt. Every turn leaves a stamped run under `data/runs/`. Headless `ask` and GUI share behavior.

*Proof later:* replay seed evals, score runs, promote hard failures. Mill does not block Slice A on a scored batch or a promoted row.

### B. JSA outlines and procedure questions

Still Mill — first grain, same `ask` contract and run schema (extend `intent` / fields as needed).

1. Distinguish *“What is a JSA?”*, *“Draft a JSA for this task”*, and *“What is the procedure for this machine?”*. For drafting, search the underlying task before the form name.
2. Organize facts into task, hazards, and controls only when the corpus supports them. Render rules, limits, and steps from source spans—keep order, scope, conditions, exceptions. Never stitch general guidance into a purported site procedure. Missing fields are valid output.

**Done when:** blood cleanup yields supported hazards/controls without an invented method; a confined-space checklist keeps its governing condition; Site B / Bay 4 cases do not acquire invented site rules. A real citation to an inapplicable passage fails the test (caught when Proof labels `fail_stage`, or by manual review of runs).

### Out of Mill (handoffs)

- **Binder (was Slice C):** blank/filled JSA templates, field maps, row review. Consumes Mill `retrieve` / `ask` / spans. Uploads stay outside Mill’s reference index.
- **Optional weather / Scale pattern (was Slice D):** gated external observation beside corpus guidance; observation ≠ rule. Only add to Mill if you want a thin observation tool before Scale exists; otherwise leave it.

## What to build first

1. Wire `ask()` → graph.
2. Persist stamped `Run` exhaust (+ optional thumb `label`).
3. Finish CLI for headless callers.
4. Prove Slice A done-when on the existing index and seed questions (manual or simple replay calling `ask`—not a Proof product).
5. Then Slice B.

If the second search finds the right page but the prompt loses a qualifier, fix packing before Binder, PageIndex, or weather. Neither a larger model nor a longer tool loop fixes a misquoted rule.

Every new Mill intent should extend the run schema so Proof can grade it later. Prefer fixing failures found in real runs over inventing eval rows by hand—promotion itself stays in Proof.
