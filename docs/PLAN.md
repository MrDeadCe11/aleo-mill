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
| Pluggable stage interfaces + built-in defaults | Domain packs / Greek HTR / facsimile UIs (siblings) |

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

**`Span`:** `id`, `source`, `page`, `text`, `score` (plus whatever metadata already on the hit). OCR-aware flour (Slice C) extends this with optional `bbox`, `alts`, and `quality` — see below; consumers ignore unknown fields.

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

## Plugin architecture (language- and domain-agnostic core)

Mill core stays script-blind. Every heavy stage is a **replaceable plugin** with a built-in default; packs (English forms, Greek HTR, plant needles) register without forking Mill.

| Stage | Default (in-tree) | Plugin replaces |
|---|---|---|
| **Document reader** | `grain/readers.py` by extension | New formats / IIIF page fetchers |
| **OCR / HTR** | Tesseract print (`-l` configurable) + **English form-handwriting engine (current stack)** | Extra engines / alts; Greek manuscript HTR as future sibling pack |
| **Normalizer** | Light Unicode cleanup | Polytonic Greek, Hebrew niqqud strip, domain token folds |
| **Confusion / fuzzy table** | None → Slice C generic hook | Per-script OCR/HTR confusion weights |
| **Chunker** | Page/section chunk + overlap | Structure-aware (forms, TEI, manuscript lines) |
| **Embedder** | Local SentenceTransformer (`EMBEDDING_MODEL`) | Other local embedding backends |
| **Vector store** | Chroma | Alternate ANN stores (same stamp/rebuild rules) |
| **Lexical index** | In-memory BM25 | Alternate lexical backends |
| **Exact / needles** | Identifier `$contains` (+ later needle table) | Domain needle extractors (OSHA tags, shelfmarks, …) |
| **Reranker** | Local CrossEncoder | Alternate local rerankers |
| **Retrieval backend** | `embeddings` (later `pageindex`) | New backends behind the same post-retrieve path |

Rules:

1. **Stable flour contract** — plugins may add optional Span fields; they must not break `id` / `source` / `page` / `text` / `score` or the `status` / `ingest` / `retrieve` / `ask` / `resolve` surface.
2. **Stamp everything** — active reader, OCR/HTR engine(s), embedder, vector store, and retrieval backend appear on index + `Run`; mismatch → `--rebuild`.
3. **On-box only** — plugins run locally; no cloud OCR/embed path for corpus bytes.
4. **Discovery** — prefer explicit config / entry points (package or sibling path) over import magic; one active implementation per stage per process unless the stage is explicitly multi (e.g. OCR alts).
5. **Sibling packs** call Mill; they do not re-index. A “plugin” that only adds UI or corpus files is still a sibling repo.

Wire interfaces as Slice A/C land (start from existing `reader=` on ingest and `EMBEDDING_MODEL` / `RETRIEVAL_BACKEND`). Do not block Slice A on a full plugin loader.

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

### C. OCR-aware flour (generic ingest / retrieve)

Generic upgrades for any scanned or mixed corpus — plant manuals, **client-uploaded JSAs / filled forms**, papers; Greek patristics later via sibling. Domain UIs stay outside Mill; these fields, paths, and the **English form-handwriting** engine are current-stack Mill flour (Binder consumes the spans).

1. **OCR alternatives on the span.** Do not collapse a page/line to a single OCR string. Persist alt readings (engine / MLM / native text layer) on the span or as sibling needles so `$contains` / BM25 can hit any hypothesis. Canonical `text` remains the best or native reading for display and `span_id` hashing; alts are search-only unless a consumer asks for them.
2. **OCR-aware fuzzy on the lexical path.** Beside exact `$contains` and BM25, allow a small confusion table (common OCR/HTR substitutions, digit/letter swaps) with exact-first ranking. Not generic edit-distance soup; weighted confusions only. Embeddings stay the about-topic path.
3. **Page boxes as first-class flour.** Carry word- or line-level `bbox` (page-local rectangle, documented coordinate origin) through ingest into Span metadata so clients can highlight “this sentence on this scan,” not only cite file + page. Native PDF text positions when available; Tesseract TSV (or equivalent) for image-only pages.
4. **Honest corpus quality flags.** Stamp spans (and/or sources) with OCR confidence, engine(s), and a coarse quality tier (e.g. native text / multi-pass / first-pass / unknown). `retrieve` / `ask` may down-rank or refuse when evidence is only low-quality OCR; never invent from thin readings. Surface the stamp on `Run` / Span so Proof can grade OCR-related failures.
5. **English form handwriting (required in current stack).** Support scanned/photographed filled forms (JSAs, LOTO, checklists): printed template OCR **plus** a handwriting-capable English engine for filled blanks. Empty control ≠ OCR failed (distinct quality findings). Boxes + confidence are mandatory here so Binder can map cells. Pick/ship a local eng handwriting path as a Mill OCR/HTR default or first-class built-in plugin — not deferred to a future pack. Greek manuscript HTR remains a later sibling.

**Span extensions (optional fields; omit when absent):**

| Field | Role |
|---|---|
| `bbox` | `{x, y, w, h}` (or list of word boxes) on `page` |
| `alts` | `[{text, engine?, score?}, …]` search hypotheses |
| `quality` | `{tier, confidence?, engines?}` |

**Done when:** a scanned page with a wrong primary OCR but a correct alt is still retrieved by identifier/phrase; a known OCR confusion (e.g. `O`/`0`) hits without relying on embeddings; a Span returned to a client includes enough geometry to draw a highlight; a first-pass-only source can be refused or marked partial instead of answered as if native text; a filled English JSA/form scan yields handwriting spans with boxes/confidence that Binder can consume, with blank vs unreadable distinguished.

Build after Slice A (stable contract + exhaust). Independent of Slice B text Q&A; required before relying on Binder for uploaded completed forms. Do before any manuscript/patristic sibling.

### B. JSA outlines and procedure questions

Still Mill — first grain, same `ask` contract and run schema (extend `intent` / fields as needed).

1. Distinguish *“What is a JSA?”*, *“Draft a JSA for this task”*, and *“What is the procedure for this machine?”*. For drafting, search the underlying task before the form name.
2. Organize facts into task, hazards, and controls only when the corpus supports them. Render rules, limits, and steps from source spans—keep order, scope, conditions, exceptions. Never stitch general guidance into a purported site procedure. Missing fields are valid output.

**Done when:** blood cleanup yields supported hazards/controls without an invented method; a confined-space checklist keeps its governing condition; Site B / Bay 4 cases do not acquire invented site rules. A real citation to an inapplicable passage fails the test (caught when Proof labels `fail_stage`, or by manual review of runs).

### Out of Mill (handoffs)

- **Binder (was Slice C):** blank/filled JSA templates, field maps, row review. Consumes Mill `retrieve` / `ask` / spans (including English form-handwriting flour from Slice C). Uploads stay outside Mill’s reference index.
- **Optional weather / Scale pattern (was Slice D):** gated external observation beside corpus guidance; observation ≠ rule. Only add to Mill if you want a thin observation tool before Scale exists; otherwise leave it.
- **Greek HTR / patristic pack (future):** sibling under `aleo/` (name TBD, e.g. `patristic`). Script-trained Greek HTR (kraken or similar), polytonic normalizer, Greek confusion table, rights-clear corpus / IIIF adapters, facsimile viewer. Registers as Mill OCR/HTR + normalizer (+ optional reader) plugins; uses Slice C flour. Not Mill core; **not** a substitute for English form handwriting (that stays in current Mill stack for JSA uploads). No MiDRASH-scale public Greek MS search exists yet; use the open resources below for training / Mill grain (see also [ALEO.md](ALEO.md) Later).

  | Resource | Use | Notes / links |
  |---|---|---|
  | **PG OCR ground truth** (CC BY 4.0) | Train **print** polytonic OCR | [Zenodo v2](https://zenodo.org/records/20008699); [v1](https://zenodo.org/records/7296539); [calfa-co/Patrologia-Graeca](https://github.com/calfa-co/Patrologia-Graeca) |
  | **PG OCRized / tagged texts** (CC BY) | Mill grain (searchable print patristic); weak as GT | [Zenodo OCRized](https://zenodo.org/records/15780625); search UI [gregoriproject.com](https://gregoriproject.com); arXiv [2603.09470](https://arxiv.org/html/2603.09470v1) |
  | **PTA editions + metadata** | Mill grain without HTR; MS catalog links | [pta.bbaw.de data](https://pta.bbaw.de/en/project/data) |
  | **PTA / GreekHTR** | Train **manuscript** minuscule HTR (kraken/eScriptorium) | [PatristicTextArchive/GreekHTR](https://github.com/PatristicTextArchive/GreekHTR) — check per-library image rights |
  | **Palatine Anthology GT** | Manuscript HTR train (small, CC BY) | [HTR-United](https://htr-united.github.io/share.html?id=548220461); [GitLab](https://gitlab.huma-num.fr/ecrinum/anthologia/htr_cpgr23); [Zenodo model](https://zenodo.org/records/10932742) |
  | **NOMIKOS Greek MS HTR** | Manuscript HTR train (tiny) | [Hugging Face](https://huggingface.co/datasets/nomikos-project/greek-manuscript-htr) |
  | **Vat. gr. 2228 / Phil. gr. 130 GT** | Manuscript HTR/TLD train; images often IIIF-only | [Zenodo](https://zenodo.org/records/19425687) |
  | **Pinakes** | Catalog only (not text/HTR) | MS shelfmarks/contents — metadata adapter, not training |
  | **TLG** | Usually not | Licensed; not a free train/dump source |
  | **User transcripts** | Best domain adaptation | Line image + diplomatic transcript; complements the sets above |

  Practical: PG print GT first for OCR models; manuscript GT (PTA/GreekHTR, Palatine, …) + own lines for HTR; PTA XML / open PG text as Mill grain before HTR is ready. Annotation license ≠ permission to redistribute library pixels.

## What to build first

1. Wire `ask()` → graph.
2. Persist stamped `Run` exhaust (+ optional thumb `label`).
3. Finish CLI for headless callers.
4. Prove Slice A done-when on the existing index and seed questions (manual or simple replay calling `ask`—not a Proof product).
5. Slice C — OCR alternatives, OCR-aware fuzzy, page boxes, quality flags, **and English form-handwriting engine** (generic flour; rebuild index when stamps change). Expose OCR/HTR + confusion-table plugin seams while doing this.
6. Then Slice B.
7. Later: Greek HTR sibling pack when ready (after plugin seams + Slice C). English form handwriting is not part of this later item.

If the second search finds the right page but the prompt loses a qualifier, fix packing before Binder, PageIndex, or weather. Neither a larger model nor a longer tool loop fixes a misquoted rule.

Every new Mill intent should extend the run schema so Proof can grade it later. Prefer fixing failures found in real runs over inventing eval rows by hand—promotion itself stays in Proof.
