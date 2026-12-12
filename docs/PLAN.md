# Build plan: Aleo Mill (evidence-first digester)

This repo is **Aleo Mill** — point it at local grain, grind an index, answer with citations or refuse. Safety procedures are the first proof corpus, not the product ceiling. Family roadmap, sibling-repo layout, and Mill → Sieve → Binder → Proof phases: [ALEO.md](ALEO.md).

Search more of the corpus than the model can read. Use a typed LangGraph `StateGraph` to decide **what to look up next**, not to accumulate a conversation. Python runs the tools, checks the token budget, and resolves source references. The model can identify a missing fact; that request is not itself evidence.

[IMPLEMENTATION.md](IMPLEMENTATION.md) is the companion workshop: suggested modules, node contracts, Python snippets, and tests for each slice. The graph and tools below are **planned**, not existing commands.

**Slice map → Aleo products:** measurement loop feeds **Proof**; Slice A–B stay on **Mill**; Slice C (templates + review) is the handoff to **Binder**; Slice D (gated weather) is an optional observation tool, not corpus authority.

## Starting point

The original foundation steps are in place: (1) settings, (2) local OpenAI-compatible chat, (3) cached local embeddings, (4) PDF ingest with an OCR fallback, (5) Chroma vector and identifier retrieval, and (6) a single-turn `ask()`. Step 7, the CLI, is only partly wired; use `uv run aleo-mill gui` for the working chat path. See [CORPUS.md](CORPUS.md) and [EMBEDDINGS.md](EMBEDDINGS.md) for the data and model choices.

Keep the existing index, `ask(settings, question, on_status) -> Answer`, GUI progress updates, and explicit corpus status/ingest commands. A graph change does not require re-ingestion. Today `TOP_K` limits vector candidates, not input tokens: exact identifier matches can add more, and the answer path formats and references every hit.

## Retrieval backends (resource vs accuracy)

Retrieval is configurable. The graph always consumes the same thing: candidate passages with stable IDs, text, source, and page. How those candidates are found is a **backend**, not a chat-model setting.

| Mode | When | Index / query cost | Failure mode |
|---|---|---|---|
| **`embeddings`** (default, minimal hardware) | Resource-poor machines; day-to-day ask | Local sentence model + Chroma. Query cost is one embed + ANN. | Similarity ≠ applicability (already mitigated by filter/judge). |
| **`pageindex`** (setup / accuracy) | Resource-rich setup runs; long structured manuals | Local [PageIndex](https://github.com/vectifyai/pageindex) tree. Query cost includes LLM tree navigation. | Weak chat models navigate poorly; scanned/image-only PDFs need our OCR path first. |

**Recommended product rules (confirm before coding):**

1. **One active backend per process** via `RETRIEVAL_BACKEND=embeddings|pageindex`. Matching index must already exist; no silent fallback that mixes spaces.
2. **Separate on-disk stores** (`data/processed/chroma/…` vs `data/processed/pageindex/…`). Building PageIndex during a rich setup run does not delete the embedding index; operators switch env when they want accuracy vs thrift.
3. **Local PageIndex only** for v1 (same OpenAI-compatible chat URL as the rest of the app). No PageIndex Cloud. Exact-token `$contains` stays available beside either backend when the question names an identifier.
4. **Same post-retrieve path:** filter → pack → judge → assess → render. Backend swap stops at “here are candidate passages.” Stamp the active backend on run exhaust so evals compare like with like.

**Not the same as swapping MiniLM for Qwen3-Embedding.** That stays inside the `embeddings` backend (`EMBEDDING_MODEL` + rebuild). PageIndex is a different retrieval strategy that burns chat tokens to find pages.

**Build order:** keep shipping Slice A on `embeddings`. Add the `Retriever` interface and stamp when wiring exhaust. Add PageIndex as a second implementer only after a strong enough local chat model is the setup default—or accept that PageIndex-on-2.6B is an experiment, not the thrift path.

## Measurement loop (runs with Slice A)

Do not wait for a perfect hand-written eval set. Every turn should leave **exhaust** you can score later. A separate local **eval / data-scientist loop** (script or agent—not the safety chat itself) reads that exhaust, grades it, and grows [questions.jsonl](../evals/questions.jsonl). Training-shaped records are a byproduct of that loop: labeled (question, evidence, answer, outcome) rows for regression and packing gold. Fine-tuning stays out of scope for v1; the gold is eval fixtures and retrieval/packing cases, all on-box and air-gappable.

Capture per turn (no secrets, no cloud):

1. **Exhaust** — question, intent, retrieved hits + scores/distances, packed/`offered` IDs, validated/`kept` IDs, answer text, citations used, prompt/completion token counts, follow-up count, refuse/partial/ready outcome.
2. **Trace** — ordered node path (`route → search → pack → assess → …`), each assess decision and gap/`next_query`, finish reasons, and where the turn stopped (retrieved vs offered vs selected vs rendered).
3. **Label** — automatic checks against seed evals (`expected_source_substr`, must-refuse), optional GUI thumbs, optional local judge. Promote confirmed failures into new eval rows (wrong span, lost qualifier, Site B / Bay 4 invention, second search that added nothing).

Persist under `data/runs/` (gitignored). The chat path only appends records; promotion into `evals/` is an explicit offline step so a bad night of sessions cannot silently rewrite the regression set.

## Build in four slices

### A. Cited Q&A with a bounded second search

1. Record baseline retrieval on [questions.jsonl](../evals/questions.jsonl). Keep the embedder, index, cosine floor, and candidate count fixed while comparing paths. Write the same metrics into run records so later graphs compare against a frozen baseline file, not memory.
2. Wire `route → search → pack → assess`. Keep passages in a per-turn evidence store. Pass IDs, the target question, missing information, and counters between nodes. Pack only whole, applicable excerpts and their qualifiers into a fresh prompt. Emit a complete exhaust + trace record when the turn ends (success, refuse, clarify, or abort).
3. Give `assess` three exits: **ready** → validate and render; **need evidence** → one focused local follow-up by default; **need user input** → ask a specific question and retain the pending task locally. Repeated query, no new evidence, invalid model output, or exhausted budget → partial answer or abstention. Corpus management remains a direct path, never a model-selected action.
4. Count every complete chat request with the served model's tokenizer/template and deployed context window. Reserve completion space, including reasoning. When the request cannot be measured or cannot fit, use already validated excerpts or ask for a narrower question. Don't guess capacity from the model name.
5. Stand up the offline scorer early: replay `evals/questions.jsonl`, attach pass/fail to run records, and list candidates for promotion (hard grounded misses + false refuses + false answers on refuse prompts).

**Done when:** one query succeeds on the first pass, another needs exactly one follow-up, and a third stops with a named gap. Exact-token matches cannot overflow the prompt. References identify evidence used, not every candidate retrieved. A batch over the seed eval file leaves scored run JSONL on disk, and at least one promoted failure case has been added from exhaust (not invented by hand).

### B. JSA outlines and procedure questions

1. Distinguish *“What is a JSA?”*, *“Draft a JSA for this task”*, and *“What is the procedure for this machine?”*. For drafting, search for the underlying task before the name of the form.
2. Allow organizing facts into task, hazards, and controls. Render rules, limits, and procedural steps from source spans, retaining order, scope, conditions, and exceptions. Never stitch general guidance into a purported site procedure. Missing fields are valid output.

**Done when:** blood cleanup yields supported hazards and controls without an invented cleanup method; a confined-space checklist keeps its governing condition; the Site B and Bay 4 evals don't acquire invented site rules. A real citation to an inapplicable passage fails the test.

### C. Site JSA templates and review

1. Add separate local actions for **use blank as template** and **review completed JSA**, including the last generated draft. Offer the blank in [OSHA's JHA worksheet](https://www.osha.gov/sites/default/files/Job_Hazard_Analysis_Worksheet.pdf) as an example; a site can use its own form.
2. Preserve the original and a reusable field map. Handle fillable, flat, and scanned PDFs first; next JPEG/PNG, then DOCX tables and XLSX sheets behind one adapter contract. Preserve row/field locations, not just text. Preview uncertain mappings.
3. Fill a copy; leave unknown site details and sign-offs blank. Link rows to citations and put overflow on continuation pages. For review, compare one row at a time with **independent** corpus evidence, keeping its headers and task. Report missing structure, unreadable input, unsupported claims, and applicable contradictions distinctly. No compliance sign-off.

**Done when:** two site layouts with different column orders round-trip correctly; a scan doesn't silently switch hazards between rows; a draft can't validate itself. Review points to both the draft field and supporting source when available. Uploads stay outside the reference index.

### D. Permission-gated weather and mixed questions

1. Use the existing `ALLOW_EXTERNAL_CALLS` setting. When enabled and weather is requested, query a real provider, initially the [US National Weather Service](https://www.weather.gov/documentation/services-web-api). Use supplied/configured coordinates; ask for location if absent. Don't send the question or corpus to the provider.
2. For current conditions, choose the nearest reporting station with fresh, non-null data for the requested field. Return station, distance, observation time, units, and source. If none qualify, say unavailable.
3. For a mixed question, render two independent results: **observation** and **corpus guidance**. A station reading is not an on-site measurement, a forecast, or a stop-work rule.

**Done when:** disabled means zero external requests; a stale nearest station falls back to the next valid station; missing location, provider failure, and out-of-coverage points never produce invented weather. A failed weather branch doesn't erase a supported corpus answer.

## What to build first

Stop after Slice A and compare source recall, maximum prompt tokens, retrieval calls, and refusal behavior against the baseline **using scored run files**, not ad-hoc GUI memory. If the second search finds the right page but the prompt loses a qualifier, fix evidence packing before adding forms or tools. Neither a larger model nor a longer tool loop fixes a misquoted rule.

Keep the measurement loop running while building B–D: every new intent (JSA draft, procedure, review, weather) should extend the run schema and grow evals from real failures. Prefer promoting a logged Site B invention over writing that case from imagination.
