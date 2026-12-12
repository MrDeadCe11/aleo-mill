# Implementation workshop: small-context LangGraph

Follow [PLAN.md](PLAN.md) one slice at a time. **Start with a question, two fixture passages, and a fake model.** You should be able to prove the edges work before loading embedding weights or starting the chat server. The examples below are building blocks, not APIs that already exist in this repo. Helper names introduced in a snippet are yours to implement.

## Baseline: start from what works

1. **Config.** [config.py](../src/aleo_mill/config.py) resolves the local endpoint, model, and collection. Use the same settings on both sides of the comparison. For diagnostics, record model ID and counts, not the settings object (it contains the API key).
2. **Chat.** [llm.py](../src/aleo_mill/llm.py) sends system and user messages plus a completion limit and optional thinking budget. For graph decisions, expose the final message content **and finish reason** separately. The current `visible_reply()` can return reasoning when content is empty; never parse that fallback as a decision.
3. **Embeddings.** The three-string lockout/tagout vs. bloodborne-pathogens cosine check is already implemented: `uv run python -m aleo_mill.embeddings`. It checks ranking, not chat context length. Use the cached model used to build the collection; see [EMBEDDINGS.md](EMBEDDINGS.md).
4. **Ingest.** [ingest.py](../src/aleo_mill/ingest.py) assigns source, **one-based physical PDF page**, and a page-local chunk ordinal. It already calls Tesseract for pages without text. Do not rebuild the collection for this workshop.
5. **Retrieve.** [query.py](../src/aleo_mill/query.py) exposes `retrieve(settings, question)`. It returns `{id, text, metadata, distance, ...}` hits, merging vector neighbors with exact identifier matches. A search can return more than `top_k`.
6. **Compare.** Use `uv run aleo-mill gui` for interactive baseline answers. For repeatable numbers, iterate [questions.jsonl](../evals/questions.jsonl); record whether `expected_source_substr` occurs in the retrieved sources and whether the two `refuse-*` questions actually refuse the site-specific request. Don't treat the presence of a filename as proof the answer is right. Prefer writing those outcomes as run records (next section) so Slice A comparisons are replayable.

## Exhaust, traces, and growing evals

Wire capture in the `ask()` façade (and GUI worker) from the first graph slice—not after “evals are done.” The safety assistant answers questions; a separate local scorer / optional data-scientist agent only reads logs, grades them, and proposes new eval rows. Runs stay under `data/runs/` (gitignored). Never phone home. Fine-tuning remains out of scope; labeled rows are **eval and packing gold**.

### Run record (one JSON object per turn)

Append one line per completed turn to e.g. `data/runs/YYYYMMDD.jsonl`. Omit API keys and full settings objects.

```python
# Shape only — field names are yours. Persist after render/clarify/abort.
{
    "id": "uuid",
    "ts": "ISO-8601",
    "question": "...",
    "intent": "qa",
    "eval_id": null,              # set when replaying questions.jsonl
    "trace": ["search", "pack", "assess", "retry", "search", "pack", "assess", "render"],
    "queries_run": ["...", "..."],
    "retrievals": [{"query": "...", "hit_ids": ["..."], "distances": [0.2]}],
    "offered": ["E1", "E2"],
    "kept": ["E2"],
    "decision_path": [
        {"decision": "need_evidence", "gap": "...", "next_query": "..."},
        {"decision": "ready", "gap": "", "next_query": ""},
    ],
    "answer": "...",
    "citations": [{"source": "osha3186", "page": 4}],
    "outcome": "ready",           # ready | refuse | partial | clarify | invalid | error
    "prompt_tokens": [1200, 1450],
    "completion_tokens": [80, 60],
    "retrieval_count": 2,
    "label": null,                # pass | fail | unset — filled by scorer or GUI thumb
    "fail_stage": null,           # retrieved | offered | selected | rendered | refuse
}
```

Trace = ordered node names actually visited plus assess payloads. Exhaust = everything needed to replay the failure mode without re-asking the model. Keep diagnostics out of the model context; the record is for you and the scorer.

### Offline scorer → promote into evals

1. **Replay seed file.** For each row in [questions.jsonl](../evals/questions.jsonl), call `ask()`, write a run with `eval_id` set, then set `label` from automatic checks (`expected_source_substr` in citations/sources; `expected_contains` in answer for refuse cases). Filename presence alone is not a pass.
2. **Mine GUI exhaust.** Ungraded runs with `outcome` in `{ready, refuse, partial}` and no `eval_id` are candidates. Flag: refuse prompts that answered; grounded prompts that missed the source; `need_evidence` retries that added zero new `kept` IDs; answers that cited a real but inapplicable span.
3. **Promote explicitly.** Copy a confirmed hard case into `evals/questions.jsonl` with a new `id` and notes pointing at the run `id`. Do not auto-append from the chat path.
4. **Optional agent.** A local “data scientist” loop can run steps 1–3 on a schedule, print a short report (pass rate, fail_stage histogram, promotion candidates), and stop. It must not ingest docs, change prompts, or call external APIs unless you later gate that the same way as weather.

**Checkpoint:** one forced fail (e.g. Site B refuse answered, or wrong PDF cited) appears in `data/runs/` with `fail_stage` set; after promotion, replaying the new eval row fails until you fix packing/refusal—then passes.

## A1. Separate graph state from evidence

When implementing, run `uv add langgraph`. Keep the existing local OpenAI client; LangGraph doesn't require switching the model backend, enabling remote tracing, or using a message-history agent. Suggested split: `graph.py` for edges, `evidence.py` for retrieval/packing, `budget.py` for model profiles, `runs.py` (or similar) for append-only exhaust. Keep `query.ask()` as the façade for [gui.py](../src/aleo_mill/gui.py)—that façade owns writing the run record.

Start with two objects. The **turn state** travels through the graph. The **evidence store** is a local snapshot for this turn: `{chunk_id: original_hit}` plus `{short_id: span}`. Never reuse `E1` from another turn. Pass the store, settings, and status callback to node functions via injected dependencies, not via a system prompt.

```python
from dataclasses import dataclass
from typing import Literal, TypedDict

@dataclass(frozen=True)
class Span:
    chunk_id: str
    start: int  # character offsets in the original stored text
    end: int    # exclusive

class Turn(TypedDict, total=False):
    question: str
    intent: Literal["qa", "jsa", "procedure", "review", "weather"]
    query: str
    queries_run: list[str]
    candidates: list[str]  # ordered span IDs, not page text
    offered: list[str]     # IDs actually shown on this assessment call
    kept: list[str]        # validated IDs accumulated across calls
    gap: str
    next_query: str
    decision: Literal["ready", "need_evidence", "need_user_input", "invalid"]
    clarification: str
    answer: str
```

In the router, keep explicit ingest/status commands outside the model. Route a factual “What is a JSA?” to Q&A, not the draft formatter. Later add an optional weather flag for mixed questions and document/template IDs for form work. Start a fresh state per request; the Tk worker can still call `ask(settings, question, on_status=report)`.

**Checkpoint:** inject a search spy and a model spy. A corpus-status request must call neither. A normal question must never invoke ingest, even if a model reply resembles a tool call.

## A2. Search broadly; pack narrowly

1. Search the underlying task while retaining task qualifiers and identifiers. For “write a JSA for cleaning up blood,” try `cleaning up blood`; for a named machine, keep its name. Reuse `retrieve()` initially. Deduplicate hits by stored ID; retain vector rank and exact-identifier matches. Prefer passages about the task over cover sheets or glossaries. Don't tune the embedding model and the graph in the same comparison.
2. Make candidate spans from coherent source blocks, not arbitrary token slices. Use the indexed source/page and numeric ordinal to recover neighboring chunks if a list item depends on a heading, exception, or preceding instruction. Preserve order and page boundaries. A multi-page excerpt needs spans and citations for both pages. If the condition can't be recovered, don't render the fragment as a rule.
3. Give each span a short handle such as `E1`. Persist source text **outside** the graph prompt. Do not derive page numbers from the handle or from a filename the model supplies.

```python
from aleo_mill.query import passage_label

def resolve_span(span, chunks):
    hit = chunks[span.chunk_id]
    text = hit["text"]
    if not 0 <= span.start < span.end <= len(text):
        raise ValueError("span outside source chunk")
    return text[span.start:span.end], passage_label(hit)
```

**Checkpoint:** verify a checklist header and its item resolve in order, and that page 17 still renders as p.17. Test an identifier yielding more candidates than `TOP_K`. The candidates may grow; the model prompt must not.

## A3. Budget the actual request

Add a context profile per **deployed** model/server in [config.py](../src/aleo_mill/config.py). Use the server's configured window, not the model family's advertised maximum. Build `count_request(messages)` using the server tokenizer or the same local tokenizer **and chat template**, including system instructions, schema text, role wrappers, and assistant generation prefix. MiniLM token counts and character counts are not substitutes.

Set `completion_reserve` from the cap actually sent to the server. If reasoning consumes that same completion allowance, count it once. Account separately for any backend-specific overhead not already counted. Count the very same request you will send.

```python
def pack(ids, make_messages, count_request, window, completion_reserve):
    """make_messages(ids) resolves only those spans and includes fixed instructions."""
    room = window - completion_reserve
    if count_request(make_messages([])) > room:
        raise ValueError("fixed request exceeds input budget")
    offered = []
    for sid in ids:
        trial = [*offered, sid]
        if count_request(make_messages(trial)) <= room:
            offered = trial
    return offered
```

Don't call the model on an empty pack or under an unknown profile. If necessary, work one JSA section or bounded batch at a time, keeping only supported IDs between batches. Stop if the next batch makes no progress. If no complete evidence unit fits, show already validated excerpts or ask to narrow the question. Do not trim a negation or exception to make a span fit.

**Test the boundary without a model:**

```python
def test_pack_boundary():
    # Fake tokenizer: 6 fixed tokens, plus the length of each fixture.
    size = {"E1": 4, "E2": 1}
    count = lambda ids: 6 + sum(size[i] for i in ids)
    assert pack(["E1", "E2"], list, count, 14, 4) == ["E1"]
    assert pack(["E1", "E2"], list, count, 15, 4) == ["E1", "E2"]
```

Then repeat with the real small and large deployment profiles: exact fit, one token over, and fixed prompt alone too long. Compare the local counter to server-reported prompt usage on known requests before relying on it.

## A4. Let the model request evidence, not execute a tool

Give the assessor a fresh prompt containing the task, current gap, and **only the offered spans**. Ask for one small decision object. Example after the first blood-cleanup search:

```json
{"decision":"need_evidence","kept":["E2"],"gap":"surface cleanup method","next_query":"blood spill contaminated surface cleanup"}
```

Accept `ready`, `need_evidence` (gap plus one query), or `need_user_input` (one question). Schema-validate final JSON; reject missing/extra fields inappropriate to that decision, unknown IDs, tool-call text, truncated completions, and reasoning-only output. Validate new selections against **this call's** `offered` IDs, not everything in Chroma. Merge validated selections with earlier `kept` IDs. Never feed an invalid reply back as evidence.

The following is a first working **graph shape**. Each injected node is a callable `Turn -> dict` returning updates. `search` records the query it actually executed, adds new spans to the turn store, and sets `candidates` to new or newly contextualized IDs; `pack_node` sets `offered`. `assess` replaces the current decision fields on each pass. `retry` sets `query` from `next_query` and clears pass-local candidates/offered; it does not clear `kept` or `queries_run`.

```python
from langgraph.graph import END, START, StateGraph

def norm(q):
    return " ".join(q.casefold().split())

def after_assess(s):
    if s["decision"] == "need_user_input":
        return "clarify"
    q = norm(s.get("next_query", ""))
    tried = s["queries_run"]
    if (s["decision"] == "need_evidence" and q and s.get("gap")
            and len(tried) < 2 and q not in {norm(v) for v in tried}):
        return "retry"
    return "render"

def build_core(search, pack_node, assess, retry, clarify, render):
    g = StateGraph(Turn)
    for name, fn in [
        ("search", search), ("pack", pack_node), ("assess", assess),
        ("retry", retry), ("clarify", clarify), ("render", render),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "search")
    g.add_edge("search", "pack")
    g.add_conditional_edges("pack", lambda s: "assess" if s["offered"] else "render",
                            {"assess": "assess", "render": "render"})
    g.add_conditional_edges("assess", after_assess,
                            {n: n for n in ("retry", "clarify", "render")})
    g.add_edge("retry", "search")
    g.add_edge("clarify", END)
    g.add_edge("render", END)
    return g.compile()
```

In `ask()`, after direct commands and intent routing, invoke the compiled core with `question`, the initial `query`, `intent`, and empty ID/history lists. Convert its result back to the existing `Answer(question, answer, contexts)` shape. Keep retrieved context available for callers/debugging; compute displayed references separately from validated selections. Keep progress callbacks outside all prompts. Before returning, append the run record (trace + exhaust); failures and clarifies count—skipped writes hide the cases you need for eval growth.

`clarify` returns a concrete question and locally retains just enough to resume the pending task (task, site/row key, kept evidence handles and their store). “Which machine?” is appropriate when no machine was named. If the machine was already identified but its procedure isn't in the corpus, report that gap instead. A user's reply is a lookup key, not documentary authority. For multirow review, allow an initial lookup per row but share the document turn's follow-up allowance; don't silently restart a retry loop for each field.

**Checkpoint:** mock the assessor to emit `ready`, then in a separate test `need_evidence → ready`. Assert one and two retrievals respectively. Also test duplicate query, same hits on retry, unknown ID, empty pack, malformed JSON, and clarification. Invalid or exhausted paths may render earlier supported selections; they must never render the model's discarded text.

## B. Render a cited answer, JSA, or procedure

Extend the selector to associate IDs with output slots (`answer`, `hazard`, `control`, `procedure`). Store the association alongside the validated IDs. **Do not** let the model provide the quote, page number, or a new procedural sentence. For example, after checking relevance, the renderer can build a bullet like this:

```python
def cited_bullet(sid, spans, chunks):
    quote, label = resolve_span(spans[sid], chunks)
    return f"- {quote} [source: {label}]"
```

- **Q&A:** answer the question with relevant selections; build the references list from used spans only. No applicable evidence → say what could not be established.
- **JSA:** use the named task as a label. Group supported facts as hazards and controls without requiring the source to say “JSA.” An unsupported field reads “not found in the retrieved passages.” A training requirement about PPE is not itself a hazard or a prescription for a particular item of PPE.
- **Procedure/rule/limit:** require applicable source wording with its scope, sequence, units, and exceptions. For an exact site procedure, require a matching site/equipment document; a real generic OSHA citation does not suffice. Show a supported excerpt as an excerpt, not as the whole procedure. Unresolved applicability means partial answer or abstention.

**Checkpoint:** run the blood-cleanup, checklist, Site B, and Bay 4 cases in [PLAN.md](PLAN.md). Prefer cases promoted from run exhaust when you have them; otherwise add a negative fixture with a relevant-sounding quote about chemical contact for a question about blood. A citation validator can prove text came from a page, **not** that it applies. Check that judgment in the eval and leave `fail_stage=rendered` (or `selected`) on the run when applicability is wrong.

## C1. Import a blank site JSA and fill a copy

Add local file actions in [gui.py](../src/aleo_mill/gui.py). Keep uploads and generated documents **outside `data/raw/`**; they are work material, not authorities. A site may use its own blank, or the blank in [OSHA's example worksheet](https://www.osha.gov/sites/default/files/Job_Hazard_Analysis_Worksheet.pdf). Treat sample entries and labels as layout, not site rules.

1. Define a shared document adapter before adding file types. A field needs its original label, stable row/field key, location, value, and extraction state. Preserve repeated header context, custom fields, and checkboxes. Keep immutable originals and key saved maps to a template version so a revised layout doesn't silently reuse old positions.

```python
from pathlib import Path
from typing import Protocol

@dataclass(frozen=True)
class Cell:
    key: str             # stable within this document, e.g. "p2:row3:control"
    label: str
    locator: str         # field name, page + rectangle, or sheet + address
    value: str
    state: Literal["read", "blank", "uncertain"]

class FormAdapter(Protocol):
    def read(self, source: Path) -> list[Cell]: ...
    def fill_copy(self, source: Path, fields: dict[str, str], dest: Path) -> None: ...
```

2. **Fillable PDFs first.** Inspect `PdfReader(path).get_fields() or {}` and each page's widget annotations. Keep field names and page geometry; labels need not match field names. Preview a map from those fields to semantic slots and save corrections. For a first fill test with a known text field:

```python
from pypdf import PdfReader, PdfWriter

def fill_text_fields(blank, dest, values_by_pdf_name):
    writer = PdfWriter()
    writer.append(PdfReader(blank))  # keep the AcroForm structure
    for page in writer.pages:
        if page.get("/Annots"):
            writer.update_page_form_field_values(page, values_by_pdf_name,
                                                 auto_regenerate=False)
    with open(dest, "xb") as out:  # new copy, never overwrite the template
        writer.write(out)
```

3. **Flat/scanned PDFs next.** Map printed cells by page and rectangle. Use native positioned text if available; otherwise rasterize locally and request Tesseract TSV word boxes/confidence (not just stdout text). Account for rotation, scale, and coordinate origins. Checkboxes and empty cells need geometry, not an OCR string. Display the mapped page and let the user correct uncertain associations. Reuse that path for JPEG/PNG; add DOCX table and XLSX sheet adapters later. Unknown format → explicit unsupported result.
4. **Render.** Populate only supplied site details and supported selections. Leave unknown facts and signatures blank. Write mapped text in a copy or overlay; reference each row, even if citations live on an appendix page. Measure field space and route overflow to linked continuation pages. Stage a complete output then publish it so a failed export doesn't look finished.

**Checkpoint:** reopen the filled copy and check appearance, row associations, citations, and continuation text. Use two forms whose hazard/control columns are reversed, then a scan with an unreadable cell. The original bytes must be unchanged.

## C2. Review a completed JSA

Reuse `FormAdapter.read()`. A completed form need not have a saved template. The same reviewer can take normalized rows from a just-generated JSA. Pass `document_id`, `row_key`, and evidence IDs around the graph; load only that row and governing headers when assessing it.

1. Check structure first: a truly blank control and a control that OCR could not read are **different findings**. Check each hazard is associated with a control in the same step. Don't infer associations from flat reading order.
2. Search the **reference** corpus independently for the row's task and claim. The uploaded draft is the subject of review; exclude its own content/duplicates as support, even if a copy was indexed separately. If all relevant evidence is general, don't label a site-specific claim “verified.”
3. Return a finding at the original locator, not a rewritten document. Use a typed record, for example:

```python
@dataclass(frozen=True)
class Finding:
    locator: str
    draft_wording: str
    status: Literal["missing_field", "unreadable", "unlinked_control",
                    "supported", "contradicted", "not_verified"]
    evidence_ids: tuple[str, ...] = ()
```

Only mark a contradiction when an applicable source conflicts with the actual wording. For `supported` or `contradicted`, resolve and display the independent quote/page. Offer a correction only when supported. No evidence means *not verified*, not *violation*. Keep a list of unprocessed rows if a review stops partway; don't report a complete review or compliance sign-off.

**Checkpoint:** plant a blank field, unclear scan, unsupported number, and an actual conflict in separate rows. Verify finding type, locator, and corpus citation as appropriate. Review itself must not modify the source.

## D. Add weather without making it a source of rules

Make weather a Python tool with typed inputs, not an arbitrary URL fetched by the model. Dispatch only for weather or mixed requests. Gate **before any network access**, including location resolution. Use supplied coordinates or a configured site location; ask if missing. The first adapter targets US coverage: see the [NWS API documentation](https://www.weather.gov/documentation/services-web-api).

```python
def current_conditions(settings, coords, field, provider, fresh):
    if not settings.allow_external_calls:
        return {"status": "disabled"}
    if coords is None:
        return {"status": "need_location"}
    stations = provider.nearby(coords)
    for station in sorted(stations, key=lambda s: s.distance_km):
        obs = provider.latest(station, field)  # None if unavailable at this station
        if obs is not None and obs.value is not None and fresh(obs.timestamp):
            return {"status": "ok", "station": station.id, "km": station.distance_km,
                    "value": obs.value, "unit": obs.unit, "time": obs.timestamp,
                    "source": obs.url}
    return {"status": "unavailable"}
```

Implement `nearby` with `GET /points/{lat},{lon}`, follow `properties.observationStations`, and calculate distance from the **requested coordinates** to returned station coordinates. `latest` reads `/stations/{id}/observations/latest`. Use a descriptive User-Agent, timeouts, observation time (not fetch time), explicit units, and a configurable freshness limit. Handle out-of-coverage, provider errors, and absent fields. A zero wind reading is not missing. Send no site name, question, attachment, or source passages to the provider.

For mixed questions, join two independently rendered sections. Weather failure changes the observation section only. A nearby station cannot establish the wind at a particular lift, tomorrow's forecast, or the site's stop-work threshold.

**Checkpoint:** inject a provider spy that raises if called with `ALLOW_EXTERNAL_CALLS=false`. With it enabled, test a stale closest station followed by a fresh farther one, all stations missing the field, unknown coordinates, and a failed lookup alongside valid corpus guidance. Then try one enabled lookup against the real provider.

## Verify each slice before the next

Put fixture tests under `tests/`. Use `unittest` or your chosen runner; with `unittest`, run `uv run python -m unittest discover -s tests` after creating `TestCase` methods. Use synthetic passages/decisions and a fake provider first. Then run the same questions in the GUI against a real local model. Record per-call prompt tokens vs. window, retrieval count, cited span IDs, and missing fields **in run JSONL**, not only in the terminal. Keep diagnostics out of the model context.

After each slice: replay the current `evals/questions.jsonl`, archive the scored run file next to the baseline, and promote at least the failures that blocked “done when.” The eval file should grow from production-shaped mistakes (lost qualifier, invented site rule, weather treated as a stop-work rule)—not from a wishlist.

The first useful delivery is **Slice A passing on the existing index with exhaust on disk and a scored baseline**. If an answer fails, first check whether the source was *retrieved*, then *offered*, then *selected*, then *rendered with its conditions intact*. Those are four different failure modes; set `fail_stage` accordingly. Changing the prompt only addresses one of them.
