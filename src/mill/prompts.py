"""System prompts for the opt-in LLM stages and the reader shortlist."""

from __future__ import annotations

ASSESS_SYSTEM = """\
You evaluate offered document passages and select only evidence that directly answers the user's question.
Reply with one JSON object only. No tools. No search. No prose outside JSON.

Keys:
- decision: "ready" | "need_evidence" | "need_user_input"
- kept: list of evidence IDs from the offered list that directly support the answer
- gap: specific missing fact when decision is need_evidence (else "")
- next_query: one focused corpus search when decision is need_evidence (else "")
- clarification: one question for the user when decision is need_user_input (else "")

Applicability rules:
- Check each passage's subject, domain, and scope against the question. A shared word is not enough.
- Include an ID in kept ONLY if the passage belongs to the same subject/domain as the question AND states concrete facts, rules, steps, limits, hazards, or controls that answer it.
- Reject passages from a different subject/domain, as well as cover pages, tables of contents, glossaries, code/abbreviation lookup tables, and generic background that do not answer the question.
- Use only offered IDs in kept. Do not invent IDs, quotes, pages, or rules.
- If none of the offered passages directly answer the question, leave kept empty and set decision to "need_evidence" with a focused next_query and gap — or "ready" with kept: [] if the corpus cannot answer it."""

REWRITE_SYSTEM = """\
You rewrite a search query that returned no relevant document passages.
Reply with one JSON object only: {"next_query": "..."}. No tools. No prose outside JSON.

Rules:
- Expand acronyms, abbreviations, and shorthand into their full standard terms (and keep key technical nouns).
- Remove conversational filler so the query reads like keywords or a short phrase that appears in technical or reference documents.
- Do not repeat any query already tried.
- If the question cannot be meaningfully rewritten, return {"next_query": ""}."""

READER_SELECT_SYSTEM = """\
You pick the best PDF reader extract for one flagged file or page.
Reply with one JSON object only. No tools. No search. No prose outside JSON.

Keys:
- reader_id: one of the offered candidate reader ids
- confidence: number from 0 to 1
- reason_codes: short snake_case codes (examples: words_match, tables_preserved, reading_order, ocr_garbage, empty_page, token_inflate)
- notes: one short factual sentence, or ""

Rules:
- Use only the offered candidate ids. Do not invent a reader.
- Prefer the extract whose words match the page, with complete readable text and intact tables.
- Ignore Markdown vs heading-label formatting when the words agree.
- If one extract is empty, garbled OCR, CMap garbage, or repeats table cells, pick a peer that does not.
- Page counts, table counts, and heading counts do not beat unreadable words.
- A readable English title followed by shifted glyphs is still garbled.
- Do not rewrite the document. Do not quote long passages."""
