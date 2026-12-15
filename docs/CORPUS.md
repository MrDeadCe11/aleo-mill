# Seed test corpus (`data/raw/`)

Mill is domain-agnostic and accepts any local directory via `RAW_DOCS_DIR`. The repo includes a convenience script to fetch a small public-domain PDF set (~38 OSHA/NIOSH publications) as an immediate, rights-clear test corpus for exercising ingest, OCR, hybrid retrieval, and fail-closed refusal.

## Populate seed docs

```bash
uv run python scripts/fetch_seed_docs.py
uv run aleo-mill ingest --rebuild
uv run aleo-mill status
```

## Layout

- `data/raw/osha/`, `data/raw/niosh/` — fetched public-domain seed PDFs (gitignored).
- `data/raw/custom/` — drop any local test files here (PDF, EPUB, DOCX, PPTX, HTML, TXT/MD, CSV/TSV, images).
- `evals/questions.jsonl` — seed grounded + out-of-corpus prompts for baseline regression checks against the seed docs.

Nothing in Mill's core code depends on this corpus; point `RAW_DOCS_DIR` at any other folder to index a different library.
