---
name: corpus
description: >-
  Check which Aleo Mill corpus files are not in the LanceDB index, and rebuild
  or ingest the corpus. Use when the user says "rebuild the corpus", "re-ingest",
  "do we have any files that haven't been ingested", "what's missing from the
  index", "ingest the whole corpus", or asks to ingest data/raw.
---

# Corpus ingest

The corpus is every supported document under `RAW_DOCS_DIR` (`data/raw` by default). The index is the `COLLECTION_NAME` table (`corpus` by default) in `LANCE_DIR` (`data/processed/lance`) via `SpanStore`. Span metadata field `source` is the file path.

`load_settings()` is offline (env/paths only). Prefer `corpus_status.py` for coverage checks.

## Files not ingested

Run this and report the `missing_file` lines. Do not ingest unless the user also asked to ingest or rebuild.

```bash
uv run python .cursor/skills/corpus/scripts/corpus_status.py
```

`missing 0` means every corpus PDF has at least one stored chunk. Say that, and mention `extra_file` lines if any indexed path is no longer in `data/raw`. Also report `stale_file` lines: those files failed to update and still serve their previous revision.

## Ingest the whole corpus

When the user says to ingest the whole corpus, index every PDF. Do not delete the collection. An empty `paths` list is the whole corpus. Do not pass a single file.

```bash
uv run python -c "
from mill.config import load_settings
from grain.ingest import ingest
print('chunks', ingest(load_settings()))
"
```

## Rebuild the corpus

When the user says to rebuild or re-ingest, run this from the repo root. `rebuild=True` deletes the collection first, runs the all-reader PDF bakeoff when two or more readers are enabled, then embeds reviewed/default flour.

```bash
uv run python -c "
from mill.config import load_settings
from grain.ingest import ingest
print('chunks', ingest(load_settings(), rebuild=True))
"
```

Then run `corpus_status.py` again and report the chunk count and whether `missing` is 0.

Ingest only the missing files when the user asked to catch up, not to rebuild. Pass those paths to `ingest(settings, paths=[...])` with `rebuild=False`.
