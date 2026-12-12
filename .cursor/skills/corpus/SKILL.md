---
name: corpus
description: >-
  Check which Aleo Mill corpus files are not in the Chroma index, and rebuild
  or ingest the corpus. Use when the user says "rebuild the corpus", "re-ingest",
  "do we have any files that haven't been ingested", "what's missing from the
  index", "ingest the whole corpus", or asks to ingest data/raw.
---

# Corpus ingest

The corpus is every PDF under `RAW_DOCS_DIR` (`data/raw` by default). Markdown and other files are not ingested. The index is the `COLLECTION_NAME` collection (`safety_docs`) in `CHROMA_DIR` (`data/processed/chroma`). Chunk metadata field `source` is the file path.

Do not call `load_settings()` for a status check. It scans for a chat server and prints the API key.

## Files not ingested

Run this and report the `missing_file` lines. Do not ingest unless the user also asked to ingest or rebuild.

```bash
uv run python .cursor/skills/corpus/scripts/corpus_status.py
```

`missing 0` means every corpus PDF has at least one stored chunk. Say that, and mention `extra_file` lines if any indexed path is no longer in `data/raw`.

## Ingest the whole corpus

When the user says to ingest the whole corpus, index every PDF. Do not delete the collection. An empty `paths` list is the whole corpus. Do not pass a single file.

```bash
uv run python -c "
from aleo_mill.config import load_settings
from aleo_mill.ingest import ingest
print('chunks', ingest(load_settings()))
"
```

## Rebuild the corpus

When the user says to rebuild or re-ingest, run this from the repo root. `rebuild=True` deletes the collection first, then embeds every PDF again.

```bash
uv run python -c "
from aleo_mill.config import load_settings
from aleo_mill.ingest import ingest
print('chunks', ingest(load_settings(), rebuild=True))
"
```

Then run `corpus_status.py` again and report the chunk count and whether `missing` is 0.

Ingest only the missing files when the user asked to catch up, not to rebuild. Pass those paths to `ingest(settings, paths=[...])` with `rebuild=False`.
