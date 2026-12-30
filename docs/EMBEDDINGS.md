# Embeddings & reranking

Mill uses two local retrieval models on-box:
- **Embedder (`EMBEDDING_MODEL`):** turns chunks and queries into normalized dense vectors for semantic recall.
- **Reranker (`RERANKER_MODEL`):** cross-encoder that scores `(query, passage)` text pairs on the top hybrid candidates before returning `SpanRef`s.

Neither model is a chat LLM, and vectors never leave the machine. Both load by local path from the verified model store that `aleo-mill models install` fills. A missing, altered or unpinned model is an error, never a download.

## How embeddings work here

`SentenceTransformer.encode(..., normalize_embeddings=True)` tokenizes each chunk (truncating past the model's context limit), pools token vectors into one unit-length vector, and writes it to the store. Because vectors are unit-normalized, cosine similarity equals the dot product.

## Pick an embedding model once

Pin `EMBEDDING_MODEL` for the corpus size you intend to keep, and stamp it on the index alongside vector dimension, query instruction/prefix, `CHUNK_SIZE`, and `CHUNK_OVERLAP`. Changing any of those puts new vectors in an incompatible space and requires `aleo-mill ingest --rebuild`.

Only the MiniLM embedder and reranker are pinned in `src/mill/models/pins.json` today. The other models below are sizing guidance: setting one is refused until its files are reviewed and pinned ([TEST_MODELS.md](TEST_MODELS.md#updating-production-pins)).

Chunk counts below assume ~800-character chunks with 120 overlap. Raw float32 vector storage is `chunks × dimensions × 4` bytes.

| Intended corpus scale | Model | Dimensions | Notes |
|---|---|---|---|
| Smoke test / tiny local check | `sentence-transformers/all-MiniLM-L6-v2` | 384 | 256-token limit; fast smoke check (`uv run python -m grain.embeddings`). Discard before indexing a real corpus. |
| Up to ~100k chunks, CPU ingest, English | `nomic-ai/nomic-embed-text-v1.5` | 768 (256–512 MRL) | 8,192-token limit, Apache-2.0. ~3 GB per million chunks at 768 dims. |
| Default target: small corpora through ~10M chunks | `Qwen/Qwen3-Embedding-0.6B` | 1,024 (512 MRL at 10M) | 32,768-token limit, Apache-2.0, multilingual, instruction-prefixed queries. ~4 GB/million at 1,024 dims. |
| Higher recall needed after reranker | `Qwen/Qwen3-Embedding-4B` | 768–1,024 MRL (native 2,560) | Full re-embed; needs GPU or long batch window. |
| Ceiling in this family | `Qwen/Qwen3-Embedding-8B` | Truncate via MRL (native 4,096) | Multi-day GPU ingest at 10M chunks. |

## Memory budgets

Separate from the on-disk index and any optional local chat server:

| Model | Weights on disk | RAM (CPU) | VRAM (GPU, model alone) |
|---|---|---|---|
| `all-MiniLM-L6-v2` | 0.1 GB | ~1 GB | < 1 GB |
| `nomic-embed-text-v1.5` | 0.5 GB | ~1 GB | ~1 GB |
| `Qwen3-Embedding-0.6B` | 1.2 GB | ~4 GB | ~3 GB |
| `Qwen3-Embedding-4B` | 8 GB | ~10 GB | ~10 GB |
| `Qwen3-Embedding-8B` | 14 GB | ~18 GB | ~17 GB |
| `Qwen3-Reranker-0.6B` | 1.2 GB | ~4 GB | ~3 GB |

## Query / document prefixes

Some models require distinct prefixes at ingest vs query time; omitting them silently degrades ranking.

| Model | Document text | Query text |
|---|---|---|
| MiniLM | raw chunk | raw query |
| Nomic v1.5 | `search_document: ` + chunk | `search_query: ` + query |
| Qwen3-Embedding | raw chunk | `Instruct: <retrieval task>\nQuery: <query>` |

## Scaling past dense similarity

Past ~100k–1M chunks, three mechanisms matter more than jumping from a 0.6B to 8B embedder:
- **Hybrid BM25 FTS** (disk-backed Tantivy on the Lance `spans` table) for exact terms, jargon, and non-ASCII tokens.
- **`needles` table** (see [PLAN.md](PLAN.md#needles-table--two-layer-discovery-human-in-the-loop)) for exact codes, SKUs, tags, and curated phrases instead of full-corpus substring scans.
- **Cross-encoder reranking** (`grain/rerank.py`) over the top hybrid candidates before returning `SpanRef`s.

## When to rebuild

| Change | Action |
|---|---|
| File added, edited, renamed, or deleted | Incremental `aleo-mill ingest` (manifest skips unchanged files and prunes orphans). |
| `EMBEDDING_MODEL`, dimensions, prefixes, `CHUNK_SIZE`, `CHUNK_OVERLAP`, or normalizer | `aleo-mill ingest --rebuild` (vector space or chunk boundaries changed). |

## Smoke check

```bash
uv run python -m grain.embeddings
```

Verifies the local embedder loads from the model store and ranks semantically related strings above unrelated ones.
