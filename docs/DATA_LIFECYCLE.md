# Data lifecycle

Every file Mill or a library it calls can leave on disk: where it lives, what it holds, how long it stays, and what removing a document or clearing the audit archive does to it. Derived from code at checkpoint 0B, without inspecting live files. Later checkpoints must keep this inventory accurate.

`ROOT` is the checkout (`src/mill/config.py`). Defaults: `RAW_DOCS_DIR` = `ROOT/data/raw`, `LANCE_DIR` = `ROOT/data/processed/lance`, collection `corpus`. `store_dir` is the same directory as `LANCE_DIR`. New corpora live under `LANCE_DIR/corpora/<corpus_id>/`. `CORPUS_ID` selects a corpus; otherwise `corpora/registry.json` maps the collection name.

## Sensitivity levels

- **Content:** document text, images or vectors derived from it. Treat as the documents themselves.
- **Metadata:** file paths, names, hashes, page numbers, span ids. Reveals what the corpus contains.
- **Queries:** what users asked and what was retrieved.
- **Secret:** credentials.
- **Public:** downloadable model files or non-sensitive settings.

## Facts that apply everywhere

- **Permissions:** product code never calls `chmod` or `umask`. Files written by `atomic_write_text` (`src/grain/structure.py`) are `0600` because `mkstemp` creates them that way. Everything else follows the process umask, typically `0644` files and `0755` directories.
- **Encryption:** none in Mill. Full-disk encryption is a deployment requirement.
- **Only a full ingest reconciles missing documents.** `Ingestor.run` without `paths` checks for deleted sources. Targeted ingest, including GUI import, can replace or remove indexed content for selected sources but does not reconcile other missing files.
- **Archive clear:** no run-log archive, export or clear exists yet. Phase 4 adds it. "Archive clear" below states what the planned clear must touch; today no code path clears anything.
- **Console output:** diagnostics go to stdout or stderr. Query runs are recorded separately in JSONL, including errors.

## Summary

| Artifact | Sensitivity | Document removal (full ingest) | Archive clear |
| --- | --- | --- | --- |
| Lance spans table and FTS index | Content | Logical deletion; physical cleanup is best effort | Not touched |
| `corpora/registry.json` | Metadata | Not per document | Not touched |
| `corpora/<id>/state.db` documents, stamp, roots | Metadata | Row deleted | Not touched |
| `corpora/<id>/state.db` needles | Content | Rows deleted | Not touched |
| Legacy `__files` manifest | Metadata | Row deleted | Not touched |
| Legacy `__meta` stamp | Public | Not per document | Not touched |
| Legacy `__needles` table | Content | Rows deleted | Not touched |
| Active structure sidecars | Content | Deleted | Not touched |
| Reader shadow sidecars | Content | Deleted | Not touched |
| Atomic-write temps | Content | Not tied to documents | Not touched |
| Reader-diff reports | Content (samples) | **Kept** until the next compare | Not touched |
| Run logs | Queries, metadata, potentially sensitive error text | **Kept** | Target of the Phase 4 clear |
| Eval scorecards and audit reports | Queries, metadata | **Kept** | Not touched |
| Needles YAML | Content (samples) | **Kept** | Not touched |
| `readers.review.yaml` | Metadata, notes | **Kept** | Not touched |
| `readers.suggested.yaml` | Metadata, LLM notes | **Kept** | Not touched |
| `.env` | Secret possible | Not applicable | Not touched |
| Raw documents and GUI imports | Content | They are the corpus | Not touched |
| Reader scratch directories | Content | Not tied to documents | Not touched |
| Third-party model caches | Public | Not touched | Not touched |
| Test model store | Public | Not applicable | Not touched |
| Isolation sandbox | Synthetic | Not applicable | Not touched |

## Index (new corpora under `LANCE_DIR/corpora/<id>/`)

`open_store` binds a corpus through `registry.json` or `CORPUS_ID`, opens an existing `state.db` without creating or migrating it, and reads only the Lance `spans` table. Documents, needles, roots and the stamp live in SQLite. Span rows store `source_key` (`default:<posix_rel_path>`), not a host path. Host paths are resolved through `corpus_roots` at OS boundaries. Unbound legacy four-table Lance indexes, unknown schema versions, missing or incomplete stamps, missing span tables, unpublished Lance versions and remapped roots fail closed with a non-sensitive diagnostic. Rejected queries are not written to the run log. Ingest copies the published Lance directory to a private staging tree, writes there, fsyncs the staged files and directories, then replaces the live Lance directory and records `spans_lance_version` in the same SQLite commit. A failed fsync or publication leaves the previous revision readable. A missing `registry.json` with leftover corpus directories fails closed.

Direct `LanceStore(path, collection)` still opens the legacy four-table layout used by older tests. Production ingest and query do not.

**Versions and cleanup.** Deleting a row removes it from the current logical view. Older versions, fragments and index files can still contain its data. `finalize_ingest` attempts cleanup on the spans table; the spans table also gets an optimization attempt every 200 span writes. `_optimize_table` requests zero-age cleanup with `delete_unverified=True`, retries without that option, then tries compaction alone. It suppresses errors at every step. Even a successful ingest does not guarantee physical removal. `rebuild()` drops the spans table and clears SQLite document and needle rows, not a secure erase. One retained version in the synthetic baseline is an observation, not a retention guarantee.

### Spans table (`spans`)

- **Contents:** span id, chunk text, `source_key`, page, ordinal, role, heading text, float32 vector.
- **Sensitivity:** Content.
- **Retention:** until the source changes, is removed or the index is rebuilt.
- **Document removal:** `delete_source` deletes the current rows. Old copies may persist as described above.
- **FTS index:** inverted index of chunk text inside the table directory. Rebuilt with `replace=True` at every finalize. `lexical_search` builds it lazily at query time if missing (`_ensure_fts`); that query-time version is not compacted until the next ingest.

### `state.db` documents and stamp

- **Contents:** `source_key`, sha256, mtime, size, chunk count, document date, status, duplicate-of `source_key`, stamp, error text, reader, fallback reader, review tags. `corpus_meta` holds corpus id, collection, embedding model and dimension, index version and the JSON stamp. `corpus_roots` maps `default` to the host raw-docs path.
- **Sensitivity:** Metadata. Stamp fields are public settings.
- **Retention:** updated during ingest.
- **Document removal:** document row deleted by `delete_source`; needles cascade.

### `state.db` needles

- **Contents:** needle id, normalized key, raw surface string from the document, kind, span id, `source_key`, alias flag, confidence.
- **Sensitivity:** Content.
- **Retention:** replaced per source during ingest; `needles apply` clears and recreates the rows.
- **Document removal:** deleted by `delete_source` and by orphan-span cleanup.

## Legacy index (LanceDB under `LANCE_DIR`)

Unbound four-table indexes are refused until a later adoption checkpoint. Direct `LanceStore` still opens them.

All four tables are opened by `LanceStore` in `src/grain/store/`. Permissions are LanceDB defaults.

**Versions and cleanup.** Deleting a row removes it from the current logical view. Older versions, fragments and index files can still contain its data. `finalize_ingest` attempts cleanup across the tables; the spans table also gets an optimization attempt every 200 span writes. `_optimize_table` requests zero-age cleanup with `delete_unverified=True`, retries without that option, then tries compaction alone. It suppresses errors at every step. Even a successful ingest does not guarantee physical removal. `rebuild()` drops all four tables, not a secure erase. One retained version in the synthetic baseline is an observation, not a retention guarantee.

### Spans table (`corpus`)

- **Contents:** span id, chunk text, absolute source path, page, ordinal, role, heading text, float32 vector.
- **Sensitivity:** Content.
- **Retention:** until the source changes, is removed or the index is rebuilt.
- **Document removal:** `delete_source` deletes the current rows. Old copies may persist as described above.
- **FTS index:** inverted index of chunk text inside the table directory. Rebuilt with `replace=True` at every finalize. `lexical_search` builds it lazily at query time if missing (`_ensure_fts`); that query-time version is not compacted until the next ingest.

### `corpus__files` manifest

- **Contents:** absolute source path, sha256, mtime, size, chunk count, document date, status, duplicate-of path, index stamp, error text (may contain paths), reader, fallback reader, review tags.
- **Sensitivity:** Metadata.
- **Retention:** updated during ingest; compaction and version cleanup are best effort.
- **Document removal:** row deleted by `delete_source`.

### `corpus__meta` stamp

- **Contents:** one JSON stamp: backend, embedding model, chunk settings, collection, index version, readers, PDF fallback, packs (`src/mill/stamp.py`). No secrets.
- **Sensitivity:** Public.
- **Retention:** rewritten every ingest.
- **Document removal:** not per document; rewritten on every ingest.

### `corpus__needles` table

- **Contents:** needle id, normalized key, raw surface string from the document, kind, span id, absolute source path, alias flag, confidence.
- **Sensitivity:** Content.
- **Retention:** replaced per source during ingest; `needles apply` drops and recreates the table.
- **Document removal:** deleted by `delete_source` and by orphan-span cleanup.

## Structure files (`LANCE_DIR/structure/`)

### Active sidecars

- **Location:** `structure/<sha256(normalized path)[:16]>.json`, written atomically by `write_active_sidecar`.
- **Contents:** the full Mill document: absolute source path, reader, every item's text, headings, locator, bbox and provenance; optional review preference, tags and free-text notes.
- **Sensitivity:** Content. **Permissions:** `0600`.
- **Retention:** rewritten on re-index; removed by `rebuild()` and by the orphan sweep at the end of every full ingest.
- **Document removal:** deleted by `delete_sidecars_for_source`.

### Reader shadow sidecars

- **Location:** `structure/<reader_id>/<first 48 chars of file stem>-<digest>.json`, written by `compare_readers` (CLI `compare-readers`, GUI Compare, rebuild bakeoff). The file name itself contains part of the document's file name.
- **Contents:** as active sidecars, plus source sha256, mtime and size.
- **Sensitivity:** Content. **Permissions:** `0600`.
- **Retention:** reused while current; wiped by `rebuild()` and regenerated by the bakeoff. Shadows from a reader that is later disabled stay while the source exists, because the orphan sweep checks only the digest.
- **Document removal:** deleted (glob `*/*-<digest>.json`).

### Atomic-write temps (`.<stem>.*.tmp`)

- **Location:** next to the file being written: `structure/`, `structure/<reader>/`, the review YAML directory, `LANCE_DIR`.
- **Contents:** a partial copy of a sidecar or YAML file. **Permissions:** `0600`.
- **Retention:** unlinked on any failure except `SIGKILL`. `drop_stale_write_temps` deletes `.*.tmp` older than one hour (age 0 at the end of a full ingest) recursively under the directory it is given. After `save_review` that directory is the review file's parent: `data/` for a corpus-local `readers.review.yaml` (covering `data/raw`, `data/processed` and `data/runs`) or `ROOT/config/` for the default file. After `save_suggestions` it covers all of `LANCE_DIR`, including table directories. Phase 2 moves review/needle state into corpus-scoped SQLite WAL (`state.db`), moves active sidecars to a content-addressed `parse_cache/`, and scopes temp sweeps accordingly.

## Reports and logs (`ROOT/data/runs/`)

### Reader-diff reports (`*-reader-diff.jsonl`)

- **Location:** `data/runs/<UTC timestamp>-reader-diff.jsonl` or CLI `--out`. Written non-atomically by `compare_readers`; `stamp_compare_report` rewrites it in place.
- **Contents:** reader settings, per-file metrics with absolute source and sidecar paths and error text, and flag rows with **document text samples clipped to 1,200 characters per reader**.
- **Sensitivity:** Content (samples) and Metadata.
- **Retention:** each default-path compare deletes every older report in the directory. No pruning with `--out`. Not touched by rebuild.
- **Document removal:** kept until the next compare replaces the report.
- **Compare cache:** there is no disk cache beyond shadows and the latest report. The GUI keeps page images and sidecars in memory only.

### Run logs (`YYYYMMDD.jsonl`)

- **Location:** `data/runs/<UTC date>.jsonl`, append mode (`src/mill/runs.py`). Written by `run_query` on success and error: CLI `query`, GUI search, `scripts/replay_evals.py` unless `--no-write-runs`. `retrieve` and `resolve` do not log.
- **Contents:** run id, time, **raw question**, effective and rewritten queries, per-attempt hit ids, distances, candidates (source basename, page), filter and rerank scores, kept span ids, citations (basename, page), outcome, error text, token counts, stamps, query settings, label.
- **Sensitivity:** Queries and Metadata, potentially Content or Secrets. Candidates and citations use basenames, but `run_query` in `src/mill/pipeline.py` records `str(exc)` without redaction on failure. Full paths, document text or credentials can appear in exceptions or user-supplied text. Treat logs as sensitive before sharing or exporting them.
- **Retention:** append-only; never rotated or pruned.
- **Document removal:** kept; basenames and span ids of removed documents remain.
- **Archive clear:** no code yet. Clearing would orphan `run_id` links in audit reports and eval scorecards. Phase 4 moves live run records into a separate per-corpus SQLite WAL (`audit.db`) and adds verified daily `.jsonl.gz` archival, range export, gated clearing, and ACID tombstones.

### Eval scorecards and audit reports

- **Location:** `scripts/replay_evals.py` writes `--scorecard` or `data/runs/<UTC date>-baseline-scorecard.json`, overwriting the same day's file unless `--corrections` (mode `x`). `scripts/rescore_evals.py --out` and `aleo-mill-audit --out` write new files only (mode `x`).
- **Contents:** eval questions, scored items with sources and run ids, stamps; audit reports add citations and PDF titles.
- **Sensitivity:** Queries and Metadata.
- **Retention:** never pruned. **Document removal:** kept.

## Review and needle state

### Needles YAML

- **`needles.discovered.yaml`** in `store_dir`, written non-atomically by `needles discover`: keys with document frequency and **up to five raw samples from document text**. Content. Rewritten on each discover; never deleted, including on rebuild or document removal.
- **`needles.phrases.yaml`** in `store_dir`, written by `needles apply`: normalized phrase and alias keys. Metadata. Rewritten on each apply; never deleted.
- **Overrides** `<RAW_DOCS_DIR>/../needles.yaml`, else `ROOT/config/needles.yaml`: read only. Human-curated keys. Phase 2 replaces tracked live YAML with `*.example.yaml` templates and moves operational needle overrides, discovered candidates, and phrases into corpus-scoped `state.db` (with explicit YAML import/export).

### `readers.review.yaml`

- **Location:** `<RAW_DOCS_DIR>/../readers.review.yaml` if it exists, else `ROOT/config/readers.review.yaml`. Written atomically by CLI `review set`/`review clear` and the GUI Compare tab.
- **Contents:** per-file and per-page reader preference, tags and **free-text notes**, keyed by corpus-relative path.
- **Sensitivity:** Metadata and human notes. **Permissions:** `0600`.
- **Retention and removal:** rewritten on save; **never pruned**, so entries for removed documents stay.

### `readers.suggested.yaml`

- **Location:** `store_dir/readers.suggested.yaml`, written atomically by the LLM shortlist (`compare --llm`, GUI, `review shortlist`).
- **Contents:** LLM model, absolute report path, error text, suggestions with source key, page, reader, confidence, reasons and **LLM notes**.
- **Sensitivity:** Metadata and model output. **Permissions:** `0600`.
- **Retention and removal:** overwritten by the next shortlist; never deleted on rebuild or removal.

## Configuration and corpus

### `.env`

- **Location:** `ROOT/.env`, rewritten non-atomically by `save_env_values` (CLI `config set`, `config reset`, GUI save).
- **Contents:** `KEY=VALUE` settings. The GUI writes every visible field from the loaded settings, so shell overrides get persisted; it excludes `OPENAI_API_KEY`. CLI `config set OPENAI_API_KEY=…` writes the key.
- **Loading:** read on every `load_settings` call without exporting to the process environment. Shell variables win over the file. Reader knobs (`READERS`, `PDF_READER_FALLBACK`, `ALLOW_EXTERNAL_CALLS`, `DOCLING_ARTIFACTS_PATH`, `UNSTRUCTURED_*`, `MINERU_*`) use the same lookup. CLI `config set`/`config reset` write only the file. GUI save keeps a shell-set key in a session override instead of writing the process environment.
- **Sensitivity:** Secret when a key is set; otherwise settings and local paths.
- **Permissions:** umask default for a new file. A crash mid-write can truncate it.
- **LLM endpoint:** `OPENAI_BASE_URL` must be `http`/`https` without `user:pass@`. Its host must be `localhost` or a loopback IP unless `LLM_ALLOW_REMOTE=true`, with no DNS lookup. Probes and the chat client ignore proxy and netrc environment variables and do not follow redirects. `OPENAI_API_KEY` goes only to the configured URL. A port found by discovery, or an unsaved URL in GUI **Test LLM**, is probed without it. **Test LLM** applies the form's `LLM_ALLOW_REMOTE` checkbox. Changing the URL, key, model or `LLM_ALLOW_REMOTE` drops the cached chat client.

### Raw documents and GUI imports

- **Location:** `RAW_DOCS_DIR`. GUI import copies folders to `RAW_DOCS_DIR/<name>` (`copytree`, including unsupported and hidden files) and single files to `RAW_DOCS_DIR/_dropped/`. `scripts/fetch_seed_docs.py` downloads public OSHA/NIOSH PDFs to `data/raw/{osha,niosh}/`.
- **Sensitivity:** Content. **Permissions:** source modes are preserved.
- **Retention:** permanent; Mill never deletes raw documents. Removal is manual and reconciled by the next full ingest.

## Scratch and caches

### Reader scratch directories

- **`mill-reader-*`** in `TMPDIR` (`src/grain/readers/timed.py`), for every optional-reader read and for any read when `READER_TIMEOUT_S > 0`. The reader worker is a fresh interpreter started with `TMPDIR` pointing there, so library scratch lands inside. Holds `request.pickle` (reader and source path), `boot.json` (parent `sys.path` and, when the request references `__main__`, that script's path), and `result.json` with the **full extracted document**. Mode `0700`. Removed on success, error and timeout (the worker's process group is killed first in every case); left behind if the parent process is killed.
- **Built-in OCR** (`src/grain/readers/builtin/ocr.py`): a `TemporaryDirectory` (`0700` on POSIX) of 200-dpi page PNGs from `pdftoppm`. Content. Removed on exit, left behind on kill.
- **MinerU** legacy path: `mill-mineru-*` `TemporaryDirectory` (`0700` on POSIX) for `magic_pdf` output. Whether MinerU writes elsewhere (for example `MINERU_IMAGE_DIR`) is library behavior.
- **Docling, Marker, Unstructured, pymupdf4llm:** Mill passes no scratch directory; their files go to the worker's `TMPDIR`, the `mill-reader-*` directory above.
- Phase 2 moves reader scratch to an owner-only corpus `tmp/`.

### Child processes

- The reader worker, `tesseract`/`pdftoppm`, and the document viewer start with an allowlisted environment (`src/grain/procenv.py`). Every profile gets the process basics, locale and `XDG_*`. `tesseract`/`pdftoppm` add `TESSDATA_PREFIX`, `OMP_*` and `LD_LIBRARY_PATH`. The reader worker adds Python paths, model cache paths, the TLS trust store, GPU/thread knobs and reader settings, and always sets `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` so a token saved under `HF_HOME` is never sent, and turns library telemetry off. The viewer adds only the display and session-bus variables, none of Mill's Python, library or model paths. API keys, tokens, cloud credentials and proxy variables stay in the parent.
- Optional readers (Docling, Marker, MinerU, Unstructured, pymupdf4llm) always run in the reader worker, with or without a deadline, because they launch their own subprocesses (Docling runs Tesseract) without an explicit environment. Each read loads the reader's models afresh in a new worker. Built-in readers run in-process unless `READER_TIMEOUT_S > 0`.
- The reader worker gets the caller's effective `ALLOW_EXTERNAL_CALLS` (including session overrides) in both directions; when off, it also gets the Hugging Face offline flags. Docling and Marker workers start with those flags in either case. Mill, the model loaders and in-process reads always turn library telemetry off in the running process, and switch it offline when external calls are off.
- After every read, successful or not, the worker's process group is killed before the worker is reaped, so anything a reader launched and left running is stopped.

### Model store (`~/.local/share/aleo-mill/models/`)

- **Contents:** public model files pinned in `src/mill/models/pins.json`, one set per component under `sets/<manifest sha256>/`: embedding model, reranker, Docling, and Marker when installed by name. Also `staging/`, a lock file, and `verified/<digest>.json` (sizes, times and inodes from the last full check). No user data.
- **Written by:** `aleo-mill models install` (the only networked step), `models import`, `models prune --yes`, and `scripts/fetch_test_models.py --fetch`. Downloads are anonymous, ignore proxies, go only to Hugging Face hosts, and are checked against pinned sizes and SHA-256 before the set is published.
- **Read by:** the embedding model, the reranker, Docling and Marker, by local path. A missing, altered or unpinned model raises with the install command. Mill does not fall back to a download or the Hugging Face cache. `DOCLING_ARTIFACTS_PATH` may point elsewhere, but only at a folder holding the same pinned files and nothing else. Docling also refuses to load if its installed version is not the one its pins were reviewed with.
- **Checked before indexing:** ingest and live comparison check the selected PDF readers before starting. Automatic selection skips missing optional packages. Explicit selection requires the reader's package and pinned files. Ingest also checks the fallback and file/page review preferences before clearing an index.
- **Checks:** every byte is hashed on install, import and `models verify`. By default, verification covers required components and any installed optional components. Other loads rehash only when a file's size, times or inode changed.
- **Permissions:** `0700` directories, `0600` files, owner checked.
- **Retention:** manual. Sets the current pins do not select stay until `models prune --yes`. Reverting a pin selects the old set again. Unaffected by document removal or archive clear.
- **Air-gapped sites:** `models export --out BUNDLE` exports only required components, even if Marker is installed. To ship Marker separately, run `models export --component marker --out MARKER_BUNDLE`. With `--component`, only named components are exported; repeat the flag for each one. On the receiving machine, `models import BUNDLE` checks the whole file list first and refuses any set the installed pins do not select.
- **License:** Marker's weights carry Datalab's revenue-limited terms. The license file is part of the set, and install, export and import print a notice.

### Readers without pinned models

- **MinerU, Unstructured, pymupdf4llm** have their own downloaders, which do not all honor the Hugging Face offline flags. With `ALLOW_EXTERNAL_CALLS=false`, installed readers that need downloads are marked `unavailable_offline` and excluded before scheduling. A mixed selection runs the remaining readers. Selecting only blocked readers or naming one as a fallback or review preference stops the run. With `true`, the default, they may download to their own caches on first use.
- **Marker** runs in `fast` mode, on its in-process ONNX models only. Its larger Surya model needs a separate inference server that can outlive the reader worker, so Mill never starts one.
- **Library telemetry:** ONNX Runtime sends usage events to Microsoft by default, and keeps a device ID in `~/.cache/Microsoft/DeveloperTools/.onnxruntime`. Unstructured also reports usage. Mill sets `HF_HUB_DISABLE_TELEMETRY=1`, `ORT_DISABLE_TELEMETRY=1` and `DO_NOT_TRACK=1` before importing Sentence Transformers for embeddings or reranking, even when external calls are allowed. Reader workers start with the same flags. Workers from before 1C did not, so that directory may already exist.
- **Tesseract:** system package; no downloads.

## Test-only storage

### Test models

Tests read the Docling set from the model store above and never the Hugging Face cache. Details in [TEST_MODELS.md](TEST_MODELS.md).

- **Pins:** `tests/model_pins.json`, identical to the packaged Docling component, so both use one set.
- **Per-run copy cost:** the guarded runner snapshots the 384 MB set into each Docling-enabled sandbox. On btrfs or XFS the snapshot is a reflink and shares the data blocks; elsewhere it is a full copy. Focused runs without `test_readers_phase1` and `--bench` do not read the store.

### Isolation sandbox

- **Location:** `mill-isolation-*` under `/tmp`, or under the home directory when Docling models are staged (`tests/_isolation.py`).
- **Contents:** copied source and tests, a synthetic `.env`, model snapshots. The benchmark corpus lives in the Bubblewrap-private `/tmp/mill-bench` and never reaches the host.
- **Retention:** removed when the runner exits, including on failure. A `SIGKILL` of the outer runner leaves the directory behind.

## Lifecycle baseline (0B)

`uv run --no-sync python -m tests._isolation --bench > bench.json` runs the synthetic benchmark. Both parent and worker verify isolation before starting. Empty corpus-local review and needle files prevent fallback to checkout settings. Duplicate IDs, a resolution mismatch or a changed result across reloads fail the run.

`python scripts/bench_lifecycle.py --compare old.json new.json` compares reports without loading Mill. Span digests, counts, embedded texts, embedding batch counts, query calls, retrieval scores, group sizes, ranked IDs and needle IDs must match. Across runs, order within equal-score groups and the order of needle matches may vary. The comparison rejects duplicate IDs and unstable reloads even when both reports have the same defect. Storage differences are reported separately.

Fixture: 200 synthetic `.txt`/`.md` procedures (446,765 bytes), 1,441 spans before edit / 1,442 after edit, 4,920 needles before edit / 4,923 after edit, 64-dimension token-hash embeddings, 6 queries × 20 reload cycles. Corpus digests: `ace9644cf37b28c3…` (cold/no-op), `e96b34b0c7e6f5d0…` (after editing `proc-005.txt`). Two runs on the development machine, Lance 0.42.1, tmpfs:

| Phase | Wall time | Embeds | Spans table version | Retained versions | Fragments | Lance disk | Worker RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cold ingest | 3.82–3.88 s | 1,441 texts / 200 batches | 203 | 1 | 1 | 1.85 MiB (1,941,504 B) | 1.19 GiB |
| No-op ingest | 0.76–0.78 s | 0 texts / 0 batches | 204 | 1 | 1 | 1.82 MiB (1,908,736 B) | 1.19–1.20 GiB |
| One-file edit | 0.12–0.16 s | 5 texts / 1 batch | 210 | 1 | 1 | 1.79 MiB (1,875,968 B) | 1.20 GiB |
| Query/reload | 0.028–0.031 s median / cycle | 120 queries | 210 | 1 | 1 | 1.79 MiB (1,875,968 B) | 1.21 GiB (+0.9–1.4 MiB over 20 cycles) |

Stable baseline results (all 6 queries have non-tied top-5 cutoffs and uncapped needle sets):

- `lockout procedure for the conveyor drive`: 7 hits, top 3 `2c3b4fe9abcd3c4d`, `bef9cde27e0bd85b`, `dc46e576e232cb2e` (0 needles)
- `MX-007-2`: 10 hits, top 3 `0f4aed3670aa20d1`, `b83b2b609b552d32`, `d48210d56f5d5599`, needle `2ab97f1835f056f2`
- `confined space atmosphere testing`: 5 hits, top 3 `84a44d15d5359a95`, `2144ad688b606d22`, `d3b530d499efd793` (0 needles)
- `hydraulic press torque inspection`: 5 hits, top 3 `56a8a8e18278492b`, `ddf174f02ca1640f`, `81541f43644f9773` (0 needles)
- `29 CFR 1910.147 energy isolation`: 11 hits, top 3 `00656796133c1bf8`, `df4868caa7c3cdae`, `0794e3c9b8529b79`, 8 needles (`00656796133c1bf8`, `710ec350f3ef1c6f`, `f691e5dc96954d4f`, `af6d34a8d6276e71`, `c37f27e92bb616a2`, `4a2c98e2c03199a9`, `213fb63de479ac1d`, `a788fc24ce611075`)
- `bearing lubrication interval`: 7 hits, top 3 `ae36135684b4e214`, `3788f14f9532a9f1`, `fbf76606c7239e13` (0 needles)

Observations for later phases:

- A no-op ingest still writes a new version and rebuilds the FTS index (Phase 3 no-op skip).
- Cold ingest writes about one table version per document before the final compaction (Phase 3 switches Lance `spans` writes to bounded Arrow batches and moves `__files`, `__meta`, and `__needles` to SQLite WAL `state.db`).
- Parent peak RSS was 24.3 MiB; worker peak RSS was 1,237.1–1,239.1 MiB. Worker imports, including `sentence_transformers` and torch, took 3.86–3.87 s even with toy embeddings.
- VRAM is unavailable inside the sandbox (no GPU device); the toy embeddings never use it.
