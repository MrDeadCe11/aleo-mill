# Data lifecycle

Every file Mill or a library it calls can leave on disk: where it lives, what it holds, how long it stays, and what removing a document or clearing the audit archive does to it. Derived from code at checkpoint 0B, without inspecting live files. Later checkpoints must keep this inventory accurate.

`ROOT` is the checkout (`src/mill/config.py`). Defaults: `RAW_DOCS_DIR` = `ROOT/data/raw`, `LANCE_DIR` = `ROOT/data/processed/lance`, collection `corpus`. `CORPUS_ROOTS` binds `root_id=path` folders and is authoritative when set; when unset, `RAW_DOCS_DIR` binds as `default`. `store_dir` is the same directory as `LANCE_DIR`. New corpora live under `LANCE_DIR/corpora/<corpus_id>/`. `CORPUS_ID` selects a corpus; otherwise `corpora/registry.json` maps the collection name. `LANCE_DIR` must resolve onto a local filesystem.

## Sensitivity levels

- **Content:** document text, images or vectors derived from it. Treat as the documents themselves.
- **Metadata:** file paths, names, hashes, page numbers, span ids. Reveals what the corpus contains.
- **Queries:** what users asked and what was retrieved.
- **Secret:** credentials.
- **Public:** downloadable model files or non-sensitive settings.

## Facts that apply everywhere

- **Permissions:** CLI and GUI set `umask 077` at entry. Corpus directories are `0700`. SQLite opens, Lance publication, compare reports, run logs, exports, parse-cache temps, and `.env` writes set owner-only modes (`0600` files, `0700` dirs). `aleo-mill maintenance check-perms` reports paths with group or other bits; `--fix` sets `0600`/`0700`. Raw documents keep their source modes.
- **Encryption:** none in Mill. Full-disk encryption is a deployment requirement.
- **Only a full ingest reconciles missing documents.** `Ingestor.run` without `paths` checks for deleted sources. Targeted ingest, including GUI import, can replace or remove indexed content for selected sources but does not reconcile other missing files. Targeted ingest looks up `documents` by `source_key` and `sha256` and does not scan the full documents table.
- **`ChangeBatch` is the incremental write seam.** `grain.changes.plan_changes` validates `add` / `edit` / `remove` / `rename` on `source_key`s. `ingest_changes` applies a non-empty batch through the recoverable writer. An empty batch is a no-op and does not scan the root. When a full scan finds nothing to apply, it still recovers interrupted writes, repairs unhealthy indexes, reclaims expired storage, and drops orphaned parse cache. Stale bindings, private corpus state, staging names, hidden or unsupported files, and symlink escapes are rejected. CLI and GUI incremental ingest, including a full-root scan, submit differences through that batch. A full scan is not a rebuild.
- **Reconciliation is a read-only plan.** `plan_reconciliation` compares a verified root scan with Lance `spans`, SQLite `documents` and `needles`, and `parse_cache` blobs independently. A populated `documents` table is not treated as proof that spans or needles match. Roots are scanned sequentially. A missing mount, permission error, changed root identity, partial scan, or empty unmounted mountpoint marks that root unavailable and suppresses pruning for it while healthy roots continue. `RECONCILE_MAX_DELETE_FRACTION` pauses pruning when too large a fraction of a root disappears, unless ingest is run with `--allow-mass-delete`.
- **Archive clear:** `aleo-mill runs clear-archive --yes`, the GUI **Clear run archive…** button, or `RUN_ARCHIVE_CLEAR_AFTER_EXPORT=true` delete archived run logs only. Nothing is deleted by age.
- **Console output:** diagnostics go to stdout or stderr. Query runs are recorded separately in `audit.db`, including errors.

## Summary

| Artifact | Sensitivity | Document removal (full ingest) | Archive clear |
| --- | --- | --- | --- |
| Lance spans table and FTS index (`generations/spans_g<N>/lance`) | Content | Logical deletion at commit; old versions reclaimed after `LANCE_CLEANUP_GRACE_MIN` or by `maintenance purge` | Not touched |
| Retired span generations | Content | Kept for `LANCE_CLEANUP_GRACE_MIN`, then deleted on a later ingest or by `maintenance purge` | Not touched |
| `generations/spans_g<N>/retired_versions.json` | Public (version numbers and times) | Not per document | Not touched |
| `corpora/<id>/writer.lock` | Metadata | Not per document | Not touched |
| `corpora/<id>/watch_status.json` | Metadata (root ids and health only) | Not per document | Not touched |
| `corpora/registry.json` | Metadata | Not per document | Not touched |
| `corpora/<id>/state.db` documents, stamp, roots | Metadata | Row deleted; WAL truncated after grace; `maintenance purge` vacuums | Not touched |
| `corpora/<id>/state.db` needles | Content | Rows deleted; WAL truncated after grace; `maintenance purge` vacuums | Not touched |
| Parse cache | Content | Deleted | Not touched |
| Compare cache | Content | Deleted | Not touched |
| Atomic-write temps | Content | Not tied to documents | Not touched |
| Reader-diff reports | Content (samples) | **Kept** until the next compare or `maintenance purge` | Not touched |
| Run logs (`audit.db`, `runs/archive/`) | Queries, metadata, redacted error text | **Kept** | Archived days deleted; live runs and tombstones kept |
| Run export bundles | Same as run logs | **Kept** | Not touched |
| Eval scorecards and audit reports | Queries, metadata | **Kept** | Not touched |
| Needle overrides, discovered candidates, phrases (`state.db`) | Content (samples) | **Kept** | Not touched |
| Reader reviews and suggestions (`state.db`) | Metadata, notes | **Kept** | Not touched |
| `.env` | Secret possible | Not applicable | Not touched |
| Raw documents and GUI imports | Content | They are the corpus | Not touched |
| Reader scratch directories | Content | Not tied to documents | Not touched |
| Third-party model caches | Public | Not touched | Not touched |
| Test model store | Public | Not applicable | Not touched |
| Isolation sandbox | Synthetic | Not applicable | Not touched |

## Index (new corpora under `LANCE_DIR/corpora/<id>/`)

`open_store` binds a corpus through `registry.json` or `CORPUS_ID`, opens an existing `state.db` without creating or migrating it, and reads only the Lance `spans` table. Writer opens (`init_corpus`, ingest, purge) migrate an older `state.db` schema forward under `writer.lock` after checking corpus identity; until then readers fail closed. Documents, needles, roots and the stamp live in SQLite. Span rows store `source_key` (`default:<posix_rel_path>`), not a host path. Host paths are resolved through `corpus_roots` at OS boundaries. A missing or unreadable registry, unknown schema versions, missing or incomplete stamps, missing span tables, unpublished Lance versions and remapped roots fail closed with a non-sensitive diagnostic. Rejected queries are not written to the run log. Live spans sit at `corpora/<id>/generations/spans_g<N>/lance` for `active_state.spans_gen`. Readers pin `active_state.spans_lance_version` and reopen when `spans_gen` or the revision advances. Incremental ingest records `pending_ops` at its first write, writes the live generation in bounded Arrow batches, rebuilds FTS and scalar indexes only when spans changed or indexes are unhealthy, and does not prune versions before publishing. It fsyncs the generation, then publishes `spans_lance_version` and clears `pending_ops` in one SQLite commit. A crash or failed fsync before that commit leaves the previous revision live; the next writer restores Lance to the recorded version, fsyncs, and publishes the restore version without bumping the logical revision. Identical parse-cache keys skip PDF reads. Identical embedding input reuses stored vectors, including after rename or ordinal shift. Moving a root mount updates `corpus_roots` only. A full rebuild stages `spans_g<N+1>`, writes bounded Arrow batches, builds FTS and scalar indexes, fsyncs the new generation, then publishes `spans_gen=N+1` in one SQLite commit. A failed fsync or a crash before that commit leaves `spans_g<N>` live. The next writer sweeps an abandoned `spans_g<N+1>`. Retired generations stay for `LANCE_CLEANUP_GRACE_MIN` (default 10 minutes). Search never builds FTS or scalar indexes; a missing FTS index warns and falls back to vector plus SQLite needle search. `needles apply` holds `writer.lock`, loads needle policy, reads spans, and replaces `needle_overrides` (when supplied), `needles`, and `needle_phrases` in one SQLite transaction. It does not write Lance. Rebuild disk preflight uses 1.2× the live generation plus `LANCE_REBUILD_HEADROOM_BYTES`. Writers take `corpora/<id>/writer.lock`. A missing `registry.json` with leftover corpus directories fails closed. `aleo-mill watch` writes owner-only `watch_status.json` with monitor liveness, queued op counts, and per-root health. The file holds no document names or text.

Storage is `CorpusStore` only: LanceDB holds `spans`, and SQLite WAL `state.db` holds documents, needles, roots and the stamp.

**No-op ingest.** When nothing changed and the FTS and scalar indexes are healthy, ingest creates no Lance version and writes nothing to `state.db`. Identical document, needle and stamp writes are skipped. Index, compaction and cleanup errors abort the operation.

**Per-file failures.** Read, chunking and size-cap failures drop that file's spans and record `failed`; a full scan skips the file until its content, stamp or review tags change, or until `INGEST_MAX_FILE_BYTES` allows an oversized file. `INGEST_MAX_PAGES` and `INGEST_MAX_EXTRACTED_BYTES` (0 = no cap) refuse an extract before chunking. PDFs over the page cap are refused from the page count before the reader runs. A new file is recorded as `failed`. A later scan skips that failed file until its content, stamp or review tags change, or until the matching extract cap is raised or disabled. A file with an `ok` or `duplicate` revision keeps that revision and records the cap error so coverage reports it as stale. A full scan or incremental change pass retries that kept revision, including after the file is reverted. A rebuild that hits either extract cap aborts before publication and leaves the live generation in place. Embedding, storage and cache-write failures (`upsert:`, `sidecar:`) undo that file's partial writes. A file with an `ok` or `duplicate` revision keeps its spans, needles, cache and document row, and the error is recorded on that row so coverage reports the file as stale with the reason (`stale` in `status --json` lists paths only). If another live source already indexes the kept content, the kept row becomes a `duplicate` of it. A new file is recorded as `failed`. The next full scan retries both. During a rebuild, any `upsert:` or `sidecar:` failure aborts the rebuild before publication, drops the staged generation and leaves the live one in place. Content failures still record `failed` and the rebuild finishes.

**Duplicates.** A full scan reads unchanged `ok` copies before new or changed files, so an identical new file stays a duplicate of the incumbent. When the indexed copy of duplicated content is removed, edited, skipped or fails, the same ingest indexes one of its remaining copies. A full scan also repairs any `duplicate` row whose `duplicate_of` is no longer an `ok` row with the same hash.

**Versions and cleanup.** A confirmed deletion leaves live results when its batch commits, or at the next full reconciliation. Older Lance versions, fragments and index files can still hold its data. After each publication, `generations/spans_g<N>/retired_versions.json` records when the superseded versions stopped being live. Grace (`LANCE_CLEANUP_GRACE_MIN`, default 10 minutes) runs from that time. Versions with no record start their clock at the next maintenance pass. Each incremental ingest session, and each full scan with nothing to apply, repairs unhealthy indexes, reclaims expired versions and generations, rewrites fragments that hold deleted rows, and truncates a WAL idle for longer than grace. Cleanup runs under `writer.lock` behind `pending_ops`, only when the Lance head equals `active_state.spans_lance_version`, and does not bump the revision. Pruning and compaction are separate steps. Expired versions are pruned first; compaction then publishes a new version, and the version it replaces gets its own grace period, so deleted rows it still held are freed by a later pass. Pruning leaves fragments unchanged and pins the published version with a temporary Lance tag so recovery can always restore it. A rebuild only sweeps expired and abandoned generations before staging. A rebuild prunes its staged generation before publishing it. Freed SQLite pages can hold deleted rows until a purge.

**Purge.** `aleo-mill maintenance purge` takes `writer.lock` for the bound corpus and ignores grace. It rewrites fragments with deleted rows, rebuilds indexes, removes every older Lance version and retired generation, sweeps unreferenced `parse_cache` and `compare_cache` blobs, prunes rows for removed sources from `reports/*-reader-diff.jsonl`, and runs `PRAGMA wal_checkpoint(TRUNCATE)` and `VACUUM` on `state.db`. A query still reading an old version in another process can fail. An unavailable root, an incomplete scan or an unreadable report stops the purge before anything is removed. Reports written with `--out` outside `reports/`, run logs, and review and needle curation tables are not touched. This is not a secure erase of the underlying disk.

### Spans table (`spans`)

- **Contents:** span id, chunk text, `source_key`, page, ordinal, role, heading text, float32 vector.
- **Sensitivity:** Content.
- **Retention:** until the source changes, is removed or the index is rebuilt.
- **Document removal:** `delete_source` deletes the current rows. Old copies persist until grace expires or a purge runs.
- **FTS index:** inverted index of chunk text inside the table directory. Rebuilt with `replace=True` when spans change or an index is unhealthy. Readers never build FTS or scalar indexes. If FTS is missing, `lexical_search` warns and returns no lexical hits.

### `state.db` documents and stamp

- **Contents:** `source_key`, sha256, mtime, size, chunk count, document date, status, duplicate-of `source_key`, stamp, error text, reader, fallback reader, `parse_cache_key`, review tags. `corpus_meta` holds corpus id, collection, embedding model and dimension, index version and the JSON stamp. `corpus_roots` maps each `root_id` to a host path plus `device_id`, `inode`, `last_seen_utc`, `status`, and `mount_sentinel`. Schema version 3 adds those mount columns. `active_state` names the live generation and Lance version. `pending_ops` records an unpublished incremental write. Reader reviews, suggestions, needle overrides, discovered candidates and applied phrases also live in `state.db`.
- **Sensitivity:** Metadata. Stamp fields are public settings.
- **Retention:** updated during ingest. A rename moves the file's reader reviews, tags and suggestions to the new `source_key`. When the new `source_key` already has a review, the two merge: each file-level or page decision at the new path wins, missing ones come from the moved review, and a moved `skip_index` is always kept. When several identical files move together, a full scan pairs them by unique filename or parent path, or in sorted order when counts and reviews match. If an unpaired removed copy has `skip_index`, every unpaired new copy inherits that tag and the removed copy's review stays in place.
- **Document removal:** document row deleted by `delete_source`; needles cascade. `maintenance purge` vacuums freed pages.

### `state.db` needles

- **Contents:** needle id, normalized key, raw surface string from the document, kind, span id, `source_key`, alias flag, confidence.
- **Sensitivity:** Content.
- **Retention:** replaced per source during ingest; `needles apply` clears and recreates the rows.
- **Document removal:** deleted by `delete_source` and by orphan-span cleanup.

## Parse and compare cache (`LANCE_DIR/corpora/<id>/`)

### Parse cache

- **Location:** `corpora/<id>/parse_cache/<doc_sha256>-<reader_id>-<parse_cfg_hash>.json`, written atomically by `write_active_sidecar`. `documents.parse_cache_key` records the file stem. The parse config hash includes the reader config hash and, when set, that source's page prefers.
- **Contents:** `"schema_version": 1` and the Mill document: source path, reader, every item's text, headings, locator, bbox and provenance. After the SQLite commit, ingest stamps `applied_digest` on the written cache file so a later unchanged skip can avoid re-packaging. Review preference, tags and notes stay in `state.db`.
- **Sensitivity:** Content. **Permissions:** `0600`.
- **Retention:** content-addressed, so a rename with the same bytes reuses the cache on incremental ingest. A rebuild re-reads sources and does not load `parse_cache`. Rewritten on re-index. A failed rebuild leaves the live cache in place. After a successful full ingest, the writer lock still held, the orphan sweep removes hashes absent from the scanned root, and a rebuild also drops parse-cache files whose stem is not a current `documents.parse_cache_key`. `maintenance purge` keeps only the blobs that live documents reference.
- **Document removal:** `delete_sidecars_for_source` touches only the bound corpus. During an uncommitted rebuild, delete and failed-read paths leave the live cache. A content-addressed cache file stays while another `ok` or `duplicate` document row in that corpus still uses the same hash, including after `skip_index` of a duplicate. Otherwise it is deleted while the file is still present, or by the orphan sweep after the last copy of that hash leaves the root. A rename keeps the cache because the hash is unchanged. Lookup uses `documents.parse_cache_key` only when that key still matches the current sha256, reader id, and parse config hash, then sha256 plus reader id plus the current parse config hash.
- **Schema:** an unsupported `schema_version` fails closed.

### Compare cache

- **Location:** `corpora/<id>/compare_cache/<doc_sha256>-<reader_id>-<reader_cfg_hash>.json`, written by `compare_readers` (CLI `compare-readers`, GUI Compare, rebuild bakeoff, and incremental ingest of new or changed PDFs). Default compare runs the primary reader plus `pypdf`, then one reader from `TABLE_CAPABLE_READERS` when tables, scans, or word/number/page disagreement appear. Escalation follows `PDF_READER_PREFERENCE` and tries the next reader only if that escalated reader crashes or times out. `COMPARE_ALL_READERS=true` runs every enabled reader.
- **Contents:** as parse cache, plus source sha256, mtime, size and reader config hash.
- **Sensitivity:** Content. **Permissions:** `0600`.
- **Retention:** reused while current. A failed rebuild leaves the live cache in place. The orphan sweep at the end of a successful full ingest removes hashes absent from the scanned root. The bakeoff regenerates compare files as needed. `maintenance purge` keeps blobs whose content is still on disk under the root or belongs to a live document, so shadows made before ingest survive.
- **Document removal:** deleted with the parse cache for that document hash.

### Atomic-write temps (`.<stem>.*.tmp`)

- **Location:** next to the file being written under `parse_cache/` or `compare_cache/`.
- **Contents:** a partial copy of a cache file. **Permissions:** `0600`.
- **Retention:** unlinked on any failure except `SIGKILL`. `drop_stale_write_temps` deletes `.*.tmp` older than one hour (age 0 at the end of a full ingest) under the cache directory. `maintenance purge` removes `parse_cache` temps at once and `compare_cache` temps older than one hour.

## Reports and logs (`LANCE_DIR/corpora/<id>/`)

### Reader-diff reports (`*-reader-diff.jsonl`)

- **Location:** `corpora/<id>/reports/<UTC timestamp>-reader-diff.jsonl` or CLI `--out`. `compare_readers` spools rows to an unlinked scratch file in `corpora/<id>/tmp/`, which the OS frees when the result is released or the process exits, then writes the report non-atomically; `stamp_compare_report` rewrites it in place. The header carries `"schema_version": 1` and the absolute corpus `root`. `status` reads only the bound corpus reports.
- **Contents:** reader settings, per-file metrics with absolute source and sidecar paths and error text, and flag rows with **document text samples clipped to 1,200 characters per reader**.
- **Sensitivity:** Content (samples) and Metadata.
- **Retention:** each default-path compare deletes every older report in that corpus `reports/` directory. No pruning with `--out`. Not touched by rebuild.
- **Document removal:** kept until the next compare replaces the report, or `maintenance purge` drops rows whose source is absent from the verified root scan and updates the header counts. A report with no rows left is deleted. After a root relocation, sources are mapped through the recorded `root`, or for older reports through matching content hashes.

### Run logs (`audit.db`, `runs/archive/`)

- **Location:** `corpora/<id>/audit.db` (SQLite WAL, `STRICT`, `0600`), created by the first logged query through the corpus binding (`src/mill/runs.py`). Each run is one row in `runs`, inserted in a short transaction that does not touch `state.db` or `writer.lock`. Written by `run_query` on success and error: CLI `query`, GUI search, `scripts/replay_evals.py` unless `--no-write-runs`. `retrieve` and `resolve` do not log. `RUN_LOG=off`, `query --no-log` and the GUI **Don't log** box skip both paths. Older `runs/<UTC date>.jsonl` files are neither imported nor removed.
- **Contents:** `schema_version`, run id, time, **raw question**, effective and rewritten queries, per-attempt hit ids, distances, candidates (source basename, page), filter and rerank scores, kept span ids, citations (basename, page), outcome, error text, token counts, stamps, query settings, label.
- **Sensitivity:** Queries and Metadata, potentially Content or Secrets. Candidates and citations use basenames. Stored error text is capped at 300 characters, and configured credentials, common token and `password=` forms, URL credentials and query strings, and absolute paths are masked. The configured API key (8 characters or longer) is also masked elsewhere in the record. Pattern matching can miss secrets and document text in exceptions, and user-supplied text is otherwise stored as typed. Treat logs as sensitive before sharing or exporting them.
- **Retention:** append-only; archival deletes nothing. Completed UTC days strictly older than `RUN_RETENTION_DAYS` (default 30; `0` disables) move to `runs/archive/YYYY-MM/YYYYMMDD.jsonl.gz`. `aleo-mill maintenance archive-runs` archives every eligible day. Each append archives at most one; a failure there warns on stderr, keeps the new run, and is retried by that process after an hour.
- **Archival:** requires free space of 1.1× the day's uncompressed size. Rows stream in `(created_utc, run_id)` order to a `0600` temp file that is fsynced and renamed. The renamed file is decompressed and checked for row count and SHA-256 of the uncompressed content. One transaction then inserts `run_archives` and deletes that day's `runs` rows. A retry removes stale temp files and reuses an uncommitted archive only if it matches the live rows; a mismatch keeps both and fails. An append dated on or before the latest archived or cleared day is refused. Freed `audit.db` pages can hold archived rows.
- **Reads:** `aleo-mill-audit` opens `audit.db` read-only and takes each day from either `runs` or `run_archives` within one snapshot. Archives are verified before use. Unknown schema versions fail closed.
- **Document removal:** kept; basenames and span ids of removed documents remain.
- **Export:** `aleo-mill runs export --out PATH [--since DAY] [--until DAY]` writes whole UTC days, both bounds inclusive, from one snapshot of live and archived runs. The bundle is a `0600` zip, and its name must end in `.zip`. It holds `manifest.json` (`schema_version`, range, per-day and total row counts and SHA-256) and `days/YYYYMMDD.jsonl`. It is verified before and after publication, never replaces a file, and cannot be written inside `LANCE_DIR`. A failed export removes its output; a crash can leave a `.runs-export-*.tmp` file beside the target. `aleo-mill-audit` reads and verifies bundles and fails on a damaged or empty one. Bundles hold the same data as the log and are the operator's to keep or delete.
- **Archive clear:** deletes archived days only; live `runs` rows stay. `runs clear-archive --yes [--through DAY]` and the GUI confirmation clear explicitly. With `RUN_ARCHIVE_CLEAR_AFTER_EXPORT=true` (default `false`), a verified export clears the days it exported from the archive, provided their row count and SHA-256 are unchanged. One transaction appends an `[intent]` row per day to `run_tombstones` (time, OS user, reason, and the bundle file's SHA-256 after an export) and removes the `run_archives` rows. The files are then deleted and `[completed]` rows appended. The next clear, export or archival run finishes an interrupted clear. Mill never updates or deletes tombstones. Clearing orphans `run_id` links in audit reports and eval scorecards. Clearing does not purge freed `audit.db` pages, which can still hold those runs.

### Eval scorecards and audit reports

- **Location:** `scripts/replay_evals.py` writes `--scorecard` or `data/runs/<UTC date>-baseline-scorecard.json`, overwriting the same day's file unless `--corrections` (mode `x`). `scripts/rescore_evals.py --out` and `aleo-mill-audit --out` write new files only (mode `x`).
- **Contents:** eval questions, scored items with sources and run ids, stamps; audit reports add citations and PDF titles.
- **Sensitivity:** Queries and Metadata.
- **Retention:** never pruned. **Document removal:** kept.

## Review and needle state

Curation lives in the bound corpus `state.db`. Sibling-root YAML and tracked `config/{readers.review,needles}.yaml` are not read. Sanitized templates are `config/needles.example.yaml` and `config/readers.review.example.yaml`. CLI `review import|export` and `needles import|export` are the YAML interchange.

### Needle tables

- **`needle_discovered`**: keys with document frequency and **up to five raw samples from document text**. Content. Rewritten in one transaction on each discover; never deleted, including on rebuild or document removal.
- **`needle_phrases`**: normalized phrase and alias keys. Metadata. Rewritten on each apply; never deleted.
- **`needle_overrides`**: human include / exclude / alias rows with explicit types.

### Reader review tables

- **`reader_reviews` / `reader_review_tags`**: per-source and per-page reader preference, tags and **free-text notes**, keyed by `source_key`.
- **`reader_suggestions`**: LLM shortlist rows with page, reader, confidence, reasons and **LLM notes**. Overwritten by the next shortlist.

## Configuration and corpus

### `.env`

- **Location:** `ROOT/.env`, rewritten by `save_env_values` via a `0600` temp file and `os.replace` (CLI `config set`, `config reset`, GUI save).
- **Contents:** `KEY=VALUE` settings. The GUI writes every visible field from the loaded settings, so shell overrides get persisted; it excludes `OPENAI_API_KEY`. CLI `config set OPENAI_API_KEY=…` writes the key.
- **Loading:** read on every `load_settings` call without exporting to the process environment. Each key uses the same spec validator as `config set`; an out-of-range or malformed value fails with the key name. Shell variables win over the file. Reader knobs (`READERS`, `PDF_READER_FALLBACK`, `ALLOW_EXTERNAL_CALLS`, `OCR_LANGUAGES`, `OCR_DPI`, `DOCLING_ARTIFACTS_PATH`, `UNSTRUCTURED_*`, `MINERU_*`) use the same lookup and are rebuild-required stamp fields. CLI `config set`/`config reset` write only the file. GUI save keeps a shell-set key in a session override instead of writing the process environment.
- **Sensitivity:** Secret when a key is set; otherwise settings and local paths.
- **Permissions:** `0600` after `save_env_values`. A crash leaves the previous file in place.
- **LLM endpoint:** `OPENAI_BASE_URL` must be `http`/`https` without `user:pass@`. Its host must be `localhost` or a loopback IP unless `LLM_ALLOW_REMOTE=true`, with no DNS lookup. Probes and the chat client ignore proxy and netrc environment variables and do not follow redirects. `OPENAI_API_KEY` goes only to the configured URL. A port found by discovery, or an unsaved URL in GUI **Test LLM**, is probed without it. **Test LLM** applies the form's `LLM_ALLOW_REMOTE` checkbox. Changing the URL, key, model or `LLM_ALLOW_REMOTE` drops the cached chat client.

### Raw documents and GUI imports

- **Location:** `RAW_DOCS_DIR`. GUI import copies supported files one by one into a hidden staging directory, hashes each file while copying, skips hidden files, lockfiles, symlinks and unsupported types, reuses a matching hash from the same drop or the destination path, and publishes without overwriting a different file. Folders land under `RAW_DOCS_DIR/<name>/` and single files under `RAW_DOCS_DIR/_dropped/`. Destination parents that are symlinks are rejected. `scripts/fetch_seed_docs.py` downloads public OSHA/NIOSH PDFs to `data/raw/{osha,niosh}/`.
- **Sensitivity:** Content. **Permissions:** source modes are preserved.
- **Retention:** permanent; Mill never deletes raw documents. Removal is manual and reconciled by the next full ingest.

## Scratch and caches

### Reader scratch directories

- **`mill-reader-*`** under `corpora/<id>/tmp/` (`0700`) when a corpus is bound, otherwise `TMPDIR`. Used for every optional-reader read and for any read when `READER_TIMEOUT_S > 0`. The reader worker is a fresh interpreter started with `TMPDIR` pointing there, so library scratch lands inside. Holds `boot.json` (parent `sys.path` and, when the request references `__main__`, that script's path) and `owner.pid`. Reads travel over a socket; the extracted document is returned in-process. Mode `0700`. The directory stays for the life of the persistent worker and is removed when the worker is recycled, ingest or compare leaves its corpus scratch, or `Mill.close` runs. Left behind if the parent process is killed. The next ingest or compare sweeps only abandoned scratch whose owner PID is gone.
- **Built-in OCR** (`src/grain/readers/builtin/ocr.py`): scratch under the same corpus `tmp/` of `OCR_DPI` page PNGs from `pdftoppm` (default 200). Tesseract uses `OCR_LANGUAGES` (default `eng`). Content. Removed on exit, left behind on kill.
- **MinerU** legacy path: `mill-mineru-*` under corpus `tmp/` for `magic_pdf` output. Whether MinerU writes elsewhere (for example `MINERU_IMAGE_DIR`) is library behavior.
- **Docling, Marker, Unstructured, pymupdf4llm:** Mill passes no scratch directory; their files go to the worker's `TMPDIR`, the `mill-reader-*` directory above.

### Child processes

- The reader worker, `tesseract`/`pdftoppm`, and the document viewer start with an allowlisted environment (`src/grain/procenv.py`). Every profile gets the process basics, locale and `XDG_*`. `tesseract`/`pdftoppm` add `TESSDATA_PREFIX`, `OMP_*` and `LD_LIBRARY_PATH`. The reader worker adds Python paths, model cache paths, the TLS trust store, GPU/thread knobs and reader settings, and always sets `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` so a token saved under `HF_HOME` is never sent, and turns library telemetry off. The viewer adds only the display and session-bus variables, none of Mill's Python, library or model paths. API keys, tokens, cloud credentials and proxy variables stay in the parent.
- Optional readers (Docling, Marker, MinerU, Unstructured, pymupdf4llm) always run in the reader worker, with or without a deadline, because they launch their own subprocesses (Docling runs Tesseract) without an explicit environment. Isolated readers reuse one worker until a timeout, crash, reader error, or 2 GiB RSS recycle. Built-in readers run in-process unless `READER_TIMEOUT_S > 0`.
- The reader worker gets the caller's effective `ALLOW_EXTERNAL_CALLS` (including session overrides) in both directions; when off, it also gets the Hugging Face offline flags. Docling and Marker workers start with those flags in either case. Mill, the model loaders and in-process reads always turn library telemetry off in the running process, and switch it offline when external calls are off.
- After every read, successful or not, leftover processes in the worker's process group are killed, including double-forked children. The worker process group is killed when the worker is recycled, timed out, or closed.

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

- **MinerU, Unstructured, pymupdf4llm** have their own downloaders, which do not all honor the Hugging Face offline flags. With `ALLOW_EXTERNAL_CALLS=false`, the default, installed readers that need downloads are marked `unavailable_offline` and excluded before scheduling. A mixed selection runs the remaining readers. Selecting only blocked readers or naming one as a fallback or review preference stops the run. With `true`, they may download to their own caches on first use.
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

`uv run --no-sync python -m tests._isolation --bench > bench.json` runs the synthetic benchmark. Both parent and worker verify isolation before starting. Review and needle state live in the synthetic corpus `state.db`. Duplicate IDs, a resolution mismatch or a changed result across reloads fail the run.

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

- A no-op ingest still wrote a new version and rebuilt the FTS index. Checkpoint 3D skips both.
- Cold ingest wrote about one table version per document before the final compaction. Phase 3 switched Lance `spans` writes to bounded Arrow batches and moved documents, stamp and needles to SQLite WAL `state.db`.
- Parent peak RSS was 24.3 MiB; worker peak RSS was 1,237.1–1,239.1 MiB. Worker imports, including `sentence_transformers` and torch, took 3.86–3.87 s even with toy embeddings.
- VRAM is unavailable inside the sandbox (no GPU device); the toy embeddings never use it.

## Storage acceptance (3D)

Same fixture, compared with the 0B baseline:

| Phase | Embeds | Spans table version (0B) | Retained versions |
| --- | --- | --- | --- |
| Cold ingest | 1,441 texts / 200 batches | 4 (203) | 4 |
| No-op ingest | 0 texts / 0 batches | 4 (204) | 4 |
| One-file edit | 2 texts / 1 batch, 5 spans written | 9 (210) | 9 |

- Span and needle counts match 0B. Versions stay retained for the 10-minute grace period.
- The one-file edit embeds 2 of its 5 rewritten spans because 3B reuses vectors for unchanged text.
- `span_id` now hashes the relative `source_key`, so ids differ from 0B (`00656796133c1bf8` is now `807f4d6ebf35478e`). Mapped back to absolute-path ids, hit counts, top-3 rankings and needle sets match 0B for all six queries.
