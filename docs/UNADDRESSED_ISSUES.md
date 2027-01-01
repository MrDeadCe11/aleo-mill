# Unaddressed issues

Known issues deferred during the private data hardening plan. Review them once the plan is complete. Group entries by checkpoint, newest checkpoint last, and remove an entry when it is fixed.

## 4A — Run logging and archival

- [ ] **Audit holds a read snapshot open.** `iter_stored_runs` in `src/mill/audit.py` keeps its SQLite read snapshot while it decompresses archives. Appends continue, but a slow audit delays WAL checkpoints.
- [ ] **Manual archival leaves the retry delay in place.** A successful `archive_runs` in `src/mill/runs.py` does not clear the `_retry_at` entry, so automatic archival in the same process can stay paused for up to an hour after an earlier failure.

## 4B — Run export and clearing

- [ ] **Auto-clear takes the archive lock with nothing to clear.** With `RUN_ARCHIVE_CLEAR_AFTER_EXPORT=true`, `export_runs` in `src/mill/runs.py` calls `_clear` even when it exported only live days. If archival holds the lock at that moment, the export reports a clearing failure.
- [ ] **GUI clear misses an interrupted clear of the last archived days.** `clear_runs` in `src/app/gui.py` reports "No archived runs to clear." and leaves the pending deletion for `runs clear-archive --yes`, an export, or archival.
- [ ] **GUI clear is disabled when embeddings or the index fail warmup.** Clearing needs neither. Enabling the button there also means `_done` in `clear_runs` must restore the earlier control state, because it currently enables every control.
- [ ] **Bundle audits read each day twice.** `_bundle_rows` in `src/mill/audit.py` verifies the whole bundle, then reads and buffers each day again. Any change must still verify the bundle before returning rows.

## 5A — Bounded data access

- [ ] **Discovery keeps every candidate's counts in memory.** `discover_needles` in `src/grain/needles/review.py` streams spans, but its tallies grow with the number of distinct candidates and the documents each appears in.
- [ ] **Some compare consumers still load whole reports.** `compare_readers` in `src/grain/compare.py` loads all rows for the LLM shortlist, which rescans them for every flag. `load_diff_rows` callers, including `status` and the GUI, also load the full report.

## 5B — Resource limits and release

- [ ] **Extract caps apply only when a file is read.** Lowering `INGEST_MAX_PAGES` or `INGEST_MAX_EXTRACTED_BYTES` does not restamp the index or re-read an unchanged file.
- [ ] **Compare does not reorder files reader-first.** Persistent workers still reuse a reader across compare calls, but `src/grain/compare.py` is outside the 5B file list, so compare keeps its existing file order.

## 6A — Validation and retrieval budgets

- [ ] **`filter_score` still ignores BM25 when cosine is present.** Retrieve now keeps the BM25 score on an overlapping hit, but candidate ranking still uses cosine until an eval decides otherwise.
