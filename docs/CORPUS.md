# Seed test corpus (`data/raw/`)

Mill is domain-agnostic and accepts any local directory via `RAW_DOCS_DIR`. The repo includes a convenience script to fetch a small public-domain PDF set (~38 OSHA/NIOSH publications) as an immediate, rights-clear test corpus for exercising ingest, OCR, hybrid retrieval, and fail-closed refusal.

## Populate seed docs

```bash
uv run python scripts/fetch_seed_docs.py
uv run aleo-mill ingest --rebuild
uv run aleo-mill status
uv run aleo-mill config show
```

For routine changes, run `uv run aleo-mill ingest` without `--rebuild`. A full
incremental scan removes deleted sources and promotes surviving exact copies
in the same run. Unchanged files whose sidecar still matches stored span
metadata are skipped without re-embedding. A missing or unreadable corpus directory aborts ingest; a
successfully scanned empty directory clears the old entries and releases
unused Lance data and search indexes. Targeted ingest does not reconcile
unselected paths. An ingest with nothing to change writes nothing to the index.

Deleted content leaves search results at once. Old copies on disk are reclaimed
by a later ingest after `LANCE_CLEANUP_GRACE_MIN` (default 10 minutes). To
reclaim them now, run `uv run aleo-mill maintenance purge`.

## Layout

- `data/raw/osha/`, `data/raw/niosh/` — fetched public-domain seed PDFs (gitignored).
- `data/raw/custom/` — drop any local test files here (PDF, EPUB, DOCX, PPTX, HTML, TXT/MD, CSV/TSV, images).
- `evals/questions.jsonl` — seed grounded + out-of-corpus prompts for baseline regression checks against the seed docs.
- `evals/score.py` / `evals/replay.py` — LLM-free scoring (booklet substr / empty refuse).

## Baseline replay (PLAN Step 1)

```bash
uv run aleo-mill status
uv run python scripts/replay_evals.py
```

Writes stamped runs to `data/processed/lance/corpora/<id>/audit.db` and a scorecard at
`data/runs/YYYYMMDD-baseline-scorecard.json`. Use `--no-write-runs` to score without appending runs.
Frozen Lance baseline: `data/runs/BASELINE.md` (16/21 on 2026-12-19).

## Correct labels and rescore saved results

Put reviewed label changes in a JSON array with `id`, `before`, `after`, and
`reason` on each row. See [the Step 4 corrections](../evals/corrections/step4-source-labels.json).
Verify the actual document and relevant passage before changing a label.
Use `expected_source_substr` for a source label or `expected_outcome: "empty"`
for an out-of-corpus label. A stale `before` value or duplicate ID is an error.

```bash
python scripts/rescore_evals.py \
  --scorecard data/runs/20261223-step4-scorecard.json \
  --corrections evals/corrections/step4-source-labels.json \
  --out data/runs/20261223-step4-rescored.json
```

This regrades only the saved citations and outcomes, reports gained/lost IDs, and
refuses to overwrite a file. It does not query Mill, change ranking, or rebuild
anything. For older scorecards without a question snapshot, use `--questions`
to supply the original JSONL if it differs from `evals/questions.jsonl`.
Edited question wording or newly indexed evidence needs a fresh replay. Use
`scripts/replay_evals.py --corrections <file> --scorecard <new-path>` to apply the
same labels on a fresh replay. That replay will save the effective questions in
its scorecard for future corrections.

## Local run audit

The auditor reads saved evidence. It does not open LanceDB, run a model, or
modify exhaust, labels, or ranking. Use `aleo-mill-audit` when installed, or
`python scripts/audit_runs.py` from a checkout.

Pass a corpus `audit.db` or its directory. The auditor reads live runs and
verified archives together and counts each day once.

### Run logging and retention

`RUN_LOG=full` (default) records every `query`; `RUN_LOG=off` records none.
`aleo-mill query --no-log` and the GUI's **Don't log** box skip single queries.
`retrieve` and `resolve` are never logged.

`RUN_RETENTION_DAYS` (default 30) moves completed UTC days older than that many
days to `corpora/<id>/runs/archive/YYYY-MM/YYYYMMDD.jsonl.gz`. `0` never
archives. Archiving deletes nothing. Each logged query archives at most one
eligible day; `uv run aleo-mill maintenance archive-runs` archives all of them.

`uv run aleo-mill runs export --out runs.zip --since 2026-12-01 --until 2026-12-31`
writes a verified bundle of whole UTC days. Both dates are inclusive, while
`aleo-mill-audit --until` is exclusive. `aleo-mill-audit runs.zip` reads the
bundle directly.

`uv run aleo-mill runs clear-archive --yes [--through 2026-11-30]` permanently
deletes archived days, as does **Clear run archive…** on the GUI Config tab.
Live runs stay. `RUN_ARCHIVE_CLEAR_AFTER_EXPORT=true` (default `false`) deletes
exported archived days right after the bundle verifies. An export does not mean
anyone audited it. Each cleared day leaves a permanent record in `audit.db`.

```bash
# One chat turn: use run_id from aleo-mill query --json; --run-id can repeat.
# A failed query still writes an error run and returns that run_id in --json.
aleo-mill-audit /path/to/mill/data/processed/lance/corpora/CORPUS_ID/audit.db --run-id RUN_ID

# Batch audit, with explicit dates and an optional weak-score review signal.
aleo-mill-audit data/processed/lance/corpora/CORPUS_ID/audit.db --since 2026-12-23 --until 2026-12-24 --weak-margin 0.5

# Grade known cases from a saved scorecard (original or corrected).
aleo-mill-audit --scorecard data/runs/20261223-step4-rescored.json

# Check known PDF title expectations without scoring any queries.
aleo-mill-audit --pdf-root data/raw --expect-titles evals/seed-title-checks.json
```

Default stdout is one versioned JSON report. Use `--format jsonl` for a summary
record followed by finding and issue records; `--out` creates a new file
without overwriting one. Findings are data, not process failures: exit `0` means
the report was produced, not that every query passed. Check `missing_run_ids`
when auditing a chat turn. Bad run lines are listed in `issues` without stopping
the rest of the audit.

`eval_miss` comes from an eval scorecard; `review_signal` flags unlabeled
empty results, historical refusals, retries, recorded errors, or optionally
weak rerank scores. Directory scans skip `*-reader-diff.jsonl` compare reports.
`corpus_signal` flags possible title mismatches or unreadable titles against
an explicit list: PDF metadata and cover text are hints, not authority to
change a label. A normal-looking `ready` run is not proof of answerability.

Pass run logs and `--scorecard` together for stage attribution. The join uses
run IDs saved by new replays, never a guess based on question text. Older
scorecards can still report labeled misses; their retrieval stage is `unknown`
where not recorded. Run/date filters restrict results to matched run records,
so unlinked historical grades are omitted when filtering.

Nothing in Mill's core code depends on this corpus; point `RAW_DOCS_DIR` at any other folder to index a different library.

Multiple folders bind through `CORPUS_ROOTS` (`root_id=path` pairs). When that setting is unset, `RAW_DOCS_DIR` binds as `default`. Overlapping or nested roots are rejected. `aleo-mill roots list|add|relocate|remove --prune` manages bound roots. Queries keep working from local `state.db` and spans when a root is offline. `LANCE_DIR` must stay on local disk.

`aleo-mill watch` polls every bound root on `WATCH_POLL_INTERVAL_S`. A file is queued only after its size and mtime stay unchanged for `WATCH_SETTLE_S`. Bursts coalesce until `WATCH_BATCH_MAX_WAIT_S` or `WATCH_BATCH_MAX_OPS`. `aleo-mill watch --status` and `aleo-mill status` report monitor and per-root health without document names.
