# Pinned test models

The guarded test runner (`uv run --no-sync python -m tests._isolation`) never downloads models. Tests that need real model weights use a pinned, verified set from the per-user model store:

```
~/.local/share/aleo-mill/models/
  sets/<manifest-sha256>/   published, verified sets (one per pin manifest)
  staging/                  in-progress downloads; removed on failure
  verified/                 file metadata from the last full check
```

`aleo-mill models install` uses the same store, so an installed Docling component also serves the tests. The store path is fixed. It does not follow `HOME`, `XDG_*`, `HF_HOME` or the Hugging Face cache. Provisioning creates `0700` directories and `0600` files. Sets contain public model artifacts and pin metadata only.

## Guarded runner prerequisites

The runner requires Linux, Bubblewrap (`bwrap`), enabled user and network namespaces and the project's `uv` virtual environment. It fails closed if OS isolation is unavailable. This is a test-runner requirement, not an application installation change.

Bubblewrap gives tests a private network with only loopback, including native libraries, subprocesses and `python -S` workers. It mounts the Python installation and virtual environment read-only, with a disposable workspace in place of the live checkout. Only Python source and the public files named in `tests/_isolation.py` are copied. The Python audit hook adds diagnostics; it is not the isolation boundary.

The scan ingestion test needs PyMuPDF, `pdftoppm` and Tesseract with English data. It constructs an image-only PDF, then verifies that a word from the image reaches the index. For the Tk tests, a local `DISPLAY` exposes that X server's Unix socket to the sandbox. Use a dedicated local test display if the desktop must remain separate. Remote displays are refused.

## What is pinned

`tests/model_pins.json` lists each Hugging Face repo with its full commit SHA and the exact files required, with sizes and SHA-256 digests. It currently pins what Docling's standard PDF pipeline loads:

- `docling-project/docling-layout-heron`: layout model (config, preprocessor config, safetensors weights).
- `docling-project/docling-models` (upstream `v2.3.0`): accurate TableFormer (config, safetensors weights).

Only `.json`, `.safetensors`, `.onnx` and `.npz` artifacts, and a `LICENSE` file, are accepted. `upstream_ref` documents the source; downloads use the immutable commit, not the branch or tag. The installed Docling version must match the reviewed manifest.

## Provisioning (manual, network)

```
uv run --no-sync python scripts/fetch_test_models.py --fetch
uv run --no-sync python scripts/fetch_test_models.py --verify
```

`--fetch` downloads only the pinned files at their pinned commits, anonymously. It ignores proxy and token environment variables and never uses the Hugging Face cache. Each file is verified against its size and SHA-256, the set is published atomically, and an identical verified set is reused without downloading. A published set that fails verification is never overwritten; delete it by hand after inspection. `--verify` is offline.

## Updating pins

1. Draft pins from upstream metadata:
   `uv run --no-sync python scripts/fetch_test_models.py --propose /tmp/model_pins.draft.json --docling-version <installed version>`.
   Weight digests must come from Hugging Face's published LFS SHA-256. Only small JSON files can be downloaded to check their upstream git blob IDs. Metadata responses are capped at 4 MiB.
2. Review the diff against `tests/model_pins.json`, then replace it.
3. Run `--fetch`, then `--verify`.
4. Run `uv run --no-sync python -m tests._isolation test_readers_phase1`, then the full guarded suite.

Old sets are kept. Reverting `tests/model_pins.json` selects the previous set again. Nothing prunes sets automatically.

## Updating production pins

`src/mill/models/pins.json` pins every model Mill loads, grouped by component. Its Docling entry must equal `tests/model_pins.json`; a test checks this.

1. Draft: `uv run --no-sync python scripts/fetch_test_models.py --propose-components /tmp/pins.draft.json`. To add a model, extend `COMPONENT_SPEC` in that script first.
2. Review the diff, including the license, then replace `pins.json`.
3. Run `uv run aleo-mill models install`, then `models verify`, then the full guarded suite.

A changed embedding or selected extraction pin requires `aleo-mill ingest --rebuild`. The index stamp includes the configured fallback and file/page review preferences outside `READERS`, even on a targeted ingest. Marker counts only where its model set is installed. Changing the reranker pin does not require a rebuild.

## How tests use the set

For full discovery, or a selection containing `test_readers_phase1`, with Docling installed, the outer runner:

- checks local Tesseract with English data (install it with your system package manager);
- creates a private temporary workspace on the user's home filesystem and snapshots only the pinned files under `models/docling/`;
- checks the size and SHA-256 of each staged file, mounts the snapshot read-only and sets `DOCLING_ARTIFACTS_PATH` to that directory.

On filesystems supporting reflinks, the snapshot has independent inodes but shares data blocks until a write. Other filesystems need room for a private copy (384,428,156 bytes for the current set). Both paths verify every byte. The runner reports reflinked bytes and cleans the workspace on exit, including setup failures.

Inside the sandbox, the store is not mounted and Hugging Face and Transformers run offline. A missing or invalid set fails the run before discovery (exit code 4) with setup instructions. It is never a skipped test. Other focused selections use a workspace under `/tmp` and neither need nor read the store.
