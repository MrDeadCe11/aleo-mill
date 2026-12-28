#!/usr/bin/env python3
"""Manually provision the pinned offline test models (see docs/TEST_MODELS.md).

--verify   offline check of the published set for tests/model_pins.json
--fetch    download exactly the pinned public files and publish a new set
--propose  draft pins from upstream Hugging Face metadata for review
--propose-components  draft src/mill/models/pins.json the same way

Only --fetch and the --propose modes use the network. Requests are anonymous, ignore
proxy and token environment variables, and never touch a Hugging Face cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from mill.models import PINS_PATH as COMPONENT_PINS_PATH, parse_components  # noqa: E402
from mill.models.hub import check_url as _check_url, http_download  # noqa: E402,F401
from tests import _test_models as tm  # noqa: E402

MAX_METADATA_BYTES = 4 << 20

# Files the installed Docling's standard PDF pipeline loads: Heron layout
# (Transformers object detection) and accurate TableFormer.
PIN_SPEC: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "docling-project/docling-layout-heron",
        "main",
        ("config.json", "preprocessor_config.json", "model.safetensors"),
    ),
    (
        "docling-project/docling-models",
        "v2.3.0",
        (
            "model_artifacts/tableformer/accurate/tm_config.json",
            "model_artifacts/tableformer/accurate/tableformer_accurate.safetensors",
        ),
    ),
)


_OPENRAIL_NOTICE = (
    "Marker models by Datalab (https://huggingface.co/datalab-to/indra-ocr), under a modified "
    "OpenRAIL-M license. A paid Datalab license is required above $5M in prior-year revenue or "
    "total funding. The license also bars products that compete with Datalab. Its use "
    "restrictions apply to every user and must be in the customer agreement. The full text is "
    "installed with the models as LICENSE."
)
# Everything Mill ships except Docling, whose pins are shared with the tests.
COMPONENT_SPEC: tuple[dict, ...] = (
    {
        "name": "embedding-minilm",
        "role": "embedding",
        "optional": False,
        "model_ids": ["sentence-transformers/all-MiniLM-L6-v2"],
        "license": "Apache-2.0",
        "notice": "",
        "repo": (
            "sentence-transformers/all-MiniLM-L6-v2",
            "main",
            (
                "1_Pooling/config.json",
                "config.json",
                "config_sentence_transformers.json",
                "model.safetensors",
                "modules.json",
                "sentence_bert_config.json",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ),
        ),
    },
    {
        "name": "reranker-minilm",
        "role": "reranker",
        "optional": False,
        # Upstream renamed the repo; settings may hold either name.
        "model_ids": [
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "cross-encoder/ms-marco-MiniLM-L6-v2",
        ],
        "license": "Apache-2.0",
        "notice": "",
        "repo": (
            "cross-encoder/ms-marco-MiniLM-L6-v2",
            "main",
            (
                "config.json",
                "model.safetensors",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ),
        ),
    },
    {
        "name": "marker",
        "role": "reader",
        "optional": True,
        "model_ids": [],
        "license": "Modified OpenRAIL-M (Datalab)",
        "notice": _OPENRAIL_NOTICE,
        "repo": (
            "datalab-to/indra-ocr",
            # The tag the installed indra-ocr package requests.
            "v1.2.0",
            (
                "LICENSE",
                "det.onnx",
                "hw.onnx",
                "lm.npz",
                "lm_cjk.npz",
                "lm_world.npz",
                "math_accept.json",
                "math_dec_init.onnx",
                "math_dec_step_kv.onnx",
                "math_enc.onnx",
                "math_gate.json",
                "math_meta.json",
                "math_span.json",
                "math_span.onnx",
                "math_span_img.json",
                "math_span_img.onnx",
                "mathcls.onnx",
                "meta.json",
                "order.onnx",
                "orient.onnx",
                "rec.onnx",
                "rec_cjk.onnx",
                "rec_hw.onnx",
                "rec_rtl.onnx",
                "rec_world.onnx",
                "rotcls.onnx",
                "script.onnx",
                "table_verify.json",
                "tsr_refine.onnx",
                "tsr_rel.onnx",
                "tsr_split.onnx",
            ),
        ),
    },
)


def _metadata(url: str) -> bytes:
    data = bytearray()
    for chunk in http_download(url):
        if len(data) + len(chunk) > MAX_METADATA_BYTES:
            raise tm.ModelError("Hub metadata exceeds size limit")
        data.extend(chunk)
    return bytes(data)


def _git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _propose_repos(spec: tuple[tuple[str, str, tuple[str, ...]], ...]) -> list[dict]:
    """Pins from upstream metadata. LFS files use the published SHA-256; small
    files are downloaded and checked against the upstream git blob ID."""
    repos = []
    for repo_id, ref, wanted in spec:
        meta = json.loads(_metadata(
            f"{tm.HF_BASE_URL}/api/models/{repo_id}/revision/{urllib.parse.quote(ref)}?blobs=true"
        ))
        commit = str(meta.get("sha") or "")
        if not re.fullmatch(r"[a-f0-9]{40}", commit):
            raise tm.ModelError(f"{repo_id}: expected a complete upstream commit ID")
        siblings = {s["rfilename"]: s for s in meta.get("siblings", [])}
        files = []
        for path in wanted:
            entry = siblings.get(path)
            if entry is None:
                raise tm.ModelError(f"{repo_id}@{ref}: upstream has no {path}")
            lfs = entry.get("lfs")
            if lfs:
                files.append({"path": path, "size": int(lfs["size"]), "sha256": lfs["sha256"]})
                continue
            if not path.endswith((".json", "LICENSE")):
                raise tm.ModelError(f"{repo_id}: no published weight checksum for {path}")
            url = f"{tm.HF_BASE_URL}/{repo_id}/resolve/{commit}/{path}"
            data = _metadata(url)
            if _git_blob_id(data) != entry.get("blobId"):
                raise tm.ModelError(f"{url}: bytes do not match upstream git blob ID")
            files.append(
                {"path": path, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            )
        repos.append(
            {
                "repo_id": repo_id,
                "upstream_ref": ref,
                "revision": commit,
                "dest": repo_id.replace("/", "--"),
                "files": files,
            }
        )
    return repos


def propose_manifest(docling_version: str) -> dict:
    return tm.validate_manifest(
        {
            "schema": tm.SCHEMA,
            "docling_version": docling_version,
            "repos": _propose_repos(PIN_SPEC),
        }
    )


def propose_components() -> dict:
    components = {}
    for spec in COMPONENT_SPEC:
        entry = {key: spec[key] for key in ("role", "optional", "model_ids", "license", "notice")}
        entry["manifest"] = {"schema": tm.SCHEMA, "repos": _propose_repos((spec["repo"],))}
        components[spec["name"]] = entry
    components["docling"] = {
        "role": "reader",
        "optional": False,
        "model_ids": [],
        "license": "Apache-2.0 (layout), CDLA-Permissive-2.0 and Apache-2.0 (tables)",
        "notice": "",
        "manifest": tm.load_manifest(),
    }
    pins = {"schema": tm.SCHEMA, "components": components}
    parse_components(pins)
    return pins


def _write_draft(out: Path, pins: dict, target: Path) -> None:
    with out.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(pins, indent=2) + "\n")
    print(f"draft pins: {out} (review before replacing {target.relative_to(ROOT)})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument("--propose", type=Path, metavar="OUT", help="draft pins file (must not exist)")
    mode.add_argument(
        "--propose-components", type=Path, metavar="OUT", help="draft pins file (must not exist)"
    )
    parser.add_argument("--pins", type=Path, default=tm.PINS_PATH)
    parser.add_argument("--docling-version", default="", help="required with --propose")
    args = parser.parse_args(argv)
    store = tm.default_store_root()
    try:
        if args.propose:
            if not args.docling_version:
                parser.error("--propose needs --docling-version")
            if args.propose.exists():
                parser.error(f"{args.propose} already exists")
            _write_draft(args.propose, propose_manifest(args.docling_version), tm.PINS_PATH)
            return 0
        if args.propose_components:
            if args.propose_components.exists():
                parser.error(f"{args.propose_components} already exists")
            _write_draft(args.propose_components, propose_components(), COMPONENT_PINS_PATH)
            return 0
        manifest = tm.load_manifest(args.pins)
        digest = tm.manifest_digest(manifest)
        if args.fetch:
            path, reused = tm.provision_set(store, manifest, http_download)
            print(f"{'reused' if reused else 'published'} {path}")
        else:
            path = tm.verify_set(store, manifest)
            print(f"verified {path}")
        print(f"digest {digest}, {tm.total_bytes(manifest)} bytes")
        return 0
    except (tm.ModelError, OSError, ValueError, KeyError) as exc:
        print(f"fetch_test_models: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
