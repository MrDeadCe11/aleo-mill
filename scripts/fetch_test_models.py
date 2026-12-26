#!/usr/bin/env python3
"""Manually provision the pinned offline test models (see docs/TEST_MODELS.md).

--verify   offline check of the published set for tests/model_pins.json
--fetch    download exactly the pinned public files and publish a new set
--propose  draft pins from upstream Hugging Face metadata for review

Only --fetch and --propose use the network. Requests are anonymous, ignore
proxy and token environment variables, and never touch a Hugging Face cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests import _test_models as tm  # noqa: E402

TIMEOUT_S = 60
MAX_METADATA_BYTES = 4 << 20
USER_AGENT = "aleo-mill-test-models/1"
ALLOWED_HOST_SUFFIXES = (".huggingface.co", ".hf.co")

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


class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check_url(url: str) -> None:
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or parts.username is not None or parts.port not in (None, 443):
        raise tm.ModelError("expected anonymous HTTPS on port 443")
    if host != "huggingface.co" and not host.endswith(ALLOWED_HOST_SUFFIXES):
        raise tm.ModelError(f"refusing redirect to unexpected host: {host}")


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _HttpsOnlyRedirects()
    )


def http_download(url: str) -> Iterator[bytes]:
    _check_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with _opener().open(req, timeout=TIMEOUT_S) as resp:
        while chunk := resp.read(tm.CHUNK):
            yield chunk


def _metadata(url: str) -> bytes:
    data = bytearray()
    for chunk in http_download(url):
        if len(data) + len(chunk) > MAX_METADATA_BYTES:
            raise tm.ModelError("Hub metadata exceeds size limit")
        data.extend(chunk)
    return bytes(data)


def _git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def propose_manifest(docling_version: str) -> dict:
    """Pins from upstream metadata. LFS files use the published SHA-256; small
    files are downloaded and checked against the upstream git blob ID."""
    repos = []
    for repo_id, ref, wanted in PIN_SPEC:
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
            if not path.endswith(".json"):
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
    return tm.validate_manifest(
        {"schema": tm.SCHEMA, "docling_version": docling_version, "repos": repos}
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument("--propose", type=Path, metavar="OUT", help="draft pins file (must not exist)")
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
            manifest = propose_manifest(args.docling_version)
            with args.propose.open("x", encoding="utf-8") as out:
                out.write(json.dumps(manifest, indent=2) + "\n")
            print(f"draft pins: {args.propose} (review before replacing {tm.PINS_PATH.name})")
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
