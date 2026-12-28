"""Anonymous HTTPS download of pinned public files from Hugging Face. Stdlib only.

Used by `aleo-mill models install` and `scripts/fetch_test_models.py`, never at
runtime. Requests ignore proxy and token variables and never touch a Hub cache.
"""

from __future__ import annotations

import http.client
import urllib.parse
import urllib.request
from collections.abc import Iterator

from mill.models.manifest import ModelError

CHUNK = 1 << 20
TIMEOUT_S = 60
USER_AGENT = "aleo-mill-models/1"
ALLOWED_HOST_SUFFIXES = (".huggingface.co", ".hf.co")


class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def check_url(url: str) -> None:
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or parts.username is not None or parts.port not in (None, 443):
        raise ModelError("expected anonymous HTTPS on port 443")
    if host != "huggingface.co" and not host.endswith(ALLOWED_HOST_SUFFIXES):
        raise ModelError(f"refusing redirect to unexpected host: {host}")


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _HttpsOnlyRedirects()
    )


def http_download(url: str) -> Iterator[bytes]:
    check_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with _opener().open(req, timeout=TIMEOUT_S) as resp:
            while chunk := resp.read(CHUNK):
                yield chunk
    except http.client.HTTPException as exc:  # a broken response; not an OSError
        raise ModelError(f"{url}: broken response ({type(exc).__name__}: {exc})") from exc
