"""Mill — local grain-to-flour digester (ingest, retrieve, rerank, resolve)."""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"
__all__ = [
    "Mill",
    "QueryResult",
    "WarmupReport",
    "__version__",
]


def __getattr__(name: str) -> Any:
    """Lazy exports so `import mill.config` does not pull grain via runtime."""
    if name == "Mill":
        from mill.runtime import Mill

        return Mill
    if name == "WarmupReport":
        from mill.runtime import WarmupReport

        return WarmupReport
    if name == "QueryResult":
        from mill.pipeline import QueryResult

        return QueryResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
