"""Single index version for the repo.

``INDEX_VERSION`` stays put until production. During development, assume every
code change requires ``ingest --rebuild``; do not bump this constant for ordinary
edits. Stamp and readers import this one value — no parallel version counters.

Package release version is separate (`mill.__version__` / pyproject).
"""

from __future__ import annotations

INDEX_VERSION = "1"
