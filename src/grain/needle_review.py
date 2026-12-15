"""Compatibility shim — prefer `grain.needles`."""

from grain.needles.review import *  # noqa: F403
from grain.needles.review import (  # noqa: F401
    DiscoveredCandidate,
    NeedleOverrides,
    NeedlePolicy,
    apply_needles,
    discover_needles,
    discovered_path,
    keys_from_query_with_overrides,
    load_applied_phrases,
    load_discovered,
    load_needle_policy,
    load_overrides,
    needles_for_chunk_dicts,
    needles_for_span,
    overrides_path,
    phrases_path,
    save_applied_phrases,
    write_discovered,
)
