"""Compare data/raw documents with the active SpanStore. Prints missing and extra files."""

from __future__ import annotations

from grain.ingest import corpus_coverage_for
from mill.config import ROOT, load_settings


def main() -> None:
    settings = load_settings()
    coverage = corpus_coverage_for(settings)
    print(f"store_backend {settings.store_backend}")
    print(f"corpus_files {len(coverage.corpus)}")
    print(f"ingested_files {len(coverage.ingested)}")
    print(f"missing {len(coverage.missing)}")
    for path in coverage.missing:
        print(f"missing_file {path.relative_to(ROOT)}")
    print(f"failed {len(coverage.failed)}")
    for path in coverage.failed:
        try:
            print(f"failed_file {path.relative_to(ROOT)}")
        except ValueError:
            print(f"failed_file {path}")
    print(f"stale {len(coverage.stale)}")
    for path in coverage.stale:
        try:
            print(f"stale_file {path.relative_to(ROOT)}")
        except ValueError:
            print(f"stale_file {path}")
    print(f"duplicates {len(coverage.duplicates)}")
    for path in coverage.duplicates:
        try:
            print(f"duplicate_file {path.relative_to(ROOT)}")
        except ValueError:
            print(f"duplicate_file {path}")
    print(f"extra {len(coverage.extra)}")
    for path in coverage.extra:
        try:
            print(f"extra_file {path.relative_to(ROOT)}")
        except ValueError:
            print(f"extra_file {path}")


if __name__ == "__main__":
    main()
