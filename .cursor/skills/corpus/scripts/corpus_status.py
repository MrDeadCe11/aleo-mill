"""Compare data/raw PDFs with the Chroma collection. Prints missing and extra files."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from aleo_mill.config import ROOT
from aleo_mill.ingest import corpus_coverage


def project_path(key: str, default: str) -> Path:
    value = Path(os.getenv(key, default))
    return value if value.is_absolute() else ROOT / value


def main() -> None:
    load_dotenv(ROOT / ".env")
    coverage = corpus_coverage(
        project_path("RAW_DOCS_DIR", "data/raw"),
        project_path("CHROMA_DIR", "data/processed/chroma"),
        os.getenv("COLLECTION_NAME", "safety_docs"),
    )
    print(f"corpus_pdfs {len(coverage.corpus)}")
    print(f"ingested_pdfs {len(coverage.ingested)}")
    print(f"missing {len(coverage.missing)}")
    for path in coverage.missing:
        print(f"missing_file {path.relative_to(ROOT)}")
    print(f"extra {len(coverage.extra)}")
    for path in coverage.extra:
        try:
            print(f"extra_file {path.relative_to(ROOT)}")
        except ValueError:
            print(f"extra_file {path}")


if __name__ == "__main__":
    main()
