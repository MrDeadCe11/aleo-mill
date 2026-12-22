"""CSV/TSV as key: value blocks."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from grain.spans import normalize_source


def read_csv(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        return []
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    reader = csv.reader(io.StringIO(raw), delimiter=delimiter)
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return []
    headers = [h.strip() for h in rows[0]]
    blocks: list[str] = []
    if len(rows) == 1:
        blocks.append(" | ".join(h for h in headers if h))
    else:
        for row in rows[1:]:
            pairs = []
            for idx, val in enumerate(row):
                v = val.strip()
                if not v:
                    continue
                col = headers[idx] if idx < len(headers) and headers[idx] else f"col{idx + 1}"
                pairs.append(f"{col}: {v}")
            if pairs:
                blocks.append("; ".join(pairs))
    content = "\n\n".join(blocks).strip()
    if not content:
        return []
    return [{"path": normalize_source(path), "page_number": 1, "content": content}]
