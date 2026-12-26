"""Shared test fixtures for Mill unit tests."""

from __future__ import annotations

import math
from pathlib import Path

from mill.config import Settings


def unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class FakeEmbeddings:
    def __init__(self, vec: list[float] | None = None) -> None:
        self.vec = vec or [1.0, 0.0, 0.0, 0.0]
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += len(texts)
        return [unit(self.vec) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return unit(self.vec)


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_text_pdf(path: Path, pages: list[str]) -> Path:
    """Write a minimal Letter-size PDF with one Helvetica text page per entry."""
    objects: list[bytes] = []
    page_ids = [4 + 2 * i for i in range(len(pages))]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
        b"/Encoding /WinAnsiEncoding >>"
    )
    for i, text in enumerate(pages):
        lines = [_pdf_escape(line) for line in text.splitlines() or [""]]
        ops = ["BT", "/F1 11 Tf", "14 TL", "72 720 Td"]
        ops += [f"({line}) Tj T*" for line in lines]
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {page_ids[i] + 1} 0 R >>".encode()
        )
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode()
            + stream
            + b"\nendstream"
        )
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


SYNTHETIC_PDF_PAGES = [
    "Controlling Electrical Hazards\n"
    "Scope\n"
    "De-energize circuits before work and verify absence of voltage.\n"
    "Use insulated tools rated for the system voltage.",
    "Lockout and Tagout\n"
    "Apply a personal lock to each energy isolating device.\n"
    "Attach a tag that names the worker and the date.",
    "Confined Spaces\n"
    "Test the atmosphere for oxygen, flammable gas and toxic vapors.\n"
    "Keep an attendant outside the space at all times.",
    "Ventilation\n"
    "Provide continuous forced-air ventilation during entry.\n"
    "Retest the atmosphere after any interruption.",
    "Rescue Planning\n"
    "Post rescue procedures at the entry point before work begins.\n"
    "Retrieval lines must be attached to a mechanical device.",
    "Records\n"
    "Keep cancelled entry permits for at least one year.\n"
    "Review the program annually with affected workers.",
]


def synthetic_pdf(path: Path, pages: int = 3) -> Path:
    return write_text_pdf(path, SYNTHETIC_PDF_PAGES[:pages])


def settings(root: Path, **kw) -> Settings:
    base = dict(
        openai_base_url="http://127.0.0.1:9/v1",
        openai_api_key="local",
        llm_model="test",
        embedding_model="fake-embed",
        raw_docs_dir=root / "raw",
        lance_dir=root / "lance",
        store_backend="lance",
        collection_name="corpus",
        top_k=5,
        min_cosine=0.0,
        chunk_size=400,
        chunk_overlap=50,
        llm_temperature=0.0,
        llm_max_tokens=128,
        llm_thinking_budget=None,
        context_window=2048,
        allow_external_calls=False,
        embedding_refresh=False,
        retrieve_max_per_source=0,
        language_packs=("en",),
        context_packs=("base", "industrial"),
    )
    base.update(kw)
    return Settings(**base)
