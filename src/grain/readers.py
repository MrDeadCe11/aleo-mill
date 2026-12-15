"""Document readers — stdlib + pypdf + optional Tesseract CLI (no new deps).

Every reader returns a list of `{"path", "page_number", "content"}` dicts
with 1-based `page_number` (page / chapter / slide / section) and empty items omitted.
"""

from __future__ import annotations

import csv
from html.parser import HTMLParser
import io
import posixpath
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import unquote
import xml.etree.ElementTree as ET
import zipfile

from pypdf import PdfReader

from grain.spans import normalize_source

TEXT_EXTENSIONS = frozenset({".txt", ".md"})
HTML_EXTENSIONS = frozenset({".html", ".htm", ".xhtml"})
CSV_EXTENSIONS = frozenset({".csv", ".tsv"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"})

SUPPORTED_EXTENSIONS = (
    frozenset({".pdf", ".epub", ".docx", ".pptx"})
    | TEXT_EXTENSIONS
    | HTML_EXTENSIONS
    | CSV_EXTENSIONS
    | IMAGE_EXTENSIONS
)


def _tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def _ocr_tools_available() -> bool:
    return shutil.which("pdftoppm") is not None and _tesseract_available()


def _tesseract_file(path: Path) -> str:
    result = subprocess.run(
        ["tesseract", str(path), "stdout", "-l", "eng"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _ocr_page(path: Path, page_number: int) -> str:
    """Rasterize one 1-based PDF page and read it with Tesseract."""
    with tempfile.TemporaryDirectory() as tmp:
        prefix = str(Path(tmp) / "page")
        subprocess.run(
            [
                "pdftoppm",
                "-f",
                str(page_number),
                "-l",
                str(page_number),
                "-png",
                "-r",
                "200",
                str(path),
                prefix,
            ],
            check=True,
            capture_output=True,
        )
        images = sorted(Path(tmp).glob("page*.png"))
        if not images:
            return ""
        return _tesseract_file(images[0])


def _page_image_count(page: object) -> int:
    try:
        images = getattr(page, "images", None)
        if images is not None:
            return len(list(images))
    except Exception:
        pass
    try:
        resources = page["/Resources"].get_object()  # type: ignore[index]
        xobject = resources.get("/XObject")
        if xobject is None:
            return 0
        xobject = xobject.get_object()
        return sum(
            1
            for key in xobject
            if xobject[key].get_object().get("/Subtype") == "/Image"
        )
    except Exception:
        return 0


def _page_needs_ocr(page: object, text: str) -> bool:
    """True for blank pages and mixed native+image pages with thin text."""
    stripped = text.strip()
    if not stripped:
        return True
    images = _page_image_count(page)
    if images <= 0:
        return False
    # Embedded images with little extractable text → rasterize + OCR.
    if len(stripped) < 120:
        return True
    try:
        box = page.mediabox  # type: ignore[attr-defined]
        area = float(box.width) * float(box.height)
        if area > 0 and (len(stripped) / area) < 0.00035:
            return True
    except Exception:
        pass
    return False


def read_pdf(path: Path) -> list[dict]:
    """Pages from one PDF. OCR blank pages and mixed native+image pages."""
    reader = PdfReader(str(path))
    source = normalize_source(path)
    pages = []
    ocr_available = _ocr_tools_available()
    warned = False
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        page_number = index + 1
        if _page_needs_ocr(page, text):
            if not ocr_available:
                if not text.strip():
                    if not warned:
                        print(f"skip ocr {path}: pdftoppm or tesseract not installed")
                        warned = True
                    continue
                # Keep thin native text when OCR tools are missing.
            else:
                try:
                    ocr_text = _ocr_page(path, page_number)
                except (OSError, subprocess.CalledProcessError) as exc:
                    print(f"skip ocr {path} page {page_number}: {exc}")
                    ocr_text = ""
                if ocr_text.strip():
                    # Prefer OCR when native extract was empty/thin on image pages.
                    if not text.strip() or len(ocr_text.strip()) >= len(text.strip()):
                        text = ocr_text
                    else:
                        text = f"{text.rstrip()}\n\n{ocr_text.strip()}"
        if not text.strip():
            continue
        pages.append({
            "path": source,
            "page_number": page_number,
            "content": text,
        })
    return pages


def read_text(path: Path) -> list[dict]:
    """Plain text or Markdown (.txt, .md)."""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [{"path": normalize_source(path), "page_number": 1, "content": text}]


_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "blockquote",
        "li",
        "tr",
        "br",
        "hr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
    }
)
_SKIP_TAGS = frozenset({"script", "style", "head"})


class _XHTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._chunks.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._chunks.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def text(self) -> str:
        raw = "".join(self._chunks)
        paragraphs = [
            re.sub(r"[ \t]+", " ", part).strip()
            for part in re.split(r"\n{2,}", raw)
        ]
        return "\n\n".join(p for p in paragraphs if p)


def _xhtml_to_text(raw: str) -> str:
    parser = _XHTMLTextExtractor()
    parser.feed(raw)
    parser.close()
    return parser.text()


def read_html(path: Path) -> list[dict]:
    """HTML/XHTML document (.html, .htm, .xhtml)."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    text = _xhtml_to_text(raw)
    if not text:
        return []
    return [{"path": normalize_source(path), "page_number": 1, "content": text}]


def _epub_spine_members(zf: zipfile.ZipFile) -> list[str]:
    names = set(zf.namelist())
    opf_path: str | None = None
    if "META-INF/container.xml" in names:
        try:
            root = ET.fromstring(zf.read("META-INF/container.xml"))
            for elem in root.iter():
                if elem.tag.endswith("rootfile") and elem.attrib.get("full-path"):
                    opf_path = elem.attrib["full-path"]
                    break
        except ET.ParseError:
            opf_path = None
    if opf_path is None:
        opf_path = next((n for n in sorted(names) if n.lower().endswith(".opf")), None)

    members: list[str] = []
    if opf_path and opf_path in names:
        try:
            opf = ET.fromstring(zf.read(opf_path))
            opf_dir = posixpath.dirname(opf_path)
            manifest: dict[str, tuple[str, str]] = {}
            for elem in opf.iter():
                if elem.tag.endswith("item"):
                    item_id = elem.attrib.get("id")
                    href = elem.attrib.get("href")
                    media = elem.attrib.get("media-type", "")
                    if item_id and href:
                        manifest[item_id] = (href, media)
            for elem in opf.iter():
                if elem.tag.endswith("itemref"):
                    idref = elem.attrib.get("idref")
                    if not idref or idref not in manifest:
                        continue
                    href, media = manifest[idref]
                    if media and "html" not in media and "xml" not in media:
                        continue
                    rel = unquote(href.split("#", 1)[0])
                    member = posixpath.normpath(posixpath.join(opf_dir, rel)).lstrip("/")
                    if member in names and member not in members:
                        members.append(member)
        except ET.ParseError:
            members = []

    if not members:
        members = sorted(
            n for n in names if n.lower().endswith((".xhtml", ".html", ".htm"))
        )
    return members


def read_epub(path: Path) -> list[dict]:
    """Chapters from one EPUB. `page_number` is the 1-based spine chapter index."""
    source = normalize_source(path)
    pages: list[dict] = []
    with zipfile.ZipFile(path, "r") as zf:
        for chapter_num, member in enumerate(_epub_spine_members(zf), 1):
            raw = zf.read(member).decode("utf-8", errors="replace")
            text = _xhtml_to_text(raw)
            if not text:
                continue
            pages.append({
                "path": source,
                "page_number": chapter_num,
                "content": text,
            })
    return pages


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_text(elem: ET.Element, text_tag_suffix: str) -> str:
    """Collect text nodes, skipping tracked deletions (`w:del` / `w:moveFrom`)."""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        if _local_tag(node.tag) in {"del", "moveFrom"}:
            return
        if node.tag.endswith(text_tag_suffix) and node.text:
            parts.append(node.text)
        for child in node:
            walk(child)

    walk(elem)
    return "".join(parts).strip()


def read_docx(path: Path) -> list[dict]:
    """Paragraphs and table rows from a .docx Word file (word/document.xml)."""
    source = normalize_source(path)
    blocks: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return []
        root = ET.fromstring(zf.read("word/document.xml"))
        body = next((el for el in root if el.tag.endswith("}body") or el.tag == "body"), root)
        for child in body:
            tag = _local_tag(child.tag)
            if tag == "p":
                line = _xml_text(child, "}t")
                if line:
                    blocks.append(line)
            elif tag == "tbl":
                for row in child:
                    if _local_tag(row.tag) != "tr":
                        continue
                    cells = [
                        _xml_text(cell, "}t")
                        for cell in row
                        if _local_tag(cell.tag) == "tc"
                    ]
                    row_text = " | ".join(c for c in cells if c)
                    if row_text:
                        blocks.append(row_text)
    content = "\n\n".join(blocks).strip()
    if not content:
        return []
    return [{"path": source, "page_number": 1, "content": content}]


def _slide_sort_key(name: str) -> tuple[int, str]:
    match = re.search(r"slide(\d+)\.xml$", name, re.IGNORECASE)
    return (int(match.group(1)) if match else 0, name)


def read_pptx(path: Path) -> list[dict]:
    """Slides from a .pptx deck. `page_number` is the 1-based slide index."""
    source = normalize_source(path)
    pages: list[dict] = []
    with zipfile.ZipFile(path, "r") as zf:
        slides = sorted(
            (
                n
                for n in zf.namelist()
                if re.match(r"^ppt/slides/slide\d+\.xml$", n, re.IGNORECASE)
            ),
            key=_slide_sort_key,
        )
        for slide_num, member in enumerate(slides, 1):
            root = ET.fromstring(zf.read(member))
            paragraphs: list[str] = []
            for elem in root.iter():
                if elem.tag.rsplit("}", 1)[-1] == "p":
                    line = _xml_text(elem, "}t")
                    if line:
                        paragraphs.append(line)
            content = "\n\n".join(paragraphs).strip()
            if not content:
                continue
            pages.append({
                "path": source,
                "page_number": slide_num,
                "content": content,
            })
    return pages


def read_csv(path: Path) -> list[dict]:
    """CSV/TSV rendered as key: value blocks so every chunk retains column headers."""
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


def read_image(path: Path) -> list[dict]:
    """OCR a standalone image (.png, .jpg, .jpeg, .tif, .tiff, .webp) with Tesseract."""
    if not _tesseract_available():
        print(f"skip ocr {path}: tesseract not installed")
        return []
    try:
        text = _tesseract_file(path).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"skip ocr {path}: {exc}")
        return []
    if not text:
        return []
    return [{"path": normalize_source(path), "page_number": 1, "content": text}]


def read_document(path: Path) -> list[dict]:
    """Dispatch document extraction by file extension."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return read_pdf(path)
    if ext == ".epub":
        return read_epub(path)
    if ext in TEXT_EXTENSIONS:
        return read_text(path)
    if ext in HTML_EXTENSIONS:
        return read_html(path)
    if ext == ".docx":
        return read_docx(path)
    if ext == ".pptx":
        return read_pptx(path)
    if ext in CSV_EXTENSIONS:
        return read_csv(path)
    if ext in IMAGE_EXTENSIONS:
        return read_image(path)
    raise ValueError(f"Unsupported document type: {path.suffix}")
