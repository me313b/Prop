"""
Source ingestion: turn uploaded or downloaded files into usable text and extracted assets.

The parsers are best-effort and degrade gracefully. Missing optional libraries return
clear markers rather than crashing the app. PDF/PPTX embedded images are extracted into
project-local asset folders when PyMuPDF / python-pptx are available.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

SUPPORTED_SOURCE_SUFFIXES = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".xls", ".csv", ".tsv",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".txt", ".md",
}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_supported_source_file(path: Path) -> bool:
    p = Path(path)
    return p.is_file() and p.suffix.lower() in SUPPORTED_SOURCE_SUFFIXES


def iter_source_files(folder: Path, recursive: bool = False) -> list[Path]:
    root = Path(folder).expanduser()
    if not root.exists() or not root.is_dir():
        return []
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in root.glob(pattern) if is_supported_source_file(p))


def kind_from_name(name: str) -> str:
    n = name.lower()
    if n.endswith(".pdf"):
        return "paper"
    if n.endswith((".docx", ".pptx")):
        return "document"
    if n.endswith((".xlsx", ".xls", ".csv", ".tsv")):
        return "data"
    if n.endswith(tuple(IMAGE_SUFFIXES)):
        return "image"
    return "document"


def _extract_docx(path: Path) -> str:
    try:
        from docx import Document
    except ImportError:
        return "[docx-not-installed]"
    doc = Document(str(path))
    parts: list[str] = []
    for para in doc.paragraphs:
        t = para.text.strip()
        if t:
            parts.append(t)
    for table in doc.tables:
        for row in table.rows:
            row_parts = []
            for cell in row.cells:
                cell_text = " ".join(
                    par.text.strip() for par in cell.paragraphs if par.text.strip()
                )
                if cell_text:
                    row_parts.append(cell_text)
            if row_parts:
                parts.append(" | ".join(row_parts))
    for section in doc.sections:
        for hdr in (section.header, section.footer):
            if hdr:
                for para in hdr.paragraphs:
                    t = para.text.strip()
                    if t:
                        parts.append(t)
    return "\n".join(parts)


def _extract_pptx(path: Path) -> str:
    try:
        from pptx import Presentation
    except ImportError:
        return "[python-pptx-not-installed]"
    prs = Presentation(str(path))
    parts: list[str] = []
    for i, slide in enumerate(prs.slides, start=1):
        slide_parts = []
        for shape in slide.shapes:
            txt = getattr(shape, "text", "")
            if txt and txt.strip():
                slide_parts.append(txt.strip())
            if getattr(shape, "has_table", False):
                try:
                    for row in shape.table.rows:
                        cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                        if cells:
                            slide_parts.append(" | ".join(cells))
                except Exception:
                    pass
        if slide_parts:
            parts.append(f"--- Slide {i} ---\n" + "\n".join(slide_parts))
    return "\n\n".join(parts)


def extract_text(path: Path) -> str:
    p = Path(path)
    n = p.name.lower()
    try:
        if n.endswith(".pdf"):
            try:
                from pypdf import PdfReader
            except ImportError:
                return "[pypdf-not-installed]"
            reader = PdfReader(str(p))
            return "\n".join((pg.extract_text() or "") for pg in reader.pages)
        if n.endswith(".docx"):
            return _extract_docx(p)
        if n.endswith(".pptx"):
            return _extract_pptx(p)
        if n.endswith((".xlsx", ".xls", ".csv", ".tsv")):
            import pandas as pd
            if n.endswith((".csv", ".tsv")):
                df = pd.read_csv(p, sep=None, engine="python", nrows=200)
            else:
                df = pd.read_excel(p, nrows=200)
            return df.to_string(max_rows=120)
        if n.endswith(tuple(IMAGE_SUFFIXES)):
            return ""  # image: no text by default
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        return f"[could not extract text: {e}]"


def extract_embedded_images(path: Path, output_dir: Path, max_images: int = 80) -> list[Path]:
    """Extract embedded images from PDFs and PPTX files.

    Returns project-local image paths. If optional libraries are missing or no images
    are present, returns an empty list rather than failing the source import.
    """
    p = Path(path)
    n = p.name.lower()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if n.endswith(".pdf"):
        try:
            import fitz  # PyMuPDF
        except ImportError:
            return []
        try:
            doc = fitz.open(str(p))
            for page_i in range(len(doc)):
                for img_i, img in enumerate(doc.get_page_images(page_i, full=True), start=1):
                    if len(saved) >= max_images:
                        return saved
                    xref = img[0]
                    base = doc.extract_image(xref)
                    data = base.get("image", b"")
                    ext = base.get("ext", "png") or "png"
                    if not data:
                        continue
                    out = output_dir / f"{p.stem}_p{page_i+1}_img{img_i}.{ext}"
                    out.write_bytes(data)
                    saved.append(out)
        except Exception:
            return saved
        return saved

    if n.endswith(".pptx"):
        try:
            from pptx import Presentation
        except ImportError:
            return []
        try:
            prs = Presentation(str(p))
            for slide_i, slide in enumerate(prs.slides, start=1):
                for shape_i, shape in enumerate(slide.shapes, start=1):
                    if len(saved) >= max_images:
                        return saved
                    if getattr(shape, "shape_type", None) == 13:  # MSO_SHAPE_TYPE.PICTURE
                        try:
                            blob = shape.image.blob
                            ext = shape.image.ext or "png"
                            out = output_dir / f"{p.stem}_s{slide_i}_img{shape_i}.{ext}"
                            out.write_bytes(blob)
                            saved.append(out)
                        except Exception:
                            pass
        except Exception:
            return saved
        return saved

    return []
