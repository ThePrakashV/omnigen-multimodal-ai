import io
import logging
from dataclasses import dataclass
from pathlib import Path

import docx  # package name: python-docx
from pypdf import PdfReader

from src.core.exceptions import BadRequestError

logger = logging.getLogger("omnigen.rag.extract")

ALLOWED_TYPES = {".pdf": "pdf", ".txt": "txt", ".docx": "docx"}


@dataclass(frozen=True)
class Section:
    """A piece of extracted text. page is set for PDFs, None otherwise."""

    page: int | None
    text: str


def detect_type(filename: str) -> str:
    """Decide the file type from the extension (whitelist only)."""
    extension = Path(filename).suffix.lower()
    file_type = ALLOWED_TYPES.get(extension)
    if file_type is None:
        raise BadRequestError(
            "Unsupported file type. Allowed: .pdf, .txt, .docx",
            details={"allowed": sorted(ALLOWED_TYPES)},
        )
    return file_type


def check_signature(data: bytes, file_type: str) -> None:
    """Cheap content check, so a renamed .exe cannot pass as a .pdf."""
    if file_type == "pdf" and b"%PDF-" not in data[:1024]:
        raise BadRequestError("File content is not a PDF")
    if file_type == "docx" and data[:2] != b"PK":
        raise BadRequestError("File content is not a DOCX")
    if file_type == "txt" and b"\x00" in data[:4096]:
        raise BadRequestError("File content is not plain text")


def _extract_pdf(data: bytes) -> list[Section]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise BadRequestError("Password-protected PDFs are not supported")
        sections: list[Section] = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                sections.append(Section(page=number, text=text))
        return sections
    except BadRequestError:
        raise
    except Exception:
        logger.warning("PDF read failed", exc_info=True)
        raise BadRequestError("Could not read this PDF (corrupt or unsupported)")


def _extract_docx(data: bytes) -> list[Section]:
    try:
        document = docx.Document(io.BytesIO(data))
        parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        # Tables are appended after the paragraphs (original order is not kept)
        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        text = "\n".join(parts)
        return [Section(page=None, text=text)] if text.strip() else []
    except Exception:
        logger.warning("DOCX read failed", exc_info=True)
        raise BadRequestError("Could not read this DOCX (corrupt or unsupported)")


def _extract_txt(data: bytes) -> list[Section]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise BadRequestError("Text files must be UTF-8 encoded")
    return [Section(page=None, text=text)] if text.strip() else []


def extract_sections(data: bytes, file_type: str) -> list[Section]:
    """Return the readable text of a document. Raises BadRequestError if there is none."""
    if file_type == "pdf":
        sections = _extract_pdf(data)
    elif file_type == "docx":
        sections = _extract_docx(data)
    elif file_type == "txt":
        sections = _extract_txt(data)
    else:
        raise BadRequestError("Unsupported file type")

    if not sections:
        raise BadRequestError(
            "No readable text found (scanned PDFs need OCR, which is not supported yet)"
        )
    return sections