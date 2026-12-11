from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.core.config import get_settings
from src.rag.extractor import Section


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int | None


def split_sections(sections: list[Section]) -> list[Chunk]:
    """Split text into overlapping chunks. A chunk never crosses a PDF page."""
    settings = get_settings()
    size = settings.rag_chunk_size
    overlap = min(settings.rag_chunk_overlap, size // 2)
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)

    chunks: list[Chunk] = []
    for section in sections:
        for piece in splitter.split_text(section.text):
            piece = piece.strip()
            if piece:
                chunks.append(Chunk(text=piece, page=section.page))
    return chunks