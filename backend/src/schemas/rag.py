from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class DocumentRead(BaseModel):
    id: str
    filename: str
    file_type: str
    size_bytes: int
    status: Literal["processing", "ready", "failed"]
    error: str | None = None
    chunks: int = 0
    created_at: datetime


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    doc_ids: list[str] | None = Field(default=None, max_length=20)
    provider: str | None = None
    model: str | None = Field(default=None, max_length=100)


class SourceRead(BaseModel):
    doc_id: str
    filename: str
    page: int | None = None
    score: float
    snippet: str


class AskResponse(BaseModel):
    provider: str
    answer: str
    sources: list[SourceRead]