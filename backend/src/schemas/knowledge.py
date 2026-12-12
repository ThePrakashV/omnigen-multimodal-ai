from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

FactStatus = Literal["pending", "approved", "rejected"]
SourceType = Literal["memory", "document"]


class ExtractRequest(BaseModel):
    source_type: SourceType
    # document: required. memory: leave empty to read all your memories
    source_id: str | None = Field(default=None, max_length=40)
    offset: int = Field(default=0, ge=0, le=100_000)


class JobStatus(BaseModel):
    status: Literal["idle", "running", "finished", "failed"]
    source_type: SourceType | None = None
    source_id: str | None = None
    total: int
    done: int
    added: int
    skipped: int
    failed: int
    next_offset: int | None = None
    message: str = ""


class SourceRef(BaseModel):
    source_type: SourceType
    source_id: str
    snippet: str


class FactRead(BaseModel):
    id: int
    subject: str
    subject_type: str
    predicate: str
    object: str
    object_type: str
    status: FactStatus
    created_at: datetime
    sources: list[SourceRef]


class FactList(BaseModel):
    items: list[FactRead]
    total: int