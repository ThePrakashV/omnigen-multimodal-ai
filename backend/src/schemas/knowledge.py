from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

FactStatus = Literal["pending", "approved", "rejected", "superseded"]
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

class FactUpdate(BaseModel):
    """Only the fields that are sent are changed."""

    subject: str | None = Field(default=None, max_length=100)
    predicate: str | None = Field(default=None, max_length=30)
    object: str | None = Field(default=None, max_length=100)
    object_type: str | None = Field(default=None, max_length=20)


class EntityRead(BaseModel):
    id: int
    name: str
    type: str


class EntityList(BaseModel):
    items: list[EntityRead]


class GraphView(BaseModel):
    center: EntityRead
    nodes: list[EntityRead]
    edges: list[FactRead]
    truncated: bool


class Conflict(BaseModel):
    subject: str
    predicate: str
    facts: list[FactRead]


class ConflictList(BaseModel):
    items: list[Conflict]


class ResolveResult(BaseModel):
    kept: FactRead
    superseded: list[int]