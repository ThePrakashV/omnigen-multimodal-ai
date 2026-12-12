from datetime import datetime

from pydantic import BaseModel

from src.schemas.assistant import TaskRead
from src.schemas.knowledge import FactRead
from src.schemas.model_registry import ModelRead


class ApprovalRead(BaseModel):
    id: str
    tool: str
    preview: str
    status: str
    seconds_left: int


class ApprovalList(BaseModel):
    items: list[ApprovalRead]


class SecurityStatus(BaseModel):
    mode: str
    max_total_chars: int
    chat_rate_max: int
    chat_rate_window_seconds: float
    approval_timeout_seconds: float
    approval_max_pending: int
    pending_approvals: int


class SecurityEventRead(BaseModel):
    id: int
    user_id: int | None
    kind: str
    action: str
    detail: str
    created_at: datetime


class EventList(BaseModel):
    items: list[SecurityEventRead]
    total: int


class AuditRead(BaseModel):
    id: int
    user_id: int | None
    action: str
    target: str
    detail: str
    created_at: datetime


class AuditList(BaseModel):
    items: list[AuditRead]


class ConsentState(BaseModel):
    purposes: dict[str, bool]


class ConsentUpdate(BaseModel):
    granted: bool


class PrivacyExport(BaseModel):
    events: list[SecurityEventRead]
    audit: list[AuditRead]
    consents: dict[str, bool]
    facts: list[FactRead]
    tasks: list[TaskRead]
    models: list[ModelRead]
    workflows: list[dict]
    workflow_runs: list[dict]
    task_runs: list[dict]
    simulations: list[dict]
    workspaces: dict


class PrivacyDeleteResult(BaseModel):
    events: int
    consents: int
    facts: int
    tasks: int
    models: int
    workflows: int
    task_runs: int
    simulations: int
    workspaces: int


class VoiceStatus(BaseModel):
    consent: bool
    enrolled: bool
    sample_count: int
    backend: str | None
    min_samples: int
    max_samples: int
    threshold: float
    experimental: bool


class VoiceVerifyResult(BaseModel):
    score: float
    match: bool
    threshold: float
    experimental: bool


class VoiceDeleteResult(BaseModel):
    deleted: bool