from datetime import datetime

from pydantic import BaseModel, Field

from src.workflows.spec import WorkflowSpec


class WorkflowSaveRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=300)
    spec: WorkflowSpec


class WorkflowInfo(BaseModel):
    id: int
    name: str
    description: str
    spec: WorkflowSpec
    updated_at: datetime


class ValidateRequest(BaseModel):
    spec: WorkflowSpec


class ProblemInfo(BaseModel):
    node_id: str | None
    message: str


class ValidateResponse(BaseModel):
    valid: bool
    problems: list[ProblemInfo]


class RunRequest(BaseModel):
    spec: WorkflowSpec
    inputs: dict[str, str] = Field(default_factory=dict, max_length=30)
    workflow_id: int | None = None


class NodeState(BaseModel):
    state: str
    output: str


class RunInfo(BaseModel):
    id: str
    workflow_id: int | None
    status: str
    nodes: dict[str, NodeState]
    outputs: dict[str, str]
    error: str
    started_at: datetime
    finished_at: datetime | None


class ToolChoice(BaseModel):
    name: str
    description: str


class TemplateInfo(BaseModel):
    id: str
    name: str
    description: str
    spec: WorkflowSpec


class Catalog(BaseModel):
    tools: list[ToolChoice]
    operators: list[str]
    templates: list[TemplateInfo]
    max_nodes: int
    timeout_seconds: int