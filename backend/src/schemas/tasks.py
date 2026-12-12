from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from src.tasks.spec import TaskPlan

MAX_GOAL_CHARS = 1000


class TaskDraft(BaseModel):
    goal: str = Field(min_length=1, max_length=MAX_GOAL_CHARS)
    plan: TaskPlan = Field(default_factory=TaskPlan)

    @field_validator("goal")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Goal is empty")
        return value


class PlanUpdate(BaseModel):
    plan: TaskPlan


class ModelChoice(BaseModel):
    provider: str | None = Field(default=None, max_length=30)


class TaskInfo(BaseModel):
    id: str
    goal: str
    status: str
    plan: TaskPlan
    steps: dict[str, dict]
    verified: bool
    error: str
    created_at: datetime
    finished_at: datetime | None


class ToolInfo(BaseModel):
    name: str
    description: str
    needs_approval: bool


class WorkflowChoice(BaseModel):
    id: int
    name: str


class TaskCatalog(BaseModel):
    tools: list[ToolInfo]
    workflows: list[WorkflowChoice]
    max_steps: int