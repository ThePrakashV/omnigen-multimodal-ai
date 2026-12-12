"""The task plan format (Phase 33A). The planner, the API and the page use this shape."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_STEPS = 10
MAX_STEP_INPUT = 4000

StepKind = Literal["tool", "llm", "agent", "workflow"]
CheckKind = Literal["none", "contains", "not_contains", "is_number"]

STEP_ID_PATTERN = r"^[A-Za-z][A-Za-z0-9_]{0,29}$"


class Check(BaseModel):
    """How a result is verified. Plain rules, never a model's own claim."""

    model_config = ConfigDict(extra="forbid")

    kind: CheckKind = "none"
    value: str = Field(default="", max_length=200)


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=STEP_ID_PATTERN)
    title: str = Field(default="", max_length=120)
    kind: StepKind
    tool: str = Field(default="", max_length=100)
    workflow_id: int | None = Field(default=None, ge=1, le=2_147_483_647)
    # Tool input or prompt. {{step_id}} = the output of an earlier step
    input: str = Field(default="", max_length=MAX_STEP_INPUT)
    depends_on: list[str] = Field(default_factory=list, max_length=MAX_STEPS)
    check: Check = Field(default_factory=Check)


class TaskPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[Step] = Field(default_factory=list, max_length=MAX_STEPS)