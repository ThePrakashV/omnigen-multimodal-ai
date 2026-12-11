from typing import Any, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- rules
class RuleIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    if_all: list[str] = Field(min_length=1, max_length=10)
    then: str = Field(min_length=1, max_length=200)


class RulesRunRequest(BaseModel):
    rules: list[RuleIn] = Field(min_length=1, max_length=200)
    facts: list[str] = Field(default_factory=list, max_length=500)
    explain: list[str] = Field(default_factory=list, max_length=10)


class StepOut(BaseModel):
    rule: str
    derived: str
    because: list[str]


class RulesRunResponse(BaseModel):
    facts: list[str]
    derived: list[str]
    steps: list[StepOut]
    rounds: int
    explanations: dict[str, list[StepOut]]
    not_found: list[str]


# ----------------------------------------------------------------- plan
class ActionIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    requires: list[str] = Field(default_factory=list, max_length=20)
    adds: list[str] = Field(default_factory=list, max_length=20)
    removes: list[str] = Field(default_factory=list, max_length=20)


class PlanRequest(BaseModel):
    start: list[str] = Field(default_factory=list, max_length=500)
    goal: list[str] = Field(min_length=1, max_length=50)
    actions: list[ActionIn] = Field(default_factory=list, max_length=100)
    max_depth: int = Field(default=12, ge=1, le=20)


class PlanResponse(BaseModel):
    found: bool
    reason: Literal["goal_already_met", "found", "no_plan", "limit_reached"]
    steps: list[str]
    nodes_explored: int


# ------------------------------------------------------------- schedule
class TaskIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    duration: int = Field(ge=1, le=100000)
    after: list[str] = Field(default_factory=list, max_length=50)


class ScheduleRequest(BaseModel):
    tasks: list[TaskIn] = Field(min_length=1, max_length=200)
    deadline: int | None = Field(default=None, ge=1, le=10000000)


class ScheduleItemOut(BaseModel):
    name: str
    start: int
    end: int


class ScheduleResponse(BaseModel):
    items: list[ScheduleItemOut]
    total: int
    critical_path: list[str]
    meets_deadline: bool | None


# --------------------------------------------------------------- decide
class CriterionIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    weight: float
    higher_is_better: bool = True


class DecideRequest(BaseModel):
    options: dict[str, dict[str, float]] = Field(min_length=1, max_length=20)
    criteria: list[CriterionIn] = Field(min_length=1, max_length=10)


class OptionScoreOut(BaseModel):
    name: str
    score: float
    breakdown: dict[str, float]


class DecideResponse(BaseModel):
    ranking: list[OptionScoreOut]
    best: str
    margin: float | None
    tie: bool


# ---------------------------------------------------------------- solve
class SolveRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    provider: str | None = None
    model: str | None = Field(default=None, max_length=100)


class SolveResponse(BaseModel):
    kind: Literal["rules", "plan", "schedule", "decide"]
    problem: dict[str, Any]
    result: dict[str, Any]
    summary: str
    provider: str
    attempts: int
    elapsed_ms: int


class ReasoningStatus(BaseModel):
    engines: list[str]
    solver_kinds: list[str]
    limits: dict[str, int]