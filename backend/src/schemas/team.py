from typing import Literal

from pydantic import BaseModel, Field

from src.schemas.agents import AgentStep, ToolInfo


class TeamRunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    provider: str | None = None
    model: str | None = Field(default=None, max_length=100)
    max_rounds: int = Field(default=2, ge=1, le=3)
    researcher_steps: int = Field(default=3, ge=1, le=5)


class TraceItem(BaseModel):
    round: int
    agent: Literal["supervisor", "researcher", "writer"]
    detail: str


class TeamRunResponse(BaseModel):
    run_id: str
    provider: str
    answer: str
    stopped: Literal["final", "max_rounds", "fallback"]
    trace: list[TraceItem]
    steps: list[AgentStep]
    elapsed_ms: int = 0


class TeamStatus(BaseModel):
    agents: list[ToolInfo]
    tools: list[ToolInfo]
    default_max_rounds: int
    max_rounds_limit: int
    default_researcher_steps: int
    researcher_steps_limit: int
    timeout_seconds: int