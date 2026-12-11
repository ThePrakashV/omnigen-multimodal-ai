from typing import Literal

from pydantic import BaseModel, Field


class AgentRunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    provider: str | None = None
    model: str | None = Field(default=None, max_length=100)
    max_steps: int = Field(default=5, ge=1, le=8)
    tools: list[str] | None = Field(default=None, max_length=10)


class AgentStep(BaseModel):
    step: int
    tool: str
    input: str
    output: str


class AgentRunResponse(BaseModel):
    run_id: str
    provider: str
    answer: str
    stopped: Literal["final", "max_steps", "fallback"]
    steps: list[AgentStep]
    elapsed_ms: int = 0


class ToolInfo(BaseModel):
    name: str
    description: str


class AgentStatus(BaseModel):
    tools: list[ToolInfo]
    default_max_steps: int
    max_steps_limit: int
    timeout_seconds: int