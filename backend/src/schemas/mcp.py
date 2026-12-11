from typing import Any

from pydantic import BaseModel, Field


class McpToolInfo(BaseModel):
    name: str
    agent_name: str
    description: str


class McpServerInfo(BaseModel):
    name: str
    available: bool
    error: str | None = None
    tools: list[McpToolInfo] = []


class McpStatus(BaseModel):
    servers: list[McpServerInfo]
    call_timeout_seconds: int


class McpCallRequest(BaseModel):
    server: str = Field(default="local", min_length=1, max_length=50)
    tool: str = Field(min_length=1, max_length=100)
    arguments: dict[str, Any] = Field(default_factory=dict)


class McpCallResponse(BaseModel):
    server: str
    tool: str
    output: str
    elapsed_ms: int = 0