"""The workflow format (Phase 30A). The frontend editor saves and sends exactly this shape."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_NODES = 30
MAX_EDGES = 60
MAX_CONFIG_TEXT = 4000

NodeType = Literal["input", "output", "template", "condition", "llm", "agent", "tool"]
Port = Literal["out", "true", "false"]

NODE_ID_PATTERN = r"^[A-Za-z][A-Za-z0-9_]{0,29}$"


class Position(BaseModel):
    x: float = Field(default=0.0, ge=-100_000, le=100_000)
    y: float = Field(default=0.0, ge=-100_000, le=100_000)


class Node(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=NODE_ID_PATTERN)
    type: NodeType
    label: str = Field(default="", max_length=60)
    position: Position = Field(default_factory=Position)
    config: dict[str, str | int | float | bool] = Field(default_factory=dict, max_length=10)


class Edge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(pattern=NODE_ID_PATTERN)
    target: str = Field(pattern=NODE_ID_PATTERN)
    # "true" / "false" are the two exits of a condition node
    port: Port = "out"


class WorkflowSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nodes: list[Node] = Field(default_factory=list, max_length=MAX_NODES)
    edges: list[Edge] = Field(default_factory=list, max_length=MAX_EDGES)