from typing import Literal

from pydantic import BaseModel, Field

CollabMode = Literal["review", "compare"]


class ModelChoice(BaseModel):
    provider: str = Field(min_length=1, max_length=20)
    # None = the model set in .env for this provider
    model: str | None = Field(default=None, max_length=100)


class CollabRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: CollabMode
    # review: [writer, reviewer]. compare: 2 or 3 models
    participants: list[ModelChoice] = Field(min_length=2, max_length=3)


class CollabStep(BaseModel):
    role: Literal["draft", "critique", "final", "answer"]
    provider: str
    model: str
    text: str
    error: str | None = None
    elapsed_ms: int = 0


class CollabResponse(BaseModel):
    run_id: str
    mode: CollabMode
    status: Literal["ok", "partial"]
    # Only review has one final answer; compare leaves the choice to the user
    answer: str | None = None
    steps: list[CollabStep]
    elapsed_ms: int = 0


class AvailableModel(BaseModel):
    provider: str
    model: str
    local: bool


class CollabStatus(BaseModel):
    models: list[AvailableModel]
    ollama_reachable: bool
    max_compare: int
    timeout_seconds: int