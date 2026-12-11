from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

MAX_PROMPT_CHARS = 500

Prompt = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_PROMPT_CHARS)
]
NegativePrompt = Annotated[
    str, StringConstraints(strip_whitespace=True, max_length=MAX_PROMPT_CHARS)
]


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


class ImageGenerateRequest(BaseModel):
    prompt: Prompt
    negative_prompt: NegativePrompt = ""
    # Exact limits (multiple of 64, min/max) come from settings and are checked in the route
    width: int = Field(default=512, ge=64, le=2048)
    height: int = Field(default=512, ge=64, le=2048)
    steps: int | None = Field(default=None, ge=1, le=100)
    cfg: float | None = Field(default=None, ge=0.0, le=20.0)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)


class ImageJobRead(BaseModel):
    job_id: str
    status: JobStatus
    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    cfg: float
    seed: int
    step: int
    max_steps: int
    elapsed_ms: int | None
    error_code: str | None
    error: str | None
    created_at: float
    finished_at: float | None
    image_url: str | None


class ImageJobList(BaseModel):
    count: int
    jobs: list[ImageJobRead]


class ImageEngineStatus(BaseModel):
    base_url: str
    reachable: bool
    checkpoint: str
    checkpoint_available: bool
    message: str