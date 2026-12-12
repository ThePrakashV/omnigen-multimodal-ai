from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Stage = Literal["none", "staging", "production", "archived"]


class RegisterRequest(BaseModel):
    job_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=300)
    note: str = Field(default="", max_length=300)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        value = value.strip()
        if not value or not value.isprintable():
            raise ValueError("Name is empty or has control characters")
        return value


class ModelUpdate(BaseModel):
    description: str = Field(max_length=300)


class StageUpdate(BaseModel):
    stage: Stage


class VersionRead(BaseModel):
    version: int
    stage: Stage
    job_id: str
    arch: str
    dataset: str
    metrics: dict[str, float]
    onnx_passed: bool
    # kind -> size in bytes (None: there is no such file)
    files: dict[str, int | None]
    onnx_sha256: str | None
    note: str
    created_at: datetime
    stage_changed_at: datetime | None


class ModelRead(BaseModel):
    id: int
    name: str
    description: str
    created_at: datetime
    updated_at: datetime
    versions: list[VersionRead]


class ExportOption(BaseModel):
    job_id: str
    created_at: float
    arch: str
    dataset: str
    metrics: dict[str, float]
    onnx_passed: bool


class VerifyResult(BaseModel):
    ok: bool
    files: dict[str, bool]