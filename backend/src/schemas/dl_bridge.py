"""Request bodies of the ML Lab bridge routes (Phase 24G).

The preprocessing, model and training settings are checked strictly by the ML Lab and the
studio themselves (allowlists, ranges), so they are plain dicts here.
"""
from pydantic import BaseModel, ConfigDict, Field


class MlLabJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=64)
    preprocess: dict
    model: dict
    training: dict
    test_size: float | None = None
    random_state: int | None = None


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    algorithms: list[str] = Field(min_length=1, max_length=3)