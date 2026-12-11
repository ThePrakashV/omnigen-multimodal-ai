"""Request bodies of the ML Lab routes (Phase 23E).

The two settings objects are checked strictly by PreprocessConfig.from_dict and
TrainConfig.from_dict (allowlists, ranges), so they are plain dicts here.
"""
from pydantic import BaseModel, ConfigDict, Field


class PreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=64)
    preprocess: dict


class JobRequest(PreviewRequest):
    training: dict