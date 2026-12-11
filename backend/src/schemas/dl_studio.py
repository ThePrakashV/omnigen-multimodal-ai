"""Request bodies of the Deep Learning Studio routes (Phase 24D).

The two settings objects are checked strictly by ModelSpec.from_dict and
TrainConfig.from_dict (allowlists, ranges), so they are plain dicts here.
"""
from pydantic import BaseModel, ConfigDict


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: dict
    training: dict