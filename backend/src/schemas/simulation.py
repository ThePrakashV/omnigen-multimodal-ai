from datetime import datetime

from pydantic import BaseModel, Field

from src.simulation.spec import Experiment


class RunRequest(BaseModel):
    experiment: Experiment
    provider: str | None = Field(default=None, max_length=30)


class SimulationInfo(BaseModel):
    id: str
    status: str
    config: dict
    result: dict
    error: str
    created_at: datetime
    finished_at: datetime | None


class SimulationCatalog(BaseModel):
    note: str
    metrics: dict[str, list[str]]


class ExportedDataset(BaseModel):
    dataset_id: str
    name: str