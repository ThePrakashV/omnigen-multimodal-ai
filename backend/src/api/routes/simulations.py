"""Simulation Laboratory API (Phase 35)."""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Response

from src.agents.graph import AgentEngine, get_agent_engine
from src.api.deps import get_current_user
from src.core.exceptions import BadRequestError, ConflictError
from src.llm.registry import get_provider
from src.ml_lab.datasets import DatasetStore, get_dataset_store
from src.models.user import User
from src.rag.embedder import Embedder, get_embedder
from src.schemas.chat import ChatMessage
from src.schemas.simulation import (
    ExportedDataset,
    RunRequest,
    SimulationCatalog,
    SimulationInfo,
)
from src.security.guard import screen_chat
from src.simulation import export, store
from src.simulation.executor import SimulationExecutor, get_simulation_executor
from src.simulation.spec import METRICS, SIMULATED_NOTE, Experiment

router = APIRouter(
    prefix="/simulations", tags=["Simulations"], dependencies=[Depends(get_current_user)]
)
RunId = Annotated[str, Path(min_length=1, max_length=32)]


def _settle(run: dict, executor: SimulationExecutor, user_id: int) -> dict:
    """A run that says "running" but has no task was cut off by a server restart."""
    if run["status"] != "running" or executor.is_active(run["id"]):
        return run
    fresh = store.get(user_id, run["id"])
    if fresh["status"] != "running":
        return fresh
    store.finish(run["id"], "failed", {}, "The server restarted during this run")
    return store.get(user_id, run["id"])


async def _start(experiment: Experiment, provider_name: str | None, user_id: int,
                 engine: AgentEngine, embedder: Embedder,
                 executor: SimulationExecutor) -> dict:
    agent_args = None
    if experiment.scenario.kind == "agent":
        # Phase 26: the questions reach a model, so they are checked like chat messages
        screen_chat(
            [ChatMessage(role="user", content=q.question) for q in experiment.scenario.questions],
            user_id,
        )
        agent_args = (engine, get_provider(provider_name), embedder)
    return await executor.start(user_id, experiment, agent_args)


@router.get("/catalog", response_model=SimulationCatalog)
async def catalog() -> dict:
    return {"note": SIMULATED_NOTE, "metrics": {k: list(v) for k, v in METRICS.items()}}


@router.get("", response_model=list[SimulationInfo])
async def list_runs(
    user: User = Depends(get_current_user),
    executor: SimulationExecutor = Depends(get_simulation_executor),
) -> list[dict]:
    runs = await asyncio.to_thread(store.list_all, user.id)
    return [_settle(r, executor, user.id) for r in runs]


@router.post("", response_model=SimulationInfo, status_code=202)
async def start_run(
    body: RunRequest,
    user: User = Depends(get_current_user),
    engine: AgentEngine = Depends(get_agent_engine),
    embedder: Embedder = Depends(get_embedder),
    executor: SimulationExecutor = Depends(get_simulation_executor),
) -> dict:
    return await _start(body.experiment, body.provider, user.id, engine, embedder, executor)


@router.post("/{run_id}/rerun", response_model=SimulationInfo, status_code=202)
async def rerun(
    run_id: RunId,
    user: User = Depends(get_current_user),
    engine: AgentEngine = Depends(get_agent_engine),
    embedder: Embedder = Depends(get_embedder),
    executor: SimulationExecutor = Depends(get_simulation_executor),
) -> dict:
    """The same settings and seed again: the fingerprint should be the same."""
    saved = store.get(user.id, run_id)
    experiment = Experiment.model_validate(saved["config"])
    return await _start(experiment, None, user.id, engine, embedder, executor)


@router.get("/{run_id}", response_model=SimulationInfo)
async def get_run(
    run_id: RunId,
    user: User = Depends(get_current_user),
    executor: SimulationExecutor = Depends(get_simulation_executor),
) -> dict:
    run = await asyncio.to_thread(store.get, user.id, run_id)
    return _settle(run, executor, user.id)


@router.post("/{run_id}/cancel", response_model=SimulationInfo)
async def cancel_run(
    run_id: RunId,
    user: User = Depends(get_current_user),
    executor: SimulationExecutor = Depends(get_simulation_executor),
) -> dict:
    store.get(user.id, run_id)  # owner check
    await executor.cancel(run_id)
    return store.get(user.id, run_id)


def _finished(user_id: int, run_id: str) -> dict:
    run = store.get(user_id, run_id)
    if run["status"] != "done":
        raise BadRequestError("Only a finished simulation can be exported")
    return run


@router.post("/{run_id}/export-ml", response_model=ExportedDataset, status_code=201)
async def export_to_ml_lab(
    run_id: RunId,
    user: User = Depends(get_current_user),
    datasets: DatasetStore = Depends(get_dataset_store),
) -> dict:
    run = _finished(user.id, run_id)
    data = export.to_csv(run["result"]["table"])
    name = f"simulated_{run['config']['scenario']['kind']}_{run_id[:8]}.csv"
    meta = await asyncio.to_thread(datasets.save, user.id, name, data)
    return {"dataset_id": meta["id"], "name": meta["name"]}


@router.post("/{run_id}/export-mlflow", status_code=204)
async def export_to_mlflow(run_id: RunId, user: User = Depends(get_current_user)) -> Response:
    await asyncio.to_thread(export.to_mlflow, _finished(user.id, run_id))
    return Response(status_code=204)


@router.delete("/{run_id}", status_code=204)
async def delete_run(
    run_id: RunId,
    user: User = Depends(get_current_user),
    executor: SimulationExecutor = Depends(get_simulation_executor),
) -> Response:
    store.get(user.id, run_id)  # owner check
    if executor.is_active(run_id):
        raise ConflictError("Cancel the simulation before deleting it")
    await asyncio.to_thread(store.remove, user.id, run_id)
    return Response(status_code=204)