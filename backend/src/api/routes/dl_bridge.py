"""ML Lab bridge routes of the Deep Learning Studio (Phase 24G).

Train the studio's ANN on a table that was uploaded to the ML Lab (Phase 23), then compare it
with scikit-learn models on the very same rows. Every route needs a login and works only on
the caller's own tables and jobs. The job itself is an ordinary studio job, so it shares the
queue, the live dl_* frames, the real cancel and the MLflow history of the studio.

Heavy imports (torch, scikit-learn, the ML Lab) happen lazily, inside the helper functions.
"""
import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path

from src.api.deps import get_current_user
from src.api.routes.dl_studio import get_manager  # the same dependency, so one override covers both
from src.core.exceptions import BadRequestError, ConflictError
from src.models.user import User
from src.schemas.dl_bridge import CompareRequest, MlLabJobRequest

router = APIRouter(
    prefix="/dl/bridge/ml-lab",
    tags=["Deep Learning Studio"],
    dependencies=[Depends(get_current_user)],
)

# Annotated (not a shared Path() object): each route parameter gets its own copy
IdPath = Annotated[str, Path(min_length=1, max_length=64)]


def get_store() -> Any:
    """FastAPI dependency: the dataset store of the ML Lab (lazy import)."""
    from src.ml_lab.datasets import get_dataset_store

    return get_dataset_store()


def _build_source(store: Any, user_id: int, body: dict) -> Any:
    """Blocking: reads the CSV once to refuse a wrong column early."""
    from src.dl_studio.bridge import build_source

    return build_source(store, user_id, body)


def _compare(job: Any, algorithms: list[str]) -> dict:
    """Blocking (a few seconds): scikit-learn models on the same split."""
    from src.dl_studio.bridge import compare

    return compare(job.source, job.result, job.outcome.dataset, algorithms)


def _summary(job: Any) -> dict:
    from src.dl_studio.jobs import job_summary

    return job_summary(job)


@router.post("/jobs", status_code=202)
async def submit_job(
    body: MlLabJobRequest,
    current_user: User = Depends(get_current_user),
    manager: Any = Depends(get_manager),
    store: Any = Depends(get_store),
) -> dict:
    """Queue an ANN training job on one of the caller's ML Lab tables.

    'preprocess' is the ML Lab's own setting (task, target, features, missing values, scaling,
    selection). 'model' must be {"arch": "ann", ...}. 'training' is the usual epochs, batch size,
    learning rate and so on, WITHOUT 'dataset' (the table is chosen with 'dataset_id')."""
    if "dataset" in body.training:
        raise BadRequestError("Leave 'dataset' out of 'training': the table is chosen with 'dataset_id'")
    source = await asyncio.to_thread(
        _build_source,
        store,
        current_user.id,
        {
            "dataset_id": body.dataset_id,
            "preprocess": body.preprocess,
            "test_size": body.test_size,
            "random_state": body.random_state,
        },
    )
    job = await manager.submit(current_user.id, body.model, {**body.training, "dataset": source.name}, source)
    return _summary(job)


@router.post("/jobs/{job_id}/compare")
async def compare_job(
    job_id: IdPath,
    body: CompareRequest,
    current_user: User = Depends(get_current_user),
    manager: Any = Depends(get_manager),
) -> dict:
    """Put the finished ANN next to 1 to 3 ML Lab algorithms (same rows, same preprocessing)."""
    job = manager.get(current_user.id, job_id)
    if job.source is None:
        raise BadRequestError("This job did not use an ML Lab table")
    if job.status != "succeeded" or job.outcome is None or job.result is None:
        raise ConflictError(f"This job has no result to compare (status: {job.status})")
    return await asyncio.to_thread(_compare, job, body.algorithms)