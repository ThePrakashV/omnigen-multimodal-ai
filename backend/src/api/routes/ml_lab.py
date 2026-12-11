"""ML Research Laboratory routes (Phase 23E).

A thin layer: the real work lives in src/ml_lab. Every route needs a login and works only
on the caller's own datasets, jobs and runs (the user id comes from the JWT). Blocking work
runs in a worker thread.
"""
import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, File, Path, Query, Response, UploadFile

from src.analysis.engine import DataEngine, get_data_engine
from src.api.deps import get_current_user
from src.core.config import get_settings
from src.core.exceptions import ConflictError
from src.ml_lab import preprocessing as pp
from src.ml_lab.datasets import DatasetStore, get_dataset_store
from src.ml_lab.history import MlflowHistory, get_ml_history
from src.ml_lab.jobs import MlJobManager, get_ml_job_manager, job_summary
from src.ml_lab.training import describe_algorithms
from src.models.user import User
from src.schemas.analysis import DataReport
from src.schemas.ml_lab import JobRequest, PreviewRequest
from src.speech.audio_io import read_limited

router = APIRouter(prefix="/ml", tags=["ML Lab"], dependencies=[Depends(get_current_user)])

# Annotated (not a shared Path() object): each route parameter gets its own copy
IdPath = Annotated[str, Path(min_length=1, max_length=64)]


# ------------------------------------------------------------------- status
@router.get("/status")
async def ml_status() -> dict:
    """Limits and the allowed choices. Never loads anything heavy."""
    settings = get_settings()
    return {
        "limits": {
            "max_upload_bytes": settings.ml_max_upload_bytes,
            "max_rows": settings.ml_max_rows,
            "max_columns": settings.ml_max_columns,
            "max_datasets_per_user": settings.ml_max_datasets_per_user,
            "max_active_jobs_per_user": settings.ml_max_active_jobs_per_user,
            "max_queue": settings.ml_max_queue,
        },
        "preprocessing": {
            "tasks": list(pp.TASKS),
            "numeric_missing": list(pp.NUMERIC_MISSING),
            "categorical_missing": list(pp.CATEGORICAL_MISSING),
            "scaling": list(pp.SCALINGS),
            "selection": list(pp.SELECTIONS),
            "max_categories": pp.MAX_CATEGORIES,
            "min_rows": pp.MIN_ROWS,
        },
        "algorithms": describe_algorithms(),
    }


# ----------------------------------------------------------------- datasets
@router.post("/datasets", status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    store: DatasetStore = Depends(get_dataset_store),
) -> dict:
    data = await read_limited(file, get_settings().ml_max_upload_bytes)
    return await asyncio.to_thread(store.save, current_user.id, file.filename, data)


@router.get("/datasets")
async def list_datasets(
    current_user: User = Depends(get_current_user),
    store: DatasetStore = Depends(get_dataset_store),
) -> dict:
    return {"datasets": await asyncio.to_thread(store.list_for_user, current_user.id)}


@router.get("/datasets/{dataset_id}")
async def get_dataset(
    dataset_id: IdPath,
    current_user: User = Depends(get_current_user),
    store: DatasetStore = Depends(get_dataset_store),
) -> dict:
    return await asyncio.to_thread(store.get, current_user.id, dataset_id)


@router.get("/datasets/{dataset_id}/profile", response_model=DataReport)
async def dataset_profile(
    dataset_id: IdPath,
    current_user: User = Depends(get_current_user),
    store: DatasetStore = Depends(get_dataset_store),
    engine: DataEngine = Depends(get_data_engine),
) -> DataReport:
    """Full profile (histograms, correlation, preview) from the Phase 11 Data Engine."""
    _meta, frame = await asyncio.to_thread(store.load_frame, current_user.id, dataset_id)
    data = frame.to_csv(index=False).encode("utf-8")
    return await asyncio.to_thread(engine.analyze, data)


@router.delete("/datasets/{dataset_id}", status_code=204)
async def delete_dataset(
    dataset_id: IdPath,
    current_user: User = Depends(get_current_user),
    store: DatasetStore = Depends(get_dataset_store),
) -> Response:
    await asyncio.to_thread(store.delete, current_user.id, dataset_id)
    return Response(status_code=204)


# -------------------------------------------------------------- preprocessing
@router.post("/preprocess/preview")
async def preprocess_preview(
    body: PreviewRequest,
    current_user: User = Depends(get_current_user),
    store: DatasetStore = Depends(get_dataset_store),
) -> dict:
    """What the preprocessing settings would do. A preview only: it fits on all rows."""
    config = pp.PreprocessConfig.from_dict(body.preprocess)
    _meta, frame = await asyncio.to_thread(store.load_frame, current_user.id, body.dataset_id)
    return await asyncio.to_thread(pp.preview, frame, config)


# ----------------------------------------------------------------------- jobs
@router.post("/jobs", status_code=202)
async def submit_job(
    body: JobRequest,
    current_user: User = Depends(get_current_user),
    manager: MlJobManager = Depends(get_ml_job_manager),
) -> dict:
    """Queue a training job. Progress arrives as ml_* frames on the user's WebSocket."""
    job = await manager.submit(current_user.id, body.dataset_id, body.preprocess, body.training)
    return job_summary(job)


@router.get("/jobs")
async def list_jobs(
    current_user: User = Depends(get_current_user),
    manager: MlJobManager = Depends(get_ml_job_manager),
) -> dict:
    return {"jobs": [job_summary(job) for job in manager.list_for_user(current_user.id)]}


@router.get("/jobs/{job_id}")
async def get_job(
    job_id: IdPath,
    current_user: User = Depends(get_current_user),
    manager: MlJobManager = Depends(get_ml_job_manager),
) -> dict:
    return job_summary(manager.get(current_user.id, job_id))


@router.get("/jobs/{job_id}/result")
async def get_job_result(
    job_id: IdPath,
    current_user: User = Depends(get_current_user),
    manager: MlJobManager = Depends(get_ml_job_manager),
) -> dict:
    """The full result (scores and chart data) of a finished job."""
    job = manager.get(current_user.id, job_id)
    if job.status != "succeeded" or job.result is None:
        raise ConflictError(f"This job has no result (status: {job.status})")
    return {"job": job_summary(job), "result": job.result}


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: IdPath,
    current_user: User = Depends(get_current_user),
    manager: MlJobManager = Depends(get_ml_job_manager),
) -> dict:
    """A queued job stops at once. A running one cannot be interrupted: its result is dropped."""
    return job_summary(await manager.cancel(current_user.id, job_id))


@router.delete("/jobs/{job_id}", status_code=204)
async def delete_job(
    job_id: IdPath,
    current_user: User = Depends(get_current_user),
    manager: MlJobManager = Depends(get_ml_job_manager),
) -> Response:
    manager.delete(current_user.id, job_id)
    return Response(status_code=204)


# -------------------------------------------------------------------- history
@router.get("/runs")
async def list_runs(
    limit: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    history: MlflowHistory = Depends(get_ml_history),
) -> dict:
    """Experiment history (MLflow). It survives a server restart, unlike the job list."""
    return {"runs": await asyncio.to_thread(history.list_runs, current_user.id, limit)}


@router.get("/runs/{run_id}")
async def get_run(
    run_id: IdPath,
    current_user: User = Depends(get_current_user),
    history: MlflowHistory = Depends(get_ml_history),
) -> dict:
    return await asyncio.to_thread(history.get_run, current_user.id, run_id)


@router.delete("/runs/{run_id}", status_code=204)
async def delete_run(
    run_id: IdPath,
    current_user: User = Depends(get_current_user),
    history: MlflowHistory = Depends(get_ml_history),
) -> Response:
    await asyncio.to_thread(history.delete_run, current_user.id, run_id)
    return Response(status_code=204)