"""Deep Learning Studio routes (Phase 24D, export and attention added in 24E).

A thin layer: the real work lives in src/dl_studio. Every route needs a login and works only
on the caller's own jobs, runs and exports (the user id comes from the JWT).

Torch is imported lazily (the first time a route needs it), so the server still starts quickly
and the routes that do not need it never load it. The job manager, the history and the export
store come through get_manager / get_history / get_exports, so tests can replace them.
"""
import asyncio
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Path, Query, Response
from fastapi.responses import FileResponse

from src.api.deps import get_current_user
from src.core.config import get_settings
from src.core.exceptions import ConflictError
from src.dl_studio import specs
from src.models.user import User
from src.schemas.dl_studio import JobRequest

router = APIRouter(
    prefix="/dl", tags=["Deep Learning Studio"], dependencies=[Depends(get_current_user)]
)

# Annotated (not a shared Path() object): each route parameter gets its own copy
IdPath = Annotated[str, Path(min_length=1, max_length=64)]


def get_manager() -> Any:
    """FastAPI dependency: the shared job queue (imported lazily because of torch)."""
    from src.dl_studio.jobs import get_dl_job_manager

    return get_dl_job_manager()


def get_history() -> Any:
    """FastAPI dependency: the MLflow history of the studio."""
    from src.dl_studio.history import get_dl_history

    return get_dl_history()


def get_exports() -> Any:
    """FastAPI dependency: the files of the exported models."""
    from src.dl_studio.export import get_export_store

    return get_export_store()


def _summary(job: Any) -> dict:
    from src.dl_studio.jobs import job_summary

    return job_summary(job)


def _attention(outcome: Any, samples: int) -> dict:
    """Blocking: the attention maps of a trained transformer."""
    from src.dl_studio.explore import attention_report

    return attention_report(outcome, samples)


def _catalog() -> dict:
    """Blocking (first call imports torch): the datasets and the training choices."""
    from src.dl_studio import datasets, trainer

    defaults = trainer.TrainConfig(dataset="digits").to_dict()
    defaults.pop("dataset")
    return {
        "optimizers": list(trainer.OPTIMIZERS),
        "learning_rate": {
            "min": trainer.MIN_LEARNING_RATE,
            "max": trainer.MAX_LEARNING_RATE,
            "default": defaults["learning_rate"],
        },
        "defaults": defaults,
        "datasets": datasets.list_datasets(),
    }


def _trained_job(manager: Any, user_id: int, job_id: str, what: str) -> Any:
    """The caller's job, which must be finished and still hold its trained network."""
    job = manager.get(user_id, job_id)
    if job.status != "succeeded" or job.outcome is None:
        raise ConflictError(f"This job has no trained model for {what} (status: {job.status})")
    return job


# ------------------------------------------------------------------- status
@router.get("/status")
async def dl_status() -> dict:
    """Limits and the allowed choices (with the defaults of every network)."""
    settings = get_settings()
    catalog = await asyncio.to_thread(_catalog)
    return {
        "limits": {
            "max_epochs": settings.dl_max_epochs,
            "max_batch_size": settings.dl_max_batch_size,
            "max_params": settings.dl_max_params,
            "torch_threads": settings.dl_torch_threads,
            "max_active_jobs_per_user": settings.dl_max_active_jobs_per_user,
            "max_queue": settings.dl_max_queue,
        },
        "architectures": list(specs.ARCHS),
        "tasks": list(specs.TASKS),
        "activations": list(specs.ACTIVATIONS),
        "model_defaults": {arch: specs.ModelSpec.from_dict({"arch": arch}).to_dict() for arch in specs.ARCHS},
        "model_limits": {
            "max_hidden_layers": specs.MAX_HIDDEN_LAYERS,
            "max_width": specs.MAX_WIDTH,
            "max_conv_layers": specs.MAX_CONV_LAYERS,
            "max_channels": specs.MAX_CHANNELS,
            "max_recurrent_hidden": specs.MAX_RECURRENT_HIDDEN,
            "max_recurrent_layers": specs.MAX_RECURRENT_LAYERS,
            "max_d_model": specs.MAX_D_MODEL,
            "max_encoder_layers": specs.MAX_ENCODER_LAYERS,
            "max_ff_dim": specs.MAX_FF_DIM,
            "max_dropout": specs.MAX_DROPOUT,
            "heads": list(specs.HEADS),
        },
        "training": {
            "optimizers": catalog["optimizers"],
            "learning_rate": catalog["learning_rate"],
            "defaults": catalog["defaults"],
        },
        "datasets": catalog["datasets"],
    }


# ----------------------------------------------------------------------- jobs
@router.post("/jobs", status_code=202)
async def submit_job(
    body: JobRequest,
    current_user: User = Depends(get_current_user),
    manager: Any = Depends(get_manager),
) -> dict:
    """Queue a training job. Progress arrives as dl_* frames on the user's WebSocket."""
    job = await manager.submit(current_user.id, body.model, body.training)
    return _summary(job)


@router.get("/jobs")
async def list_jobs(
    current_user: User = Depends(get_current_user),
    manager: Any = Depends(get_manager),
) -> dict:
    return {"jobs": [_summary(job) for job in manager.list_for_user(current_user.id)]}


@router.get("/jobs/{job_id}")
async def get_job(
    job_id: IdPath,
    current_user: User = Depends(get_current_user),
    manager: Any = Depends(get_manager),
) -> dict:
    """Status and the epochs finished so far (poll this if you do not use the WebSocket)."""
    return _summary(manager.get(current_user.id, job_id))


@router.get("/jobs/{job_id}/result")
async def get_job_result(
    job_id: IdPath,
    current_user: User = Depends(get_current_user),
    manager: Any = Depends(get_manager),
) -> dict:
    """The full result (scores, curves, confusion matrix, benchmark) of a finished job."""
    job = manager.get(current_user.id, job_id)
    if job.status != "succeeded" or job.result is None:
        raise ConflictError(f"This job has no result (status: {job.status})")
    return {"job": _summary(job), "result": job.result}


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: IdPath,
    current_user: User = Depends(get_current_user),
    manager: Any = Depends(get_manager),
) -> dict:
    """A queued job stops at once. A running one stops before its next batch (usually well
    under a second): the answer shows cancel_requested, the dl_cancelled frame confirms it."""
    return _summary(await manager.cancel(current_user.id, job_id))


@router.delete("/jobs/{job_id}", status_code=204)
async def delete_job(
    job_id: IdPath,
    current_user: User = Depends(get_current_user),
    manager: Any = Depends(get_manager),
) -> Response:
    manager.delete(current_user.id, job_id)
    return Response(status_code=204)


# ------------------------------------------------------------- explore (24E)
@router.get("/jobs/{job_id}/attention")
async def get_attention(
    job_id: IdPath,
    samples: int = Query(2, ge=1, le=4),
    current_user: User = Depends(get_current_user),
    manager: Any = Depends(get_manager),
) -> dict:
    """Attention maps of a finished transformer job (other networks: 400)."""
    job = _trained_job(manager, current_user.id, job_id, "attention maps")
    return await asyncio.to_thread(_attention, job.outcome, samples)


# -------------------------------------------------------------- export (24E)
@router.post("/jobs/{job_id}/export", status_code=201)
async def export_job(
    job_id: IdPath,
    current_user: User = Depends(get_current_user),
    manager: Any = Depends(get_manager),
    exports: Any = Depends(get_exports),
) -> dict:
    """Write model.pt (weights), model.onnx and meta.json. The ONNX file is checked against
    PyTorch with onnxruntime: see onnx.verification in the answer."""
    job = _trained_job(manager, current_user.id, job_id, "export")
    return await asyncio.to_thread(exports.export, current_user.id, job.id, job.outcome)


@router.get("/jobs/{job_id}/export")
async def get_export(
    job_id: IdPath,
    current_user: User = Depends(get_current_user),
    exports: Any = Depends(get_exports),
) -> dict:
    """The description of an export. It stays after the job is gone (it is on disk)."""
    return await asyncio.to_thread(exports.info, current_user.id, job_id)


@router.get("/jobs/{job_id}/export/{kind}")
async def download_export(
    job_id: IdPath,
    kind: Literal["weights", "onnx", "meta"],
    current_user: User = Depends(get_current_user),
    exports: Any = Depends(get_exports),
) -> FileResponse:
    path, media_type, filename = await asyncio.to_thread(
        exports.file, current_user.id, job_id, kind
    )
    return FileResponse(path, media_type=media_type, filename=filename)


@router.delete("/jobs/{job_id}/export", status_code=204)
async def delete_export(
    job_id: IdPath,
    current_user: User = Depends(get_current_user),
    exports: Any = Depends(get_exports),
) -> Response:
    await asyncio.to_thread(exports.delete, current_user.id, job_id)
    return Response(status_code=204)


# -------------------------------------------------------------------- history
@router.get("/runs")
async def list_runs(
    limit: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    history: Any = Depends(get_history),
) -> dict:
    """Experiment history (MLflow). It survives a server restart, unlike the job list."""
    return {"runs": await asyncio.to_thread(history.list_runs, current_user.id, limit)}


@router.get("/runs/{run_id}")
async def get_run(
    run_id: IdPath,
    current_user: User = Depends(get_current_user),
    history: Any = Depends(get_history),
) -> dict:
    return await asyncio.to_thread(history.get_run, current_user.id, run_id)


@router.delete("/runs/{run_id}", status_code=204)
async def delete_run(
    run_id: IdPath,
    current_user: User = Depends(get_current_user),
    history: Any = Depends(get_history),
) -> Response:
    await asyncio.to_thread(history.delete_run, current_user.id, run_id)
    return Response(status_code=204)