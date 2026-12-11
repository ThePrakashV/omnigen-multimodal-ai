import logging
import secrets

from fastapi import APIRouter, Depends, Response
from fastapi.responses import FileResponse

from src.api.deps import get_current_user
from src.core.config import get_settings
from src.core.exceptions import BadRequestError, NotFoundError
from src.images.base import ImageBackend, ImageParams
from src.images.comfy_client import get_image_backend
from src.images.jobs import ImageJobManager, Job, get_job_manager, job_image_url
from src.models.user import User
from src.schemas.images import (
    ImageEngineStatus,
    ImageGenerateRequest,
    ImageJobList,
    ImageJobRead,
)

logger = logging.getLogger("omnigen.images")

router = APIRouter(
    prefix="/images", tags=["Image Studio"], dependencies=[Depends(get_current_user)]
)


def _to_read(job: Job) -> ImageJobRead:
    params = job.params
    return ImageJobRead(
        job_id=job.id,
        status=job.status,
        prompt=params.prompt,
        negative_prompt=params.negative_prompt,
        width=params.width,
        height=params.height,
        steps=params.steps,
        cfg=params.cfg,
        seed=params.seed,
        step=job.step,
        max_steps=job.max_steps,
        elapsed_ms=job.elapsed_ms,
        error_code=job.error_code,
        error=job.error,
        created_at=job.created_at,
        finished_at=job.finished_at,
        image_url=job_image_url(job),
    )


def _check_size(value: int, name: str) -> None:
    settings = get_settings()
    step = settings.image_size_step
    if not (settings.image_min_size <= value <= settings.image_max_size) or value % step != 0:
        raise BadRequestError(
            f"{name} must be a multiple of {step} between "
            f"{settings.image_min_size} and {settings.image_max_size}"
        )


@router.get("/status", response_model=ImageEngineStatus)
async def engine_status(backend: ImageBackend = Depends(get_image_backend)) -> dict:
    """Is ComfyUI running, and is the model file available?"""
    return await backend.describe()


@router.post("/generate", response_model=ImageJobRead, status_code=202)
async def generate_image(
    body: ImageGenerateRequest,
    current_user: User = Depends(get_current_user),
    jobs: ImageJobManager = Depends(get_job_manager),
) -> ImageJobRead:
    """Put an image order in the queue. Returns a job id immediately (HTTP 202)."""
    settings = get_settings()
    _check_size(body.width, "width")
    _check_size(body.height, "height")
    steps = body.steps if body.steps is not None else settings.image_default_steps
    if steps > settings.image_max_steps:
        raise BadRequestError(f"steps must be between 1 and {settings.image_max_steps}")
    cfg = body.cfg if body.cfg is not None else settings.image_default_cfg
    seed = body.seed if body.seed is not None else secrets.randbelow(2**32)

    params = ImageParams(
        prompt=body.prompt,
        negative_prompt=body.negative_prompt,
        width=body.width,
        height=body.height,
        steps=steps,
        cfg=cfg,
        seed=seed,
    )
    job = await jobs.submit(current_user.id, params)
    logger.info("Image job queued: id=%s user=%s", job.id, current_user.id)
    return _to_read(job)


@router.get("/jobs", response_model=ImageJobList)
async def list_jobs(
    current_user: User = Depends(get_current_user),
    jobs: ImageJobManager = Depends(get_job_manager),
) -> ImageJobList:
    """Your image jobs, newest first."""
    items = [_to_read(job) for job in jobs.list_for_user(current_user.id)]
    return ImageJobList(count=len(items), jobs=items)


@router.get("/jobs/{job_id}", response_model=ImageJobRead)
async def get_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    jobs: ImageJobManager = Depends(get_job_manager),
) -> ImageJobRead:
    return _to_read(jobs.get(current_user.id, job_id))


@router.get("/jobs/{job_id}/file")
async def get_job_file(
    job_id: str,
    current_user: User = Depends(get_current_user),
    jobs: ImageJobManager = Depends(get_job_manager),
) -> FileResponse:
    """The finished PNG. Needs the login token, so the browser fetches it with the header."""
    job = jobs.get(current_user.id, job_id)
    if job.status != "succeeded" or job.file_path is None or not job.file_path.is_file():
        raise NotFoundError("Image file is not available")
    return FileResponse(
        job.file_path, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"}
    )


@router.post("/jobs/{job_id}/cancel", response_model=ImageJobRead)
async def cancel_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    jobs: ImageJobManager = Depends(get_job_manager),
) -> ImageJobRead:
    job = await jobs.cancel(current_user.id, job_id)
    return _to_read(job)


@router.delete("/jobs/{job_id}", status_code=204)
async def delete_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    jobs: ImageJobManager = Depends(get_job_manager),
) -> Response:
    jobs.delete(current_user.id, job_id)
    return Response(status_code=204)