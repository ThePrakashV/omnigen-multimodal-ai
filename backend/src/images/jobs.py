import asyncio
import itertools
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from src.core.config import get_settings
from src.core.exceptions import ConflictError, NotFoundError, OmniGenError
from src.images.base import GeneratedImage, ImageBackend, ImageParams
from src.images.comfy_client import get_image_backend
from src.realtime.manager import manager as ws_manager

logger = logging.getLogger("omnigen.images")

ACTIVE = ("queued", "running")

# notify(user_id, message): pushes one event to the user's WebSocket(s)
Notifier = Callable[[int, dict], Awaitable[None]]


async def notify_over_websocket(user_id: int, message: dict) -> None:
    await ws_manager.send_to_user(str(user_id), message)


@dataclass
class Job:
    id: str
    seq: int
    user_id: int
    params: ImageParams
    status: str = "queued"  # queued, running, succeeded, failed, cancelled
    step: int = 0
    max_steps: int = 0
    elapsed_ms: int | None = None
    error_code: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    file_path: Path | None = None


def job_image_url(job: Job) -> str | None:
    if job.status == "succeeded":
        return f"/api/v1/images/jobs/{job.id}/file"
    return None


class ImageJobManager:
    """Keeps the order queue: one image at a time, progress pushed over WebSocket."""

    def __init__(
        self,
        backend: ImageBackend,
        data_dir: Path,
        notify: Notifier = notify_over_websocket,
    ) -> None:
        self._backend = backend
        self._data_dir = Path(data_dir)
        self._notify = notify
        self._jobs: dict[str, Job] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._counter = itertools.count(1)
        self._lock = asyncio.Lock()  # the kitchen makes one dish at a time

    # ---------- helpers ----------

    async def _emit(self, job: Job, message_type: str, **extra) -> None:
        """Send an event. A broken or missing WebSocket must never break the job."""
        try:
            await self._notify(job.user_id, {"type": message_type, "job_id": job.id, **extra})
        except Exception:
            logger.debug("Image notification failed", exc_info=True)

    def _spawn(self, job: Job) -> None:
        task = asyncio.create_task(self.run_job(job.id))
        self._tasks[job.id] = task
        task.add_done_callback(lambda _task, job_id=job.id: self._tasks.pop(job_id, None))

    def _save(self, job: Job, result: GeneratedImage) -> Path:
        folder = self._data_dir / str(job.user_id)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{job.id}.png"
        temp = folder / f"{job.id}.tmp"
        temp.write_bytes(result.data)
        os.replace(temp, target)  # a half-written file is never visible
        return target

    @staticmethod
    def _unlink(path: Path | None) -> None:
        if path is None:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not delete image file: %s", path)

    def _prune(self, user_id: int) -> None:
        """Keep only the newest finished jobs of a user."""
        limit = get_settings().image_max_jobs_kept_per_user
        finished = sorted(
            (j for j in self._jobs.values() if j.user_id == user_id and j.status not in ACTIVE),
            key=lambda j: j.seq,
        )
        for old in finished[: max(len(finished) - limit, 0)]:
            self._jobs.pop(old.id, None)
            self._unlink(old.file_path)

    async def _fail(self, job: Job, code: str, message: str) -> None:
        job.status = "failed"
        job.error_code = code
        job.error = message
        job.finished_at = time.time()
        logger.warning("Image job failed: id=%s user=%s code=%s", job.id, job.user_id, code)
        await self._emit(job, "image_error", code=code, message=message)

    # ---------- public API ----------

    async def submit(self, user_id: int, params: ImageParams) -> Job:
        settings = get_settings()
        self._prune(user_id)
        active = [j for j in self._jobs.values() if j.status in ACTIVE]
        if sum(1 for j in active if j.user_id == user_id) >= settings.image_max_active_jobs_per_user:
            raise ConflictError(
                "You already have image jobs waiting. Wait for them to finish or cancel one."
            )
        if len(active) >= settings.image_max_queue:
            raise ConflictError("The image queue is full. Try again in a moment.")

        job = Job(id=uuid.uuid4().hex, seq=next(self._counter), user_id=user_id, params=params)
        self._jobs[job.id] = job
        self._spawn(job)
        await self._emit(job, "image_status", status="queued")
        return job

    async def run_job(self, job_id: str) -> None:
        """Make the image. Never raises, except for cancellation."""
        job = self._jobs.get(job_id)
        if job is None or job.status != "queued":
            return

        async def on_progress(value: int, maximum: int) -> None:
            job.step = value
            job.max_steps = maximum
            await self._emit(job, "image_progress", step=value, max_steps=maximum)

        try:
            async with self._lock:
                job.status = "running"
                await self._emit(job, "image_status", status="running")
                started = time.perf_counter()
                result = await self._backend.generate(job.params, on_progress)
                job.file_path = await asyncio.to_thread(self._save, job, result)
                job.elapsed_ms = int((time.perf_counter() - started) * 1000)
            job.status = "succeeded"
            job.finished_at = time.time()
            logger.info(
                "Image job done: id=%s user=%s ms=%s", job.id, job.user_id, job.elapsed_ms
            )
            await self._emit(
                job, "image_done", image_url=job_image_url(job), elapsed_ms=job.elapsed_ms
            )
        except asyncio.CancelledError:
            if job.status in ACTIVE:
                job.status = "cancelled"
                job.finished_at = time.time()
                await self._emit(job, "image_cancelled")
            raise
        except OmniGenError as exc:
            await self._fail(job, exc.code, exc.message)
        except Exception:
            logger.exception("Image job crashed: id=%s", job.id)
            await self._fail(job, "internal_error", "Image generation failed")
        finally:
            self._prune(job.user_id)

    def get(self, user_id: int, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None or job.user_id != user_id:
            # Same answer for "missing" and "someone else's", so ids cannot be probed
            raise NotFoundError("Image job not found")
        return job

    def list_for_user(self, user_id: int) -> list[Job]:
        jobs = [j for j in self._jobs.values() if j.user_id == user_id]
        return sorted(jobs, key=lambda j: j.seq, reverse=True)

    async def cancel(self, user_id: int, job_id: str) -> Job:
        job = self.get(user_id, job_id)
        if job.status not in ACTIVE:
            raise ConflictError("This job has already finished")
        task = self._tasks.get(job.id)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if job.status in ACTIVE:  # the task never got to run its own cleanup
            job.status = "cancelled"
            job.finished_at = time.time()
            await self._emit(job, "image_cancelled")
        return job

    def delete(self, user_id: int, job_id: str) -> None:
        job = self.get(user_id, job_id)
        if job.status in ACTIVE:
            raise ConflictError("Cancel the job before deleting it")
        self._jobs.pop(job.id, None)
        self._unlink(job.file_path)


_manager: ImageJobManager | None = None


def get_job_manager() -> ImageJobManager:
    """FastAPI dependency. One shared queue for the whole app."""
    global _manager
    if _manager is None:
        _manager = ImageJobManager(get_image_backend(), Path(get_settings().image_data_dir))
    return _manager