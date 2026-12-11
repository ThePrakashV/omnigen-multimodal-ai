"""Training jobs of the ML Lab (Phase 23D).

Same idea as the image queue (Phase 9): one heavy job at a time, progress pushed over the
user's WebSocket, a job of someone else looks like a missing job.

Honest limits:
- A job that is already RUNNING cannot be interrupted (scikit-learn runs in a worker
  thread). Cancelling it marks it cancelled; it finishes, but its result is thrown away
  and nothing is logged. A job that is still QUEUED is cancelled at once.
- Jobs live in memory and are lost when the server restarts. The durable history is MLflow.
"""
import asyncio
import itertools
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol

from src.core.config import get_settings
from src.core.exceptions import ConflictError, NotFoundError, OmniGenError
from src.ml_lab.datasets import DatasetStore, get_dataset_store
from src.ml_lab.preprocessing import PreprocessConfig
from src.ml_lab.training import TrainConfig, train

logger = logging.getLogger("omnigen.ml_lab")

ACTIVE = ("queued", "running")

# notify(user_id, message): pushes one event to the user's WebSocket(s)
Notifier = Callable[[int, dict], Awaitable[None]]


async def notify_over_websocket(user_id: int, message: dict) -> None:
    from src.realtime.manager import manager  # same manager the image queue uses

    await manager.send_to_user(str(user_id), message)


class Tracker(Protocol):
    """Anything that can store one finished result and return a run id (MlflowHistory does)."""

    def log(self, *, user_id: int, dataset_id: str, dataset_name: str, result: dict) -> str: ...


@dataclass(frozen=True)
class JobLimits:
    max_active_per_user: int = 2
    max_queue: int = 10
    max_kept_per_user: int = 30


@dataclass
class Job:
    id: str
    seq: int
    user_id: int
    dataset_id: str
    dataset_name: str
    preprocess: PreprocessConfig
    training: TrainConfig
    status: str = "queued"  # queued, running, succeeded, failed, cancelled
    cancel_requested: bool = False
    elapsed_ms: int | None = None
    error_code: str | None = None
    error: str | None = None
    run_id: str | None = None
    tracking_error: str | None = None
    result: dict | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None


def job_summary(job: Job) -> dict:
    """Small JSON-safe view of a job (no result, no chart data)."""
    metrics = (job.result or {}).get("metrics")
    return {
        "id": job.id,
        "status": job.status,
        "cancel_requested": job.cancel_requested,
        "dataset_id": job.dataset_id,
        "dataset_name": job.dataset_name,
        "task": job.training.task,
        "algorithm": job.training.algorithm,
        "created_at": job.created_at,
        "finished_at": job.finished_at,
        "elapsed_ms": job.elapsed_ms,
        "error_code": job.error_code,
        "error": job.error,
        "run_id": job.run_id,
        "tracking_error": job.tracking_error,
        "metrics": metrics,
    }


class MlJobManager:
    """Keeps the order queue: one training job at a time."""

    def __init__(
        self,
        store: DatasetStore,
        tracker: Tracker,
        limits: JobLimits = JobLimits(),
        notify: Notifier = notify_over_websocket,
    ) -> None:
        self._store = store
        self._tracker = tracker
        self._limits = limits
        self._notify = notify
        self._jobs: dict[str, Job] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._counter = itertools.count(1)
        self._lock = asyncio.Lock()  # one training at a time

    # ---------- helpers ----------

    async def _emit(self, job: Job, message_type: str, **extra) -> None:
        """Send an event. A broken or missing WebSocket must never break the job."""
        try:
            await self._notify(job.user_id, {"type": message_type, "job_id": job.id, **extra})
        except Exception:
            logger.debug("ML notification failed", exc_info=True)

    def _spawn(self, job: Job) -> None:
        task = asyncio.create_task(self.run_job(job.id))
        self._tasks[job.id] = task
        task.add_done_callback(lambda _task, job_id=job.id: self._tasks.pop(job_id, None))

    def _prune(self, user_id: int) -> None:
        """Keep only the newest finished jobs of a user (MLflow keeps the durable history)."""
        finished = sorted(
            (j for j in self._jobs.values() if j.user_id == user_id and j.status not in ACTIVE),
            key=lambda j: j.seq,
        )
        for old in finished[: max(len(finished) - self._limits.max_kept_per_user, 0)]:
            self._jobs.pop(old.id, None)

    async def _fail(self, job: Job, code: str, message: str) -> None:
        job.status = "failed"
        job.error_code = code
        job.error = message
        job.finished_at = time.time()
        logger.warning("ML job failed: id=%s user=%s code=%s", job.id, job.user_id, code)
        await self._emit(job, "ml_error", code=code, message=message)

    def _train(self, job: Job) -> dict:
        """Blocking: runs in a worker thread."""
        _meta, frame = self._store.load_frame(job.user_id, job.dataset_id)
        return train(frame, job.preprocess, job.training)

    def _log(self, job: Job) -> str:
        """Blocking: runs in a worker thread."""
        return self._tracker.log(
            user_id=job.user_id,
            dataset_id=job.dataset_id,
            dataset_name=job.dataset_name,
            result=job.result or {},
        )

    # ---------- public API ----------

    async def submit(
        self, user_id: int, dataset_id: str, preprocess: object, training: object
    ) -> Job:
        """Validate everything first (HTTP 400 / 404 / 409), then queue the job."""
        pre = PreprocessConfig.from_dict(preprocess)
        config = TrainConfig.from_dict(pre.task, training)
        meta = await asyncio.to_thread(self._store.get, user_id, dataset_id)  # 404 if not yours

        # no await below this line, so two requests cannot slip past the limits together
        self._prune(user_id)
        active = [j for j in self._jobs.values() if j.status in ACTIVE]
        if sum(1 for j in active if j.user_id == user_id) >= self._limits.max_active_per_user:
            raise ConflictError(
                "You already have training jobs waiting. Wait for them to finish or cancel one."
            )
        if len(active) >= self._limits.max_queue:
            raise ConflictError("The training queue is full. Try again in a moment.")

        job = Job(
            id=uuid.uuid4().hex,
            seq=next(self._counter),
            user_id=user_id,
            dataset_id=dataset_id,
            dataset_name=meta["name"],
            preprocess=pre,
            training=config,
        )
        self._jobs[job.id] = job
        self._spawn(job)
        await self._emit(job, "ml_status", status="queued")
        return job

    async def run_job(self, job_id: str) -> None:
        """Train, then log. Never raises, except for cancellation."""
        job = self._jobs.get(job_id)
        if job is None or job.status != "queued":
            return
        try:
            async with self._lock:
                job.status = "running"
                await self._emit(job, "ml_status", status="running")
                started = time.perf_counter()
                job.result = await asyncio.to_thread(self._train, job)
                job.elapsed_ms = int((time.perf_counter() - started) * 1000)

                if job.cancel_requested:  # it could not be stopped, so its result is dropped
                    job.result = None
                    job.status = "cancelled"
                    job.finished_at = time.time()
                    await self._emit(job, "ml_cancelled")
                    return

                try:
                    job.run_id = await asyncio.to_thread(self._log, job)
                except Exception as exc:  # history is optional: the result is still shown
                    job.tracking_error = f"History could not be saved ({type(exc).__name__})"
                    logger.warning("ML run was not logged: id=%s %s", job.id, type(exc).__name__)

            job.status = "succeeded"
            job.finished_at = time.time()
            logger.info("ML job done: id=%s user=%s ms=%s", job.id, job.user_id, job.elapsed_ms)
            await self._emit(
                job,
                "ml_done",
                run_id=job.run_id,
                elapsed_ms=job.elapsed_ms,
                metrics=(job.result or {}).get("metrics"),
            )
        except asyncio.CancelledError:
            if job.status in ACTIVE:
                job.status = "cancelled"
                job.finished_at = time.time()
                await self._emit(job, "ml_cancelled")
            raise
        except OmniGenError as exc:
            await self._fail(job, exc.code, exc.message)
        except Exception:
            logger.exception("ML job crashed: id=%s", job.id)
            await self._fail(job, "internal_error", "Training failed")
        finally:
            self._prune(job.user_id)

    def get(self, user_id: int, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None or job.user_id != user_id:
            # Same answer for "missing" and "someone else's", so ids cannot be probed
            raise NotFoundError("Training job not found")
        return job

    def list_for_user(self, user_id: int) -> list[Job]:
        jobs = [j for j in self._jobs.values() if j.user_id == user_id]
        return sorted(jobs, key=lambda j: j.seq, reverse=True)

    async def cancel(self, user_id: int, job_id: str) -> Job:
        job = self.get(user_id, job_id)
        if job.status not in ACTIVE:
            raise ConflictError("This job has already finished")
        if job.status == "running":
            job.cancel_requested = True  # cannot stop the worker thread: see the module note
            return job
        task = self._tasks.get(job.id)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if job.status in ACTIVE:  # the task never got to run its own cleanup
            job.status = "cancelled"
            job.finished_at = time.time()
            await self._emit(job, "ml_cancelled")
        return job

    def delete(self, user_id: int, job_id: str) -> None:
        job = self.get(user_id, job_id)
        if job.status in ACTIVE:
            raise ConflictError("Cancel the job before deleting it")
        self._jobs.pop(job.id, None)


_manager: MlJobManager | None = None


def get_ml_job_manager() -> MlJobManager:
    """FastAPI dependency. One shared queue for the whole app."""
    global _manager
    if _manager is None:
        from src.ml_lab.history import get_ml_history

        settings = get_settings()
        _manager = MlJobManager(
            get_dataset_store(),
            get_ml_history(),
            JobLimits(
                max_active_per_user=settings.ml_max_active_jobs_per_user,
                max_queue=settings.ml_max_queue,
                max_kept_per_user=settings.ml_max_jobs_kept_per_user,
            ),
        )
    return _manager