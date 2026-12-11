"""Training jobs of the Deep Learning Studio (Phase 24C).

Same idea as the ML Lab queue (Phase 23D) and the image queue (Phase 9): one heavy job at a
time, progress pushed over the user's WebSocket, a job of someone else looks like a missing
job. Two differences:

- A RUNNING job CAN be cancelled: the trainer looks at a cancel flag before every batch
  (trainer.py), so a cancel stops the run within a moment. A cancelled run is never logged.
- Every finished epoch is pushed as a "dl_progress" frame while the job runs, and is also kept
  on the job (job.history), so a page that polls instead of listening sees the same curve.

WebSocket frames: dl_status (queued, running), dl_progress (one per epoch), dl_done,
dl_error, dl_cancelled. Each has the job_id.

A job can also carry a "source" (Phase 24G: a table of the ML Lab). The source builds the
Dataset inside the worker thread, so reading and preparing the CSV never blocks the server.

Honest limits:
- Jobs live in memory and are lost when the server restarts. The durable history is MLflow.
- The trained network of a finished job stays in memory on the job (for the export of Phase
  24E) until the job is deleted or pruned.
"""
import asyncio
import itertools
import logging
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.core.config import get_settings
from src.core.exceptions import BadRequestError, ConflictError, NotFoundError, OmniGenError
from src.dl_studio.datasets import DATASETS
from src.dl_studio.specs import ModelSpec
from src.dl_studio.trainer import (
    TrainConfig,
    TrainingCancelled,
    TrainingDiverged,
    TrainLimits,
    TrainOutcome,
    train_model,
)

logger = logging.getLogger("omnigen.dl_studio")

ACTIVE = ("queued", "running")

# notify(user_id, message): pushes one event to the user's WebSocket(s)
Notifier = Callable[[int, dict], Awaitable[None]]
# the training function (train_model, or a fake in tests)
TrainFn = Callable[..., TrainOutcome]


async def notify_over_websocket(user_id: int, message: dict) -> None:
    from src.realtime.manager import manager  # same manager the image and ML queues use

    await manager.send_to_user(str(user_id), message)


class DatasetSource(Protocol):
    """Builds the Dataset of a job (Phase 24G: a table of the ML Lab) instead of a built-in one."""

    name: str  # goes into TrainConfig.dataset, so it also shows in MLflow
    task: str  # "classification" or "regression"

    def load(self) -> Any: ...

    def describe(self) -> dict: ...


class Tracker(Protocol):
    """Anything that can store one finished result and return a run id (DlHistory does)."""

    def log(self, *, user_id: int, result: dict) -> str: ...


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
    spec: ModelSpec
    config: TrainConfig
    source: DatasetSource | None = None  # None = a built-in dataset
    status: str = "queued"  # queued, running, succeeded, failed, cancelled
    cancel_requested: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)
    history: list[dict] = field(default_factory=list)  # one row per finished epoch, live
    elapsed_ms: int | None = None
    error_code: str | None = None
    error: str | None = None
    run_id: str | None = None
    tracking_error: str | None = None
    result: dict | None = None
    outcome: TrainOutcome | None = None  # trained network + data, for the export (24E)
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None


def job_summary(job: Job) -> dict:
    """Small JSON-safe view of a job (the per-epoch rows, but no confusion matrix etc.)."""
    result = job.result or {}
    return {
        "id": job.id,
        "status": job.status,
        "cancel_requested": job.cancel_requested,
        "arch": job.spec.arch,
        "task": job.spec.task,
        "dataset": job.config.dataset,
        "source": job.source.describe() if job.source is not None else None,
        "epochs": job.config.epochs,
        "epochs_done": len(job.history),
        "history": list(job.history),
        "created_at": job.created_at,
        "finished_at": job.finished_at,
        "elapsed_ms": job.elapsed_ms,
        "error_code": job.error_code,
        "error": job.error,
        "run_id": job.run_id,
        "tracking_error": job.tracking_error,
        "metrics": result.get("metrics"),
        "notes": result.get("notes"),
        "resources": result.get("resources"),
    }


def check_choice(spec: ModelSpec, config: TrainConfig, source: DatasetSource | None = None) -> None:
    """Refuse a dataset / network / task combination that cannot work, BEFORE queueing."""
    if source is not None:
        if spec.arch != "ann":
            raise BadRequestError("A table of the ML Lab can only be used with the ann network")
        if spec.task != source.task:
            raise BadRequestError(
                f"The table is a {source.task} task, but the model is set to {spec.task}"
            )
        return
    definition = DATASETS.get(config.dataset)
    if definition is None:
        raise BadRequestError(f"Unknown dataset. Choose one of: {', '.join(DATASETS)}")
    if spec.arch not in definition.archs:
        raise BadRequestError(
            f"The dataset '{definition.name}' works with: {', '.join(definition.archs)}"
        )
    if spec.task != definition.task:
        raise BadRequestError(
            f"The dataset '{definition.name}' is a {definition.task} task, but the model is "
            f"set to {spec.task}"
        )


class DlJobManager:
    """Keeps the order queue: one training at a time."""

    def __init__(
        self,
        tracker: Tracker,
        limits: JobLimits = JobLimits(),
        train_limits: TrainLimits = TrainLimits(),
        notify: Notifier = notify_over_websocket,
        train_fn: TrainFn = train_model,
    ) -> None:
        self._tracker = tracker
        self._limits = limits
        self._train_limits = train_limits
        self._notify = notify
        self._train_fn = train_fn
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
            logger.debug("DL notification failed", exc_info=True)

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
        logger.warning("DL job failed: id=%s user=%s code=%s", job.id, job.user_id, code)
        await self._emit(job, "dl_error", code=code, message=message)

    async def _mark_cancelled(self, job: Job) -> None:
        job.result = None  # a cancelled run is never reported or logged
        job.outcome = None
        job.status = "cancelled"
        job.finished_at = time.time()
        logger.info("DL job cancelled: id=%s user=%s", job.id, job.user_id)
        await self._emit(job, "dl_cancelled")

    def _train(self, job: Job, loop: asyncio.AbstractEventLoop, frames: list[Future]) -> TrainOutcome:
        """Blocking: runs in a worker thread."""
        metric_name = "accuracy" if job.spec.task == "classification" else "rmse"

        def on_epoch(entry: dict) -> None:
            job.history.append(entry)
            frames.append(
                asyncio.run_coroutine_threadsafe(
                    self._emit(
                        job,
                        "dl_progress",
                        epochs=job.config.epochs,
                        metric_name=metric_name,
                        **entry,
                    ),
                    loop,
                )
            )

        extra = {}
        if job.source is not None:
            extra["dataset"] = job.source.load()  # blocking CSV work, fine in this thread
        return self._train_fn(
            job.spec,
            job.config,
            limits=self._train_limits,
            cancel=job.cancel_event,
            on_epoch=on_epoch,
            **extra,
        )

    def _log(self, job: Job) -> str:
        """Blocking: runs in a worker thread."""
        return self._tracker.log(user_id=job.user_id, result=job.result or {})

    @staticmethod
    async def _flush(frames: list[Future]) -> None:
        """Wait until every progress frame has been sent, so dl_done is always the last one."""
        if frames:
            await asyncio.gather(*(asyncio.wrap_future(f) for f in frames), return_exceptions=True)

    # ---------- public API ----------

    async def submit(
        self, user_id: int, model: object, training: object, source: DatasetSource | None = None
    ) -> Job:
        """Validate everything first (HTTP 400 / 409), then queue the job."""
        spec = ModelSpec.from_dict(model)
        config = TrainConfig.from_dict(training, self._train_limits)
        check_choice(spec, config, source)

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
            spec=spec,
            config=config,
            source=source,
        )
        self._jobs[job.id] = job
        self._spawn(job)
        await self._emit(job, "dl_status", status="queued")
        return job

    async def run_job(self, job_id: str) -> None:
        """Train, then log. Never raises, except for task cancellation."""
        job = self._jobs.get(job_id)
        if job is None or job.status != "queued":
            return
        loop = asyncio.get_running_loop()
        frames: list[Future] = []
        try:
            async with self._lock:
                if job.cancel_event.is_set():  # cancelled while waiting for its turn
                    await self._mark_cancelled(job)
                    return
                job.status = "running"
                await self._emit(job, "dl_status", status="running")
                started = time.perf_counter()
                try:
                    outcome = await asyncio.to_thread(self._train, job, loop, frames)
                finally:
                    await self._flush(frames)
                job.elapsed_ms = int((time.perf_counter() - started) * 1000)
                job.outcome = outcome
                job.result = outcome.result

                try:
                    job.run_id = await asyncio.to_thread(self._log, job)
                except Exception as exc:  # history is optional: the result is still shown
                    job.tracking_error = f"History could not be saved ({type(exc).__name__})"
                    logger.warning("DL run was not logged: id=%s %s", job.id, type(exc).__name__)

            job.status = "succeeded"
            job.finished_at = time.time()
            logger.info("DL job done: id=%s user=%s ms=%s", job.id, job.user_id, job.elapsed_ms)
            await self._emit(
                job,
                "dl_done",
                run_id=job.run_id,
                elapsed_ms=job.elapsed_ms,
                metrics=(job.result or {}).get("metrics"),
            )
        except asyncio.CancelledError:
            job.cancel_event.set()  # also stops a worker thread that is still training
            if job.status in ACTIVE:
                await self._mark_cancelled(job)
            raise
        except TrainingCancelled:
            await self._mark_cancelled(job)
        except TrainingDiverged as exc:
            await self._fail(job, "training_diverged", str(exc))
        except OmniGenError as exc:
            await self._fail(job, exc.code, exc.message)
        except Exception:
            logger.exception("DL job crashed: id=%s", job.id)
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
        job.cancel_requested = True
        job.cancel_event.set()
        if job.status == "running":
            # the trainer stops before its next batch; run_job then reports dl_cancelled
            return job
        task = self._tasks.get(job.id)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if job.status in ACTIVE:  # the task never got to run its own cleanup
            await self._mark_cancelled(job)
        return job

    def delete(self, user_id: int, job_id: str) -> None:
        job = self.get(user_id, job_id)
        if job.status in ACTIVE:
            raise ConflictError("Cancel the job before deleting it")
        self._jobs.pop(job.id, None)


_manager: DlJobManager | None = None


def get_dl_job_manager() -> DlJobManager:
    """FastAPI dependency. One shared queue for the whole app."""
    global _manager
    if _manager is None:
        from src.dl_studio.history import get_dl_history

        settings = get_settings()
        _manager = DlJobManager(
            get_dl_history(),
            JobLimits(
                max_active_per_user=settings.dl_max_active_jobs_per_user,
                max_queue=settings.dl_max_queue,
                max_kept_per_user=settings.dl_max_jobs_kept_per_user,
            ),
            TrainLimits(
                max_epochs=settings.dl_max_epochs,
                max_batch_size=settings.dl_max_batch_size,
                max_params=settings.dl_max_params,
                threads=settings.dl_torch_threads,
            ),
        )
    return _manager