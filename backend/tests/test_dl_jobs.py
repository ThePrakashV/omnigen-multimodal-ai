"""Phase 24C: training job queue (fake trainer for the queue logic, real trainer for 2 tests)."""
import asyncio
import json
import threading
import time

import pytest

from src.core.exceptions import BadRequestError, ConflictError, NotFoundError
from src.dl_studio import jobs as jobs_module
from src.dl_studio.jobs import DlJobManager, JobLimits, job_summary
from src.dl_studio.trainer import TrainingCancelled, TrainingDiverged, TrainLimits, TrainOutcome

MODEL = {"arch": "ann"}
TRAIN = {"dataset": "tabular_classification", "epochs": 2}


def fake_result(arch: str = "ann", task: str = "classification", epochs: int = 2) -> dict:
    return {
        "kind": "dl",
        "arch": arch,
        "task": task,
        "metrics": {"accuracy": 0.9},
        "history": [{"epoch": i + 1} for i in range(epochs)],
        "notes": [],
        "resources": {"available": False},
    }


class FakeTracker:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[dict] = []
        self.fail = fail

    def log(self, **kwargs) -> str:
        if self.fail:
            raise RuntimeError("secret internal path D:\\x")
        self.calls.append(kwargs)
        return f"{len(self.calls):032x}"


class Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[int, dict]] = []

    async def __call__(self, user_id: int, message: dict) -> None:
        self.events.append((user_id, message))

    def types(self, user_id: int | None = None) -> list[str]:
        return [m["type"] for u, m in self.events if user_id in (None, u)]


class FakeTrain:
    """A fake train_model(): emits epochs, can block until released, and obeys the cancel flag."""

    def __init__(self, epochs: int = 2, block: bool = False, raises: Exception | None = None) -> None:
        self.epochs, self.block, self.raises = epochs, block, raises
        self.release = threading.Event()
        self.started = threading.Event()
        self.saw_cancel = False
        self.calls: list[tuple] = []
        self.running = 0
        self.max_running = 0
        self._lock = threading.Lock()

    def __call__(self, spec, config, *, limits, cancel, on_epoch):
        with self._lock:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        self.calls.append((spec, config))
        self.started.set()
        try:
            for epoch in range(1, self.epochs + 1):
                on_epoch({"epoch": epoch, "train_loss": 1.0 / epoch, "val_loss": 1.1 / epoch,
                          "train_metric": 0.5, "val_metric": 0.4, "seconds": 0.01})
            if self.block:
                deadline = time.monotonic() + 10
                while not self.release.is_set():
                    if cancel.is_set():
                        self.saw_cancel = True
                        raise TrainingCancelled(self.epochs)
                    assert time.monotonic() < deadline, "fake trainer was never released"
                    time.sleep(0.005)
            if self.raises is not None:
                raise self.raises
            return TrainOutcome(result=fake_result(config_arch(spec), spec.task, self.epochs),
                                model=object(), dataset=None)
        finally:
            with self._lock:
                self.running -= 1


def config_arch(spec) -> str:
    return spec.arch


@pytest.fixture
def parts():
    return FakeTracker(), Recorder(), FakeTrain()


def make_manager(parts, limits=JobLimits(), notify=None):
    tracker, recorder, fake = parts
    return DlJobManager(tracker, limits, TrainLimits(threads=2), notify=notify or recorder, train_fn=fake)


async def wait_finished(manager, user_id, job_id, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.get(user_id, job_id)
        if job.status not in jobs_module.ACTIVE:
            return job
        await asyncio.sleep(0.01)
    raise AssertionError("job did not finish")


async def wait_status(manager, user_id, job_id, status, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if manager.get(user_id, job_id).status == status:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"job never reached {status}")


async def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never became true")


# ------------------------------------------------------------------ success
def test_job_trains_logs_and_pushes_every_epoch(parts):
    tracker, recorder, fake = parts

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, MODEL, TRAIN)
        assert job.status == "queued"
        return await wait_finished(manager, 1, job.id)

    job = asyncio.run(scenario())
    assert job.status == "succeeded" and job.error is None
    assert job.run_id == f"{1:032x}" and job.tracking_error is None
    assert job.elapsed_ms is not None and job.finished_at is not None
    assert job.outcome is not None and job.result["metrics"]["accuracy"] == 0.9
    assert [row["epoch"] for row in job.history] == [1, 2]
    call = tracker.calls[0]
    assert call["user_id"] == 1 and call["result"]["arch"] == "ann"
    assert recorder.types(1) == ["dl_status", "dl_status", "dl_progress", "dl_progress", "dl_done"]
    progress = [m for _u, m in recorder.events if m["type"] == "dl_progress"]
    assert [m["epoch"] for m in progress] == [1, 2]
    assert all(m["epochs"] == 2 and m["metric_name"] == "accuracy" and m["job_id"] == job.id for m in progress)
    assert {"train_loss", "val_loss", "train_metric", "val_metric"} <= set(progress[0])
    done = recorder.events[-1][1]
    assert done["run_id"] == job.run_id and done["metrics"]["accuracy"] == 0.9


def test_the_trainer_gets_the_checked_settings_and_a_cancel_flag(parts):
    tracker, recorder, fake = parts
    seen = {}
    real_call = fake.__call__

    def spy(spec, config, *, limits, cancel, on_epoch):
        seen.update(spec=spec, config=config, limits=limits, cancel=cancel)
        return real_call(spec, config, limits=limits, cancel=cancel, on_epoch=on_epoch)

    async def scenario():
        manager = DlJobManager(tracker, JobLimits(), TrainLimits(threads=3), notify=recorder, train_fn=spy)
        job = await manager.submit(1, {"arch": "ann", "dropout": 0.1}, {"dataset": "tabular_classification", "epochs": 3})
        await wait_finished(manager, 1, job.id)

    asyncio.run(scenario())
    assert seen["spec"].arch == "ann" and seen["spec"].dropout == 0.1
    assert seen["config"].epochs == 3 and seen["limits"].threads == 3
    assert isinstance(seen["cancel"], threading.Event)


def test_summary_is_small_and_json_safe(parts):
    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, MODEL, TRAIN)
        return await wait_finished(manager, 1, job.id)

    summary = job_summary(asyncio.run(scenario()))
    json.dumps(summary)
    assert "result" not in summary and "outcome" not in summary and "cancel_event" not in summary
    assert summary["arch"] == "ann" and summary["dataset"] == "tabular_classification"
    assert summary["epochs"] == 2 and summary["epochs_done"] == 2 and len(summary["history"]) == 2
    assert summary["metrics"]["accuracy"] == 0.9 and summary["status"] == "succeeded"


# ------------------------------------------------------- validation at submit
@pytest.mark.parametrize(
    "model, training",
    [
        ({"arch": "gpt"}, TRAIN),
        (MODEL, {"dataset": "nope"}),
        (MODEL, None),
        (None, TRAIN),
        (MODEL, {"dataset": "digits", "epochs": 999}),
        ({"arch": "lstm"}, {"dataset": "digits"}),
        ({"arch": "ann", "task": "regression"}, {"dataset": "tabular_classification"}),
        (MODEL, {"dataset": "tabular_classification", "unknown": 1}),
    ],
)
def test_bad_settings_are_rejected_before_queueing(parts, model, training):
    tracker, recorder, fake = parts

    async def scenario():
        manager = make_manager(parts)
        with pytest.raises(BadRequestError):
            await manager.submit(1, model, training)
        return manager

    manager = asyncio.run(scenario())
    assert manager.list_for_user(1) == []
    assert recorder.events == [] and fake.calls == []


# ------------------------------------------------------------------ limits
def test_per_user_limit_and_full_queue(parts):
    tracker, recorder, fake = parts
    fake.block = True

    async def scenario():
        manager = make_manager(parts, JobLimits(max_active_per_user=2, max_queue=3))
        await manager.submit(1, MODEL, TRAIN)
        await manager.submit(1, MODEL, TRAIN)
        with pytest.raises(ConflictError):  # user 1 already has 2 active jobs
            await manager.submit(1, MODEL, TRAIN)
        await manager.submit(2, MODEL, TRAIN)  # another user is fine: 3 active in total
        with pytest.raises(ConflictError, match="full"):
            await manager.submit(3, MODEL, TRAIN)
        fake.release.set()
        for job in manager.list_for_user(1) + manager.list_for_user(2):
            await wait_finished(manager, job.user_id, job.id)

    asyncio.run(scenario())


def test_only_one_training_runs_at_a_time(parts):
    tracker, recorder, fake = parts
    fake.block = True

    async def scenario():
        manager = make_manager(parts, JobLimits(max_active_per_user=5, max_queue=10))
        jobs = [await manager.submit(1 + i % 2, MODEL, TRAIN) for i in range(3)]
        await wait_until(fake.started.is_set)
        await asyncio.sleep(0.15)
        assert fake.max_running == 1
        assert sum(1 for j in jobs if j.status == "running") == 1
        fake.release.set()
        for job in jobs:
            await wait_finished(manager, job.user_id, job.id)

    asyncio.run(scenario())
    assert fake.max_running == 1 and len(fake.calls) == 3


# ------------------------------------------------------------------ cancel
def test_cancel_a_queued_job_is_immediate(parts):
    tracker, recorder, fake = parts
    fake.block = True

    async def scenario():
        manager = make_manager(parts, JobLimits(max_active_per_user=5))
        first = await manager.submit(1, MODEL, TRAIN)
        await wait_status(manager, 1, first.id, "running")
        second = await manager.submit(1, MODEL, TRAIN)
        assert second.status == "queued"
        cancelled = await manager.cancel(1, second.id)
        assert cancelled.status == "cancelled" and cancelled.finished_at is not None
        fake.release.set()
        await wait_finished(manager, 1, first.id)
        return manager, first, second

    manager, first, second = asyncio.run(scenario())
    assert first.status == "succeeded" and second.status == "cancelled"
    assert len(fake.calls) == 1 and len(tracker.calls) == 1  # the cancelled job never trained
    second_types = [m["type"] for _u, m in recorder.events if m["job_id"] == second.id]
    assert second_types == ["dl_status", "dl_cancelled"]


def test_cancel_a_running_job_stops_the_trainer_and_logs_nothing(parts):
    tracker, recorder, fake = parts
    fake.block = True

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, MODEL, TRAIN)
        await wait_status(manager, 1, job.id, "running")
        await wait_until(lambda: len(job.history) == 2)
        answer = await manager.cancel(1, job.id)
        assert answer.cancel_requested is True  # the stop happens a moment later
        finished = await wait_finished(manager, 1, job.id)
        # the queue is free again
        fake.block = False
        next_job = await manager.submit(1, MODEL, TRAIN)
        await wait_finished(manager, 1, next_job.id)
        return finished, next_job

    job, next_job = asyncio.run(scenario())
    assert job.status == "cancelled" and job.result is None and job.outcome is None
    assert fake.saw_cancel is True
    assert next_job.status == "succeeded"
    assert len(tracker.calls) == 1  # only the second job was logged
    types = [m["type"] for _u, m in recorder.events if m["job_id"] == job.id]
    assert types[-1] == "dl_cancelled" and "dl_done" not in types and "dl_error" not in types


def test_cancel_a_finished_job_is_a_conflict(parts):
    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, MODEL, TRAIN)
        await wait_finished(manager, 1, job.id)
        with pytest.raises(ConflictError):
            await manager.cancel(1, job.id)

    asyncio.run(scenario())


# ------------------------------------------------------------------ failures
def test_diverged_training_is_a_clear_failure(parts):
    tracker, recorder, fake = parts
    fake.raises = TrainingDiverged("The loss became NaN")

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, MODEL, TRAIN)
        return await wait_finished(manager, 1, job.id)

    job = asyncio.run(scenario())
    assert job.status == "failed" and job.error_code == "training_diverged"
    assert job.error == "The loss became NaN"
    assert tracker.calls == [] and job.result is None
    last = recorder.events[-1][1]
    assert last["type"] == "dl_error" and last["code"] == "training_diverged"


def test_a_crash_is_hidden_from_the_user_and_the_queue_survives(parts):
    tracker, recorder, fake = parts
    fake.raises = RuntimeError("secret D:\\x")

    async def scenario():
        manager = make_manager(parts)
        bad = await manager.submit(1, MODEL, TRAIN)
        bad = await wait_finished(manager, 1, bad.id)
        fake.raises = None
        good = await manager.submit(1, MODEL, TRAIN)
        good = await wait_finished(manager, 1, good.id)
        return bad, good

    bad, good = asyncio.run(scenario())
    assert bad.status == "failed" and bad.error_code == "internal_error" and bad.error == "Training failed"
    assert "secret" not in json.dumps(recorder.events, default=str)
    assert good.status == "succeeded"


def test_a_known_error_inside_training_keeps_its_message(parts):
    tracker, recorder, fake = parts
    fake.raises = BadRequestError("This network has 9,999,999 parameters. The limit is 500,000.")

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, MODEL, TRAIN)
        return await wait_finished(manager, 1, job.id)

    job = asyncio.run(scenario())
    assert job.status == "failed" and job.error_code == "bad_request" and "parameters" in job.error


def test_history_failure_does_not_lose_the_result():
    tracker, recorder, fake = FakeTracker(fail=True), Recorder(), FakeTrain()

    async def scenario():
        manager = make_manager((tracker, recorder, fake))
        job = await manager.submit(1, MODEL, TRAIN)
        return await wait_finished(manager, 1, job.id)

    job = asyncio.run(scenario())
    assert job.status == "succeeded" and job.run_id is None and job.result is not None
    assert job.tracking_error is not None and "secret" not in job.tracking_error
    assert recorder.events[-1][1]["type"] == "dl_done" and recorder.events[-1][1]["run_id"] is None


def test_a_broken_websocket_does_not_break_the_job(parts):
    async def broken(_user_id, _message):
        raise RuntimeError("socket is gone")

    async def scenario():
        manager = make_manager(parts, notify=broken)
        job = await manager.submit(1, MODEL, TRAIN)
        return await wait_finished(manager, 1, job.id)

    assert asyncio.run(scenario()).status == "succeeded"


# ------------------------------------------------------------------ ownership
def test_jobs_of_other_users_look_missing(parts):
    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, MODEL, TRAIN)
        await wait_finished(manager, 1, job.id)
        with pytest.raises(NotFoundError):
            manager.get(2, job.id)
        with pytest.raises(NotFoundError):
            await manager.cancel(2, job.id)
        with pytest.raises(NotFoundError):
            manager.delete(2, job.id)
        with pytest.raises(NotFoundError):
            manager.get(1, "0" * 32)
        assert manager.list_for_user(2) == [] and len(manager.list_for_user(1)) == 1

    asyncio.run(scenario())


def test_delete_needs_a_finished_job(parts):
    tracker, recorder, fake = parts
    fake.block = True

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, MODEL, TRAIN)
        await wait_status(manager, 1, job.id, "running")
        with pytest.raises(ConflictError):
            manager.delete(1, job.id)
        fake.release.set()
        await wait_finished(manager, 1, job.id)
        manager.delete(1, job.id)
        with pytest.raises(NotFoundError):
            manager.get(1, job.id)

    asyncio.run(scenario())


def test_only_the_newest_finished_jobs_are_kept(parts):
    async def scenario():
        manager = make_manager(parts, JobLimits(max_kept_per_user=2))
        ids = []
        for _ in range(4):
            job = await manager.submit(1, MODEL, TRAIN)
            await wait_finished(manager, 1, job.id)
            ids.append(job.id)
        return manager, ids

    manager, ids = asyncio.run(scenario())
    kept = [j.id for j in manager.list_for_user(1)]
    assert kept == [ids[3], ids[2]]


def test_shared_manager_uses_the_settings(monkeypatch):
    monkeypatch.setattr(jobs_module, "_manager", None)
    from src.core.config import get_settings

    manager = jobs_module.get_dl_job_manager()
    assert manager is jobs_module.get_dl_job_manager()
    settings = get_settings()
    assert manager._train_limits.threads == settings.dl_torch_threads
    assert manager._train_limits.max_epochs == settings.dl_max_epochs
    assert manager._limits.max_queue == settings.dl_max_queue
    monkeypatch.setattr(jobs_module, "_manager", None)


# ---------------------------------------------- the REAL trainer (needs torch)
def test_real_trainer_job_end_to_end():
    tracker, recorder = FakeTracker(), Recorder()

    async def scenario():
        manager = DlJobManager(tracker, JobLimits(), TrainLimits(threads=2), notify=recorder)
        job = await manager.submit(1, MODEL, {"dataset": "tabular_classification", "epochs": 3})
        return await wait_finished(manager, 1, job.id, timeout=60)

    job = asyncio.run(scenario())
    assert job.status == "succeeded"
    assert recorder.types(1) == ["dl_status", "dl_status", "dl_progress", "dl_progress", "dl_progress", "dl_done"]
    assert len(job.history) == 3 and job.result["epochs_done"] == 3
    logged = tracker.calls[0]["result"]
    assert logged["arch"] == "ann" and len(logged["history"]) == 3 and "accuracy" in logged["metrics"]
    json.dumps(job_summary(job))


def test_real_trainer_job_can_be_cancelled_while_running():
    tracker, recorder = FakeTracker(), Recorder()

    async def scenario():
        manager = DlJobManager(tracker, JobLimits(), TrainLimits(threads=2), notify=recorder)
        job = await manager.submit(1, {"arch": "cnn"}, {"dataset": "digits", "epochs": 30, "batch_size": 16})
        await wait_until(lambda: len(job.history) >= 1, timeout=60)
        started = time.perf_counter()
        await manager.cancel(1, job.id)
        finished = await wait_finished(manager, 1, job.id, timeout=30)
        return finished, time.perf_counter() - started

    job, seconds = asyncio.run(scenario())
    assert job.status == "cancelled" and job.result is None
    assert len(job.history) < 30 and tracker.calls == []
    assert seconds < 10
    assert recorder.types(1)[-1] == "dl_cancelled"