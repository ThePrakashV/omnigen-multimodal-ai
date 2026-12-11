"""Phase 23D: training job queue (real dataset store in a temp folder, fake tracker and notifier)."""
import asyncio
import threading
import time

import numpy as np
import pandas as pd
import pytest

from src.core.exceptions import BadRequestError, ConflictError, NotFoundError
from src.ml_lab import jobs as jobs_module
from src.ml_lab.datasets import DatasetStore
from src.ml_lab.jobs import JobLimits, MlJobManager, job_summary
from src.ml_lab.validation import Limits

PRE = {"task": "classification", "target": "label"}
TRAIN = {"algorithm": "decision_tree"}


def csv_bytes(rows: int = 60) -> bytes:
    rng = np.random.default_rng(1)
    label = np.where(np.arange(rows) % 2 == 0, "yes", "no")
    frame = pd.DataFrame(
        {"x": np.where(label == "yes", 4.0, -4.0) + rng.normal(0, 1, rows), "label": label}
    )
    return frame.to_csv(index=False).encode("utf-8")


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


@pytest.fixture
def parts(tmp_path):
    store = DatasetStore(tmp_path / "ml", Limits(max_rows=1000), max_per_user=10)
    tracker = FakeTracker()
    recorder = Recorder()
    return store, tracker, recorder


def make_manager(parts, limits=JobLimits()):
    store, tracker, recorder = parts
    return MlJobManager(store, tracker, limits, notify=recorder)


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


class Gate:
    """A fake train(): blocks until released, and counts how many run at the same time."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.started = threading.Event()
        self.running = 0
        self.max_running = 0
        self._lock = threading.Lock()

    def __call__(self, frame, pre, config):
        with self._lock:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        self.started.set()
        try:
            assert self.release.wait(10), "gate never released"
            return {"task": config.task, "algorithm": config.algorithm, "metrics": {"accuracy": 0.9}, "charts": {}}
        finally:
            with self._lock:
                self.running -= 1


# ------------------------------------------------------------------ success
def test_job_runs_trains_and_logs(parts):
    store, tracker, recorder = parts
    meta = store.save(1, "people.csv", csv_bytes())

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, meta["id"], PRE, TRAIN)
        assert job.status == "queued" and job.dataset_name == "people.csv"
        done = await wait_finished(manager, 1, job.id)
        return manager, done

    manager, job = asyncio.run(scenario())
    assert job.status == "succeeded" and job.error is None
    assert job.result["metrics"]["accuracy"] >= 0.9
    assert job.run_id == f"{1:032x}" and job.tracking_error is None
    assert job.elapsed_ms is not None and job.finished_at is not None
    call = tracker.calls[0]
    assert call["user_id"] == 1 and call["dataset_id"] == meta["id"] and call["dataset_name"] == "people.csv"
    assert recorder.types(1) == ["ml_status", "ml_status", "ml_done"]
    assert recorder.events[-1][1]["run_id"] == job.run_id
    assert recorder.events[-1][1]["metrics"]["accuracy"] >= 0.9


def test_summary_is_small_and_json_safe(parts):
    import json

    store, _tracker, _recorder = parts
    meta = store.save(1, "people.csv", csv_bytes())

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, meta["id"], PRE, TRAIN)
        return await wait_finished(manager, 1, job.id)

    summary = job_summary(asyncio.run(scenario()))
    json.dumps(summary)
    assert "result" not in summary and "charts" not in json.dumps(summary)
    assert summary["task"] == "classification" and summary["algorithm"] == "decision_tree"
    assert summary["metrics"]["accuracy"] >= 0.9


# ------------------------------------------------------- validation at submit
def test_bad_settings_are_rejected_before_queueing(parts):
    store, _t, recorder = parts
    meta = store.save(1, "people.csv", csv_bytes())

    async def scenario():
        manager = make_manager(parts)
        for pre, train in (
            ({"task": "magic"}, TRAIN),
            (PRE, {"algorithm": "svm"}),
            (PRE, None),
            ({"task": "clustering"}, {"algorithm": "random_forest"}),
        ):
            with pytest.raises(BadRequestError):
                await manager.submit(1, meta["id"], pre, train)
        return manager

    manager = asyncio.run(scenario())
    assert manager.list_for_user(1) == [] and recorder.events == []


def test_unknown_or_foreign_dataset_is_404(parts):
    store, _t, _r = parts
    meta = store.save(1, "people.csv", csv_bytes())

    async def scenario():
        manager = make_manager(parts)
        for user, dataset in ((2, meta["id"]), (1, "b" * 32), (1, "../x")):
            with pytest.raises(NotFoundError):
                await manager.submit(user, dataset, PRE, TRAIN)

    asyncio.run(scenario())


def test_limits_per_user_and_queue(parts, monkeypatch):
    store, _t, _r = parts
    meta1 = store.save(1, "a.csv", csv_bytes())
    meta2 = store.save(2, "b.csv", csv_bytes())
    meta3 = store.save(3, "c.csv", csv_bytes())
    gate = Gate()
    monkeypatch.setattr(jobs_module, "train", gate)

    async def scenario():
        manager = make_manager(parts, JobLimits(max_active_per_user=2, max_queue=3))
        await manager.submit(1, meta1["id"], PRE, TRAIN)
        await manager.submit(1, meta1["id"], PRE, TRAIN)
        with pytest.raises(ConflictError, match="already have"):
            await manager.submit(1, meta1["id"], PRE, TRAIN)
        await manager.submit(2, meta2["id"], PRE, TRAIN)  # 3 active in total now
        with pytest.raises(ConflictError, match="queue is full"):
            await manager.submit(3, meta3["id"], PRE, TRAIN)
        gate.release.set()
        for job in manager.list_for_user(1) + manager.list_for_user(2):
            await wait_finished(manager, job.user_id, job.id)

    asyncio.run(scenario())


# ------------------------------------------------------------ one at a time
def test_only_one_training_runs_at_a_time(parts, monkeypatch):
    store, tracker, _r = parts
    meta = store.save(1, "a.csv", csv_bytes())
    other = store.save(2, "b.csv", csv_bytes())
    gate = Gate()
    monkeypatch.setattr(jobs_module, "train", gate)

    async def scenario():
        manager = make_manager(parts)
        first = await manager.submit(1, meta["id"], PRE, TRAIN)
        second = await manager.submit(2, other["id"], PRE, TRAIN)
        await asyncio.to_thread(gate.started.wait, 10)
        await wait_status(manager, 1, first.id, "running")
        assert manager.get(2, second.id).status == "queued"  # waits for its turn
        await asyncio.sleep(0.1)
        gate.release.set()
        await wait_finished(manager, 1, first.id)
        await wait_finished(manager, 2, second.id)

    asyncio.run(scenario())
    assert gate.max_running == 1
    assert len(tracker.calls) == 2


# ------------------------------------------------------------------ cancel
def test_cancel_queued_job_at_once(parts, monkeypatch):
    store, tracker, recorder = parts
    meta = store.save(1, "a.csv", csv_bytes())
    other = store.save(2, "b.csv", csv_bytes())
    gate = Gate()
    monkeypatch.setattr(jobs_module, "train", gate)

    async def scenario():
        manager = make_manager(parts)
        first = await manager.submit(1, meta["id"], PRE, TRAIN)
        second = await manager.submit(2, other["id"], PRE, TRAIN)
        await asyncio.to_thread(gate.started.wait, 10)
        cancelled = await manager.cancel(2, second.id)
        assert cancelled.status == "cancelled" and cancelled.finished_at is not None
        gate.release.set()
        await wait_finished(manager, 1, first.id)
        return manager, first, second

    manager, first, second = asyncio.run(scenario())
    assert first.status == "succeeded" and second.status == "cancelled"
    assert len(tracker.calls) == 1  # the cancelled job was never trained or logged
    assert "ml_cancelled" in recorder.types(2)


def test_cancel_running_job_drops_its_result(parts, monkeypatch):
    store, tracker, recorder = parts
    meta = store.save(1, "a.csv", csv_bytes())
    gate = Gate()
    monkeypatch.setattr(jobs_module, "train", gate)

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, meta["id"], PRE, TRAIN)
        await asyncio.to_thread(gate.started.wait, 10)
        await wait_status(manager, 1, job.id, "running")
        answer = await manager.cancel(1, job.id)
        assert answer.status == "running" and answer.cancel_requested is True  # honest: it cannot stop
        gate.release.set()
        return await wait_finished(manager, 1, job.id)

    job = asyncio.run(scenario())
    assert job.status == "cancelled" and job.result is None and job.run_id is None
    assert tracker.calls == []
    assert recorder.types(1)[-1] == "ml_cancelled"


def test_cancel_finished_job_is_409_and_foreign_is_404(parts):
    store, _t, _r = parts
    meta = store.save(1, "a.csv", csv_bytes())

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, meta["id"], PRE, TRAIN)
        await wait_finished(manager, 1, job.id)
        with pytest.raises(ConflictError):
            await manager.cancel(1, job.id)
        with pytest.raises(NotFoundError):
            await manager.cancel(2, job.id)

    asyncio.run(scenario())


# ----------------------------------------------------------------- failures
def test_expected_error_becomes_a_failed_job(parts):
    store, tracker, recorder = parts
    meta = store.save(1, "people.csv", csv_bytes())

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, meta["id"], {"task": "classification", "target": "nope"}, TRAIN)
        return await wait_finished(manager, 1, job.id)

    job = asyncio.run(scenario())
    assert job.status == "failed" and job.error_code == "bad_request"
    assert "does not exist" in job.error
    assert tracker.calls == [] and recorder.types(1)[-1] == "ml_error"


def test_unexpected_error_does_not_leak_details(parts, monkeypatch):
    store, _t, recorder = parts
    meta = store.save(1, "people.csv", csv_bytes())

    def crash(*args, **kwargs):
        raise RuntimeError("secret path D:\\private\\file.csv")

    monkeypatch.setattr(jobs_module, "train", crash)

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, meta["id"], PRE, TRAIN)
        return await wait_finished(manager, 1, job.id)

    job = asyncio.run(scenario())
    assert job.status == "failed" and job.error_code == "internal_error"
    assert job.error == "Training failed" and "secret" not in str(recorder.events)


def test_dataset_deleted_before_it_runs(parts, monkeypatch):
    store, _t, _r = parts
    meta = store.save(1, "a.csv", csv_bytes())
    other = store.save(2, "b.csv", csv_bytes())
    gate = Gate()
    monkeypatch.setattr(jobs_module, "train", gate)

    async def scenario():
        manager = make_manager(parts)
        first = await manager.submit(2, other["id"], PRE, TRAIN)
        second = await manager.submit(1, meta["id"], PRE, TRAIN)
        await asyncio.to_thread(gate.started.wait, 10)
        store.delete(1, meta["id"])  # gone while the job is waiting
        gate.release.set()
        await wait_finished(manager, 2, first.id)
        return await wait_finished(manager, 1, second.id)

    job = asyncio.run(scenario())
    assert job.status == "failed" and job.error_code == "not_found"


def test_tracking_failure_keeps_the_result(parts):
    store, tracker, _r = parts
    tracker.fail = True
    meta = store.save(1, "people.csv", csv_bytes())

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, meta["id"], PRE, TRAIN)
        return await wait_finished(manager, 1, job.id)

    job = asyncio.run(scenario())
    assert job.status == "succeeded" and job.result is not None and job.run_id is None
    assert job.tracking_error == "History could not be saved (RuntimeError)"
    assert "secret" not in job.tracking_error and "D:" not in job.tracking_error


def test_broken_notifier_does_not_break_the_job(parts):
    store, tracker, _r = parts
    meta = store.save(1, "people.csv", csv_bytes())

    async def broken(user_id, message):
        raise ConnectionError("no socket")

    async def scenario():
        manager = MlJobManager(store, tracker, JobLimits(), notify=broken)
        job = await manager.submit(1, meta["id"], PRE, TRAIN)
        return await wait_finished(manager, 1, job.id)

    assert asyncio.run(scenario()).status == "succeeded"


# ------------------------------------------------------------- bookkeeping
def test_get_list_delete_and_prune(parts):
    store, _t, _r = parts
    meta = store.save(1, "people.csv", csv_bytes())
    other = store.save(2, "o.csv", csv_bytes())

    async def scenario():
        manager = make_manager(parts, JobLimits(max_kept_per_user=2))
        ids = []
        for _ in range(4):
            job = await manager.submit(1, meta["id"], PRE, TRAIN)
            await wait_finished(manager, 1, job.id)
            ids.append(job.id)
        kept = [j.id for j in manager.list_for_user(1)]
        assert kept == [ids[3], ids[2]]  # newest first, only 2 kept
        with pytest.raises(NotFoundError):
            manager.get(1, ids[0])
        with pytest.raises(NotFoundError):
            manager.get(2, ids[3])  # someone else's job looks missing
        theirs = await manager.submit(2, other["id"], PRE, TRAIN)
        await wait_finished(manager, 2, theirs.id)
        assert [j.id for j in manager.list_for_user(2)] == [theirs.id]
        manager.delete(1, ids[3])
        with pytest.raises(NotFoundError):
            manager.get(1, ids[3])
        with pytest.raises(NotFoundError):
            manager.delete(2, ids[2])

    asyncio.run(scenario())


def test_delete_of_a_waiting_job_is_409(parts, monkeypatch):
    store, _t, _r = parts
    meta = store.save(1, "a.csv", csv_bytes())
    gate = Gate()
    monkeypatch.setattr(jobs_module, "train", gate)

    async def scenario():
        manager = make_manager(parts)
        job = await manager.submit(1, meta["id"], PRE, TRAIN)
        with pytest.raises(ConflictError, match="Cancel the job"):
            manager.delete(1, job.id)
        gate.release.set()
        await wait_finished(manager, 1, job.id)

    asyncio.run(scenario())