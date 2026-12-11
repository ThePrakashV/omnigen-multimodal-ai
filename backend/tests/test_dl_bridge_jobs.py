"""Phase 24G: studio jobs that train on a dataset source (an ML Lab table). Fake trainer and source."""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from src.core.exceptions import BadRequestError
from src.dl_studio import jobs as jobs_module
from src.dl_studio.jobs import DlJobManager, JobLimits, check_choice, job_summary
from src.dl_studio.specs import ModelSpec
from src.dl_studio.trainer import TrainConfig, TrainLimits, TrainOutcome

MODEL = {"arch": "ann"}
SOURCE_ID = "a" * 32


class FakeSource:
    name = f"ml_lab:{SOURCE_ID}"

    def __init__(self, task: str = "classification", fail: Exception | None = None) -> None:
        self.task = task
        self.fail = fail
        self.loaded = 0
        self.load_thread: int | None = None
        self.dataset = SimpleNamespace(tag="bridged")

    def load(self):
        self.loaded += 1
        self.load_thread = threading.get_ident()
        if self.fail:
            raise self.fail
        return self.dataset

    def describe(self) -> dict:
        return {"kind": "ml_lab", "dataset_id": SOURCE_ID, "dataset_name": "table.csv", "task": self.task, "target": "label", "test_size": 0.2, "random_state": 42}


class FakeTracker:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def log(self, **kwargs) -> str:
        self.calls.append(kwargs)
        return f"{len(self.calls):032x}"


async def silent(_user_id, _message):
    return None


def result(spec) -> dict:
    return {"kind": "dl", "arch": spec.arch, "task": spec.task, "metrics": {"accuracy": 0.9}, "history": [], "notes": [], "resources": {}}


class SourceTrain:
    """train_model with the new 'dataset' argument."""

    def __init__(self) -> None:
        self.seen: list[tuple] = []

    def __call__(self, spec, config, *, limits, cancel, on_epoch, dataset=None):
        self.seen.append((config.dataset, dataset))
        on_epoch({"epoch": 1, "train_loss": 1.0, "val_loss": 1.0, "train_metric": 0.5, "val_metric": 0.5, "seconds": 0.01})
        return TrainOutcome(result=result(spec), model=object(), dataset=dataset)


def strict_train(spec, config, *, limits, cancel, on_epoch):
    """The old signature: passing 'dataset' to it would be a TypeError."""
    on_epoch({"epoch": 1, "train_loss": 1.0, "val_loss": 1.0, "train_metric": 0.5, "val_metric": 0.5, "seconds": 0.01})
    return TrainOutcome(result=result(spec), model=object(), dataset=None)


def manager_with(train_fn, tracker=None):
    return DlJobManager(tracker or FakeTracker(), JobLimits(max_active_per_user=5), TrainLimits(threads=2), notify=silent, train_fn=train_fn)


async def wait_finished(manager, user_id, job_id, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.get(user_id, job_id)
        if job.status not in jobs_module.ACTIVE:
            return job
        await asyncio.sleep(0.01)
    raise AssertionError("job did not finish")


def training(source) -> dict:
    return {"dataset": source.name, "epochs": 2}


def test_a_source_job_trains_on_the_dataset_of_its_source():
    source, train, tracker = FakeSource(), SourceTrain(), FakeTracker()

    async def scenario():
        manager = manager_with(train, tracker)
        job = await manager.submit(1, MODEL, training(source), source)
        assert job.source is source and job.config.dataset == source.name
        return await wait_finished(manager, 1, job.id)

    job = asyncio.run(scenario())
    assert job.status == "succeeded" and source.loaded == 1
    assert train.seen == [(source.name, source.dataset)]  # the prepared dataset reached the trainer
    assert tracker.calls[0]["result"]["arch"] == "ann"
    summary = job_summary(job)
    assert summary["source"] == source.describe() and summary["dataset"] == source.name


def test_the_table_is_prepared_in_the_worker_thread_not_in_the_server_loop():
    source = FakeSource()

    async def scenario():
        manager = manager_with(SourceTrain())
        loop_thread = threading.get_ident()
        job = await manager.submit(1, MODEL, training(source), source)
        await wait_finished(manager, 1, job.id)
        return loop_thread

    loop_thread = asyncio.run(scenario())
    assert source.load_thread is not None and source.load_thread != loop_thread


def test_built_in_jobs_do_not_get_a_dataset_argument():
    async def scenario():
        manager = manager_with(strict_train)  # raises TypeError if it is called with dataset=...
        job = await manager.submit(1, MODEL, {"dataset": "tabular_classification", "epochs": 2})
        return await wait_finished(manager, 1, job.id)

    job = asyncio.run(scenario())
    assert job.status == "succeeded" and job.source is None
    assert job_summary(job)["source"] is None


@pytest.mark.parametrize(
    "model, task",
    [({"arch": "lstm"}, "classification"), ({"arch": "cnn"}, "classification"), ({"arch": "ann", "task": "regression"}, "classification"), ({"arch": "ann"}, "regression")],
)
def test_a_source_needs_the_ann_and_the_same_task(model, task):
    source = FakeSource(task=task)

    async def scenario():
        manager = manager_with(SourceTrain())
        with pytest.raises(BadRequestError):
            await manager.submit(1, model, training(source), source)
        return manager

    manager = asyncio.run(scenario())
    assert manager.list_for_user(1) == [] and source.loaded == 0


def test_a_regression_source_with_a_regression_ann_is_accepted():
    source = FakeSource(task="regression")

    async def scenario():
        manager = manager_with(SourceTrain())
        job = await manager.submit(1, {"arch": "ann", "task": "regression"}, training(source), source)
        return await wait_finished(manager, 1, job.id)

    assert asyncio.run(scenario()).status == "succeeded"


def test_an_unreadable_table_fails_the_job_with_its_message_and_the_queue_survives():
    broken = FakeSource(fail=BadRequestError("After encoding the table has 300 columns, the studio allows 256."))
    good = FakeSource()

    async def scenario():
        manager = manager_with(SourceTrain())
        bad_job = await manager.submit(1, MODEL, training(broken), broken)
        bad_job = await wait_finished(manager, 1, bad_job.id)
        good_job = await manager.submit(1, MODEL, training(good), good)
        good_job = await wait_finished(manager, 1, good_job.id)
        return bad_job, good_job

    bad_job, good_job = asyncio.run(scenario())
    assert bad_job.status == "failed" and bad_job.error_code == "bad_request" and "300 columns" in bad_job.error
    assert good_job.status == "succeeded"


def test_a_cancelled_queued_source_job_never_reads_the_table():
    first, second = FakeSource(), FakeSource()
    release = threading.Event()

    def blocking(spec, config, *, limits, cancel, on_epoch, dataset=None):
        release.wait(5)
        return TrainOutcome(result=result(spec), model=object(), dataset=dataset)

    async def scenario():
        manager = manager_with(blocking)
        a = await manager.submit(1, MODEL, training(first), first)
        while manager.get(1, a.id).status != "running":
            await asyncio.sleep(0.01)
        b = await manager.submit(1, MODEL, training(second), second)
        await manager.cancel(1, b.id)
        release.set()
        await wait_finished(manager, 1, a.id)
        return manager.get(1, b.id)

    b = asyncio.run(scenario())
    assert b.status == "cancelled" and second.loaded == 0 and first.loaded == 1


def test_check_choice_without_a_source_is_unchanged():
    check_choice(ModelSpec.from_dict({"arch": "ann"}), TrainConfig(dataset="tabular_classification"))
    with pytest.raises(BadRequestError):
        check_choice(ModelSpec.from_dict({"arch": "ann"}), TrainConfig(dataset="ml_lab:" + SOURCE_ID))  # no source: not a built-in