"""Phase 24D: Deep Learning Studio routes (fake job manager and history, no training)."""
import uuid
from types import SimpleNamespace

import pytest

from src.api.deps import get_current_user
from src.api.routes import dl_studio as route
from src.core.config import get_settings
from src.core.exceptions import ConflictError, NotFoundError
from src.dl_studio import jobs as jobs_module
from src.dl_studio.jobs import Job, check_choice
from src.dl_studio.specs import ModelSpec
from src.dl_studio.trainer import TrainConfig
from src.main import app

BASE = "/api/v1/dl"
MODEL = {"arch": "ann"}
TRAIN = {"dataset": "tabular_classification", "epochs": 2}


class FakeManager:
    """Same interface as DlJobManager, but no background tasks (a TestClient request ends its loop)."""

    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.max_active = 2

    async def submit(self, user_id, model, training):
        spec = ModelSpec.from_dict(model)
        config = TrainConfig.from_dict(training)
        check_choice(spec, config)
        waiting = sum(1 for j in self.jobs.values() if j.user_id == user_id and j.status == "queued")
        if waiting >= self.max_active:
            raise ConflictError("You already have training jobs waiting.")
        job = Job(id=uuid.uuid4().hex, seq=len(self.jobs) + 1, user_id=user_id, spec=spec, config=config)
        self.jobs[job.id] = job
        return job

    def get(self, user_id, job_id):
        job = self.jobs.get(job_id)
        if job is None or job.user_id != user_id:
            raise NotFoundError("Training job not found")
        return job

    def list_for_user(self, user_id):
        return sorted((j for j in self.jobs.values() if j.user_id == user_id), key=lambda j: -j.seq)

    async def cancel(self, user_id, job_id):
        job = self.get(user_id, job_id)
        if job.status not in jobs_module.ACTIVE:
            raise ConflictError("This job has already finished")
        job.cancel_requested = True
        job.status = "cancelled"
        return job

    def delete(self, user_id, job_id):
        job = self.get(user_id, job_id)
        if job.status in jobs_module.ACTIVE:
            raise ConflictError("Cancel the job before deleting it")
        del self.jobs[job_id]


class FakeHistory:
    def __init__(self) -> None:
        self.runs: dict[str, dict] = {}

    def add(self, user_id: int, **extra) -> str:
        run_id = uuid.uuid4().hex
        self.runs[run_id] = {"user_id": user_id, "run_id": run_id, "arch": "ann", "result": {"metrics": {"accuracy": 0.9}}, **extra}
        return run_id

    def list_runs(self, user_id, limit=50):
        rows = [r for r in self.runs.values() if r["user_id"] == user_id]
        return [{k: v for k, v in r.items() if k not in ("user_id", "result")} for r in rows][:limit]

    def get_run(self, user_id, run_id):
        run = self.runs.get(run_id)
        if run is None or run["user_id"] != user_id:
            raise NotFoundError("Run not found")
        return {k: v for k, v in run.items() if k != "user_id"}

    def delete_run(self, user_id, run_id):
        self.get_run(user_id, run_id)
        del self.runs[run_id]


class Who:
    """The logged-in user; tests can switch it to check isolation between users."""

    def __init__(self) -> None:
        self.id = 1


@pytest.fixture()
def env(client):
    who = Who()
    manager = FakeManager()
    history = FakeHistory()
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=who.id, role="user", is_active=True)
    app.dependency_overrides[route.get_manager] = lambda: manager
    app.dependency_overrides[route.get_history] = lambda: history
    yield SimpleNamespace(client=client, who=who, manager=manager, history=history)
    for dependency in (get_current_user, route.get_manager, route.get_history):
        app.dependency_overrides.pop(dependency, None)


def submit(env, model=MODEL, training=TRAIN):
    return env.client.post(f"{BASE}/jobs", json={"model": model, "training": training})


# --------------------------------------------------------------------- auth
@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/status"), ("post", "/jobs"), ("get", "/jobs"), ("get", "/jobs/x"),
        ("get", "/jobs/x/result"), ("post", "/jobs/x/cancel"), ("delete", "/jobs/x"),
        ("get", "/runs"), ("get", "/runs/x"), ("delete", "/runs/x"),
    ],
)
def test_every_route_needs_login(client, method, path):
    assert getattr(client, method)(BASE + path).status_code == 401


# ------------------------------------------------------------------- status
def test_status_lists_limits_and_choices(env):
    body = env.client.get(f"{BASE}/status").json()
    settings = get_settings()
    assert body["limits"]["max_epochs"] == settings.dl_max_epochs
    assert body["limits"]["max_params"] == settings.dl_max_params
    assert body["limits"]["torch_threads"] == settings.dl_torch_threads
    assert body["architectures"] == ["ann", "cnn", "rnn", "lstm", "transformer"]
    assert body["tasks"] == ["classification", "regression"]
    assert body["model_defaults"]["ann"]["hidden_sizes"] == [32, 16]
    assert body["model_defaults"]["transformer"]["n_heads"] == 2
    assert body["model_limits"]["heads"] == [1, 2, 4, 8]
    assert body["training"]["optimizers"] == ["adam", "adamw", "sgd"]
    assert body["training"]["defaults"] == {"epochs": 10, "batch_size": 64, "learning_rate": 0.01, "optimizer": "adam", "seed": 42}
    names = {d["name"] for d in body["datasets"]}
    assert names == {"digits", "tabular_classification", "tabular_regression", "waves", "sine_next"}
    digits = next(d for d in body["datasets"] if d["name"] == "digits")
    assert digits["archs"] == ["cnn", "ann"] and digits["task"] == "classification"


# --------------------------------------------------------------------- jobs
def test_submit_list_get_cancel_delete(env):
    response = submit(env)
    assert response.status_code == 202
    job = response.json()
    assert job["status"] == "queued" and job["arch"] == "ann" and job["dataset"] == "tabular_classification"
    assert job["epochs"] == 2 and job["epochs_done"] == 0 and job["history"] == []
    assert len(job["id"]) == 32
    for secret in ("outcome", "cancel_event", "result", "spec", "config"):
        assert secret not in job

    assert [j["id"] for j in env.client.get(f"{BASE}/jobs").json()["jobs"]] == [job["id"]]
    assert env.client.get(f"{BASE}/jobs/{job['id']}").json()["id"] == job["id"]
    assert env.client.delete(f"{BASE}/jobs/{job['id']}").status_code == 409  # still waiting

    cancelled = env.client.post(f"{BASE}/jobs/{job['id']}/cancel")
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"
    assert cancelled.json()["cancel_requested"] is True
    assert env.client.post(f"{BASE}/jobs/{job['id']}/cancel").status_code == 409
    assert env.client.delete(f"{BASE}/jobs/{job['id']}").status_code == 204
    assert env.client.get(f"{BASE}/jobs/{job['id']}").status_code == 404


def test_live_progress_is_visible_by_polling(env):
    job = submit(env).json()
    env.manager.jobs[job["id"]].history.append({"epoch": 1, "train_loss": 0.9, "val_loss": 1.0, "train_metric": 0.5, "val_metric": 0.4, "seconds": 0.1})
    polled = env.client.get(f"{BASE}/jobs/{job['id']}").json()
    assert polled["epochs_done"] == 1 and polled["history"][0]["val_loss"] == 1.0


@pytest.mark.parametrize(
    "model, training",
    [
        ({"arch": "gpt"}, TRAIN),
        ({"arch": "ann", "unknown": 1}, TRAIN),
        ({"arch": "ann", "hidden_sizes": [0]}, TRAIN),
        (MODEL, {"dataset": "nope"}),
        (MODEL, {"dataset": "tabular_classification", "epochs": 100000}),
        (MODEL, {"dataset": "tabular_classification", "learning_rate": 50}),
        ({"arch": "lstm"}, {"dataset": "digits"}),
        ({"arch": "ann", "task": "regression"}, {"dataset": "tabular_classification"}),
    ],
)
def test_bad_settings_are_a_400(env, model, training):
    response = submit(env, model, training)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"
    assert env.manager.jobs == {}


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"model": MODEL},
        {"training": TRAIN},
        {"model": "ann", "training": TRAIN},
        {"model": MODEL, "training": TRAIN, "extra": 1},
        {"model": None, "training": TRAIN},
    ],
)
def test_malformed_bodies_are_a_422(env, body):
    assert env.client.post(f"{BASE}/jobs", json=body).status_code == 422


def test_waiting_limit_is_a_409(env):
    assert submit(env).status_code == 202
    assert submit(env).status_code == 202
    third = submit(env)
    assert third.status_code == 409 and third.json()["error"]["code"] == "conflict"


def test_users_cannot_see_or_touch_each_others_jobs(env):
    job = submit(env).json()
    env.who.id = 2
    assert env.client.get(f"{BASE}/jobs").json() == {"jobs": []}
    for call in (
        lambda: env.client.get(f"{BASE}/jobs/{job['id']}"),
        lambda: env.client.get(f"{BASE}/jobs/{job['id']}/result"),
        lambda: env.client.post(f"{BASE}/jobs/{job['id']}/cancel"),
        lambda: env.client.delete(f"{BASE}/jobs/{job['id']}"),
    ):
        assert call().status_code == 404
    env.who.id = 1
    assert env.client.get(f"{BASE}/jobs/{job['id']}").status_code == 200  # still there


def test_result_needs_a_finished_job(env):
    job = submit(env).json()
    waiting = env.client.get(f"{BASE}/jobs/{job['id']}/result")
    assert waiting.status_code == 409 and "queued" in waiting.json()["error"]["message"]

    stored = env.manager.jobs[job["id"]]
    stored.status = "succeeded"
    stored.result = {"kind": "dl", "metrics": {"accuracy": 0.9}, "history": [{"epoch": 1}], "confusion_matrix": [[1, 0], [0, 1]]}
    done = env.client.get(f"{BASE}/jobs/{job['id']}/result")
    assert done.status_code == 200
    body = done.json()
    assert body["result"]["confusion_matrix"] == [[1, 0], [0, 1]]
    assert body["job"]["metrics"]["accuracy"] == 0.9 and body["job"]["id"] == job["id"]


def test_odd_job_ids(env):
    assert env.client.get(f"{BASE}/jobs/not-an-id").status_code == 404
    assert env.client.get(f"{BASE}/jobs/..%2Fx").status_code in (404, 422)
    assert env.client.get(f"{BASE}/jobs/{'a' * 65}").status_code == 422


# -------------------------------------------------------------------- history
def test_runs_list_get_delete(env):
    run_id = env.history.add(1)
    other = env.history.add(2)
    listed = env.client.get(f"{BASE}/runs").json()["runs"]
    assert [r["run_id"] for r in listed] == [run_id]
    assert "result" not in listed[0] and "user_id" not in listed[0]

    full = env.client.get(f"{BASE}/runs/{run_id}").json()
    assert full["result"]["metrics"]["accuracy"] == 0.9 and "user_id" not in full

    assert env.client.get(f"{BASE}/runs/{other}").status_code == 404  # someone else's
    assert env.client.delete(f"{BASE}/runs/{other}").status_code == 404
    assert env.client.delete(f"{BASE}/runs/{run_id}").status_code == 204
    assert env.client.get(f"{BASE}/runs/{run_id}").status_code == 404
    assert other in env.history.runs  # untouched


def test_runs_limit_is_checked(env):
    for good in (1, 200):
        assert env.client.get(f"{BASE}/runs?limit={good}").status_code == 200
    for bad in (0, 201, -5, "x"):
        assert env.client.get(f"{BASE}/runs?limit={bad}").status_code == 422
    assert env.client.get(f"{BASE}/runs/{'a' * 65}").status_code == 422