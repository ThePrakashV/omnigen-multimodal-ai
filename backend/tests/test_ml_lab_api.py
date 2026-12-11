"""Phase 23E: ML Lab routes (real dataset store in a temp folder, fake job manager and history)."""
import uuid
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.api.deps import get_current_user
from src.api.routes import ml_lab as route
from src.core.exceptions import ConflictError, NotFoundError
from src.main import app
from src.ml_lab import jobs as jobs_module
from src.ml_lab.datasets import DatasetStore, get_dataset_store
from src.ml_lab.history import get_ml_history
from src.ml_lab.jobs import Job, get_ml_job_manager
from src.ml_lab.preprocessing import PreprocessConfig
from src.ml_lab.training import TrainConfig
from src.ml_lab.validation import Limits

BASE = "/api/v1/ml"
PRE = {"task": "classification", "target": "label"}
TRAIN = {"algorithm": "decision_tree"}


def csv_bytes(rows: int = 60) -> bytes:
    rng = np.random.default_rng(1)
    label = np.where(np.arange(rows) % 2 == 0, "yes", "no")
    frame = pd.DataFrame(
        {
            "x": np.where(label == "yes", 4.0, -4.0) + rng.normal(0, 1, rows),
            "city": rng.choice(["A", "B", "C"], rows),
            "label": label,
        }
    )
    return frame.to_csv(index=False).encode("utf-8")


class FakeManager:
    """Same interface as MlJobManager, but no background tasks (a TestClient request ends its loop)."""

    def __init__(self, store: DatasetStore) -> None:
        self.store = store
        self.jobs: dict[str, Job] = {}
        self.max_active = 2

    async def submit(self, user_id, dataset_id, preprocess, training):
        pre = PreprocessConfig.from_dict(preprocess)
        config = TrainConfig.from_dict(pre.task, training)
        meta = self.store.get(user_id, dataset_id)
        if sum(1 for j in self.jobs.values() if j.user_id == user_id and j.status == "queued") >= self.max_active:
            raise ConflictError("You already have training jobs waiting.")
        job = Job(
            id=uuid.uuid4().hex, seq=len(self.jobs) + 1, user_id=user_id, dataset_id=dataset_id,
            dataset_name=meta["name"], preprocess=pre, training=config,
        )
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
        self.runs[run_id] = {"user_id": user_id, "run_id": run_id, "task": "classification", "result": {"metrics": {"accuracy": 0.9}}, **extra}
        return run_id

    def list_runs(self, user_id, limit=50):
        return [{k: v for k, v in r.items() if k not in ("user_id", "result")} for r in self.runs.values() if r["user_id"] == user_id][:limit]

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
def env(tmp_path, client):
    who = Who()
    store = DatasetStore(tmp_path / "ml", Limits(max_bytes=200_000, max_rows=1000, max_columns=10), max_per_user=3)
    manager = FakeManager(store)
    history = FakeHistory()
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=who.id, role="user", is_active=True)
    app.dependency_overrides[get_dataset_store] = lambda: store
    app.dependency_overrides[get_ml_job_manager] = lambda: manager
    app.dependency_overrides[get_ml_history] = lambda: history
    yield SimpleNamespace(client=client, who=who, store=store, manager=manager, history=history)
    for dependency in (get_current_user, get_dataset_store, get_ml_job_manager, get_ml_history):
        app.dependency_overrides.pop(dependency, None)


def upload(client, content=None, name="people.csv"):
    return client.post(f"{BASE}/datasets", files={"file": (name, csv_bytes() if content is None else content, "text/csv")})


# --------------------------------------------------------------------- auth
@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/status"), ("get", "/datasets"), ("post", "/datasets"), ("get", f"/datasets/{'a' * 32}"),
        ("get", f"/datasets/{'a' * 32}/profile"), ("delete", f"/datasets/{'a' * 32}"),
        ("post", "/preprocess/preview"), ("post", "/jobs"), ("get", "/jobs"), ("get", "/jobs/x"),
        ("get", "/jobs/x/result"), ("post", "/jobs/x/cancel"), ("delete", "/jobs/x"),
        ("get", "/runs"), ("get", "/runs/x"), ("delete", "/runs/x"),
    ],
)
def test_every_route_needs_login(client, method, path):
    assert getattr(client, method)(BASE + path).status_code == 401


# ------------------------------------------------------------------- status
def test_status_lists_limits_and_choices(env):
    body = env.client.get(f"{BASE}/status").json()
    assert body["limits"]["max_rows"] == 10_000 and body["limits"]["max_upload_bytes"] == 5 * 1024 * 1024
    assert body["preprocessing"]["tasks"] == ["classification", "regression", "clustering"]
    assert body["preprocessing"]["max_categories"] == 20
    assert "random_forest" in body["algorithms"]["classification"]
    assert body["algorithms"]["clustering"]["kmeans"]["n_clusters"]["default"] == 3


# ----------------------------------------------------------------- datasets
def test_upload_list_get_delete(env):
    response = upload(env.client)
    assert response.status_code == 201
    meta = response.json()
    assert meta["name"] == "people.csv" and meta["profile"]["rows"] == 60 and len(meta["id"]) == 32
    assert "path" not in str(meta).lower()

    listed = env.client.get(f"{BASE}/datasets").json()["datasets"]
    assert [d["id"] for d in listed] == [meta["id"]]
    assert env.client.get(f"{BASE}/datasets/{meta['id']}").json()["id"] == meta["id"]

    assert env.client.delete(f"{BASE}/datasets/{meta['id']}").status_code == 204
    assert env.client.get(f"{BASE}/datasets/{meta['id']}").status_code == 404
    assert env.client.delete(f"{BASE}/datasets/{meta['id']}").status_code == 404
    assert env.client.get(f"{BASE}/datasets").json() == {"datasets": []}


def test_dirty_file_name_is_cleaned(env):
    meta = upload(env.client, name="..\\..\\evil\\people.csv").json()
    assert meta["name"] == "people.csv"


@pytest.mark.parametrize(
    "content,name",
    [
        (b"", "a.csv"),
        (b"a,b\n", "a.csv"),
        (b"a,a\n1,2\n", "a.csv"),
        (b"a,b\n1,2,3\n", "a.csv"),
        (b"a,b\n\x00\x01\n", "a.csv"),
        (b"a,b\n1,2\n" * 5, "data.xlsx"),
        (b"a,b\n1,2\n" * 5, "data"),
    ],
)
def test_bad_uploads_are_400_and_store_nothing(env, content, name):
    response = upload(env.client, content, name)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"
    assert env.client.get(f"{BASE}/datasets").json() == {"datasets": []}


def test_too_many_columns_and_rows_and_bytes(env):
    wide = ",".join(f"c{i}" for i in range(11)) + "\n" + ",".join("1" for _ in range(11)) + "\n"
    assert upload(env.client, wide.encode()).status_code == 400
    tall = b"a,b\n" + b"1,2\n" * 1001
    assert upload(env.client, tall).status_code == 400
    huge = b"a,b\n" + b"1,2\n" * 100_000
    assert upload(env.client, huge).status_code in (400, 413)


def test_missing_file_field_is_422(env):
    assert env.client.post(f"{BASE}/datasets").status_code == 422


def test_dataset_limit_per_user_is_409(env):
    for i in range(3):
        assert upload(env.client, name=f"d{i}.csv").status_code == 201
    assert upload(env.client, name="d4.csv").status_code == 409


def test_datasets_are_private_to_their_owner(env):
    meta = upload(env.client).json()
    env.who.id = 2
    assert env.client.get(f"{BASE}/datasets").json() == {"datasets": []}
    for call in (
        lambda: env.client.get(f"{BASE}/datasets/{meta['id']}"),
        lambda: env.client.get(f"{BASE}/datasets/{meta['id']}/profile"),
        lambda: env.client.delete(f"{BASE}/datasets/{meta['id']}"),
    ):
        assert call().status_code == 404
    env.who.id = 1
    assert env.client.get(f"{BASE}/datasets/{meta['id']}").status_code == 200  # still there


def test_bad_and_long_ids(env):
    assert env.client.get(f"{BASE}/datasets/..%2Fx").status_code in (404, 422)
    assert env.client.get(f"{BASE}/datasets/not-an-id").status_code == 404
    assert env.client.get(f"{BASE}/datasets/{'a' * 65}").status_code == 422


def test_profile_uses_the_data_engine(env):
    meta = upload(env.client).json()
    body = env.client.get(f"{BASE}/datasets/{meta['id']}/profile").json()
    assert body["rows"] == 60 and body["column_count"] == 3
    assert [c["name"] for c in body["columns"]] == ["x", "city", "label"]
    assert body["columns"][0]["kind"] == "numeric" and body["columns"][0]["histogram"]["counts"]
    assert len(body["preview"]["rows"]) == 5


# ------------------------------------------------------------------ preview
def test_preview_shows_what_would_happen(env):
    meta = upload(env.client).json()
    body = {"dataset_id": meta["id"], "preprocess": {**PRE, "selection": "k_best", "k": 2}}
    response = env.client.post(f"{BASE}/preprocess/preview", json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["preview_only"] is True and result["rows_used"] == 60
    assert result["features_kept"] == 2 and result["scores"][0]["feature"] == "x"
    assert result["categorical_features"] == ["city"]


@pytest.mark.parametrize(
    "preprocess",
    [{"task": "magic"}, {**PRE, "scaling": "log"}, {**PRE, "unknown": 1}, {"task": "classification", "target": "nope"}],
)
def test_preview_bad_settings_are_400(env, preprocess):
    meta = upload(env.client).json()
    response = env.client.post(f"{BASE}/preprocess/preview", json={"dataset_id": meta["id"], "preprocess": preprocess})
    assert response.status_code == 400 and response.json()["error"]["code"] == "bad_request"


def test_preview_unknown_dataset_and_bad_body(env):
    assert env.client.post(f"{BASE}/preprocess/preview", json={"dataset_id": "b" * 32, "preprocess": PRE}).status_code == 404
    meta = upload(env.client).json()
    for body in (
        {"preprocess": PRE},
        {"dataset_id": meta["id"]},
        {"dataset_id": meta["id"], "preprocess": PRE, "extra": 1},
        {"dataset_id": "", "preprocess": PRE},
        {"dataset_id": meta["id"], "preprocess": "classification"},
    ):
        assert env.client.post(f"{BASE}/preprocess/preview", json=body).status_code == 422


def test_preview_of_someone_elses_dataset_is_404(env):
    meta = upload(env.client).json()
    env.who.id = 2
    assert env.client.post(f"{BASE}/preprocess/preview", json={"dataset_id": meta["id"], "preprocess": PRE}).status_code == 404


# --------------------------------------------------------------------- jobs
def submit(env, dataset_id, preprocess=PRE, training=TRAIN):
    return env.client.post(f"{BASE}/jobs", json={"dataset_id": dataset_id, "preprocess": preprocess, "training": training})


def test_submit_list_get_cancel_delete(env):
    meta = upload(env.client).json()
    response = submit(env, meta["id"])
    assert response.status_code == 202
    job = response.json()
    assert job["status"] == "queued" and job["dataset_name"] == "people.csv"
    assert job["task"] == "classification" and job["algorithm"] == "decision_tree"
    assert "result" not in job

    assert [j["id"] for j in env.client.get(f"{BASE}/jobs").json()["jobs"]] == [job["id"]]
    assert env.client.get(f"{BASE}/jobs/{job['id']}").json()["id"] == job["id"]
    assert env.client.delete(f"{BASE}/jobs/{job['id']}").status_code == 409  # still waiting

    cancelled = env.client.post(f"{BASE}/jobs/{job['id']}/cancel")
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"
    assert env.client.post(f"{BASE}/jobs/{job['id']}/cancel").status_code == 409
    assert env.client.delete(f"{BASE}/jobs/{job['id']}").status_code == 204
    assert env.client.get(f"{BASE}/jobs/{job['id']}").status_code == 404


@pytest.mark.parametrize(
    "preprocess,training",
    [
        ({"task": "magic"}, TRAIN),
        (PRE, {"algorithm": "svm"}),
        (PRE, {"algorithm": "knn", "params": {"n_neighbors": 0}}),
        ({"task": "clustering"}, {"algorithm": "random_forest"}),
    ],
)
def test_submit_bad_settings_are_400(env, preprocess, training):
    meta = upload(env.client).json()
    assert submit(env, meta["id"], preprocess, training).status_code == 400
    assert env.client.get(f"{BASE}/jobs").json() == {"jobs": []}


def test_submit_bad_body_and_unknown_dataset(env):
    assert env.client.post(f"{BASE}/jobs", json={"dataset_id": "b" * 32, "preprocess": PRE}).status_code == 422
    assert submit(env, "b" * 32).status_code == 404


def test_submit_over_the_active_limit_is_409(env):
    meta = upload(env.client).json()
    assert submit(env, meta["id"]).status_code == 202
    assert submit(env, meta["id"]).status_code == 202
    assert submit(env, meta["id"]).status_code == 409


def test_jobs_are_private_to_their_owner(env):
    meta = upload(env.client).json()
    job = submit(env, meta["id"]).json()
    env.who.id = 2
    assert env.client.get(f"{BASE}/jobs").json() == {"jobs": []}
    for call in (
        lambda: env.client.get(f"{BASE}/jobs/{job['id']}"),
        lambda: env.client.get(f"{BASE}/jobs/{job['id']}/result"),
        lambda: env.client.post(f"{BASE}/jobs/{job['id']}/cancel"),
        lambda: env.client.delete(f"{BASE}/jobs/{job['id']}"),
    ):
        assert call().status_code == 404
    assert submit(env, meta["id"]).status_code == 404  # nor can they train on the dataset


def test_result_only_when_the_job_succeeded(env):
    meta = upload(env.client).json()
    job = submit(env, meta["id"]).json()
    waiting = env.client.get(f"{BASE}/jobs/{job['id']}/result")
    assert waiting.status_code == 409 and "queued" in waiting.json()["error"]["message"]

    stored = env.manager.jobs[job["id"]]
    stored.status = "succeeded"
    stored.result = {"metrics": {"accuracy": 0.95}, "charts": {"confusion_matrix": {"labels": ["a"], "matrix": [[1]]}}}
    done = env.client.get(f"{BASE}/jobs/{job['id']}/result").json()
    assert done["job"]["status"] == "succeeded" and done["job"]["metrics"]["accuracy"] == 0.95
    assert done["result"]["charts"]["confusion_matrix"]["labels"] == ["a"]

    stored.status, stored.result = "failed", None
    assert env.client.get(f"{BASE}/jobs/{job['id']}/result").status_code == 409


# --------------------------------------------------------------------- runs
def test_runs_list_get_delete_and_privacy(env):
    mine = env.history.add(1, name="a")
    theirs = env.history.add(2, name="b")
    listed = env.client.get(f"{BASE}/runs").json()["runs"]
    assert [r["run_id"] for r in listed] == [mine] and all("result" not in r for r in listed)
    assert env.client.get(f"{BASE}/runs/{mine}").json()["result"]["metrics"]["accuracy"] == 0.9
    assert env.client.get(f"{BASE}/runs/{theirs}").status_code == 404
    assert env.client.delete(f"{BASE}/runs/{theirs}").status_code == 404
    assert env.client.delete(f"{BASE}/runs/{mine}").status_code == 204
    assert env.client.get(f"{BASE}/runs").json() == {"runs": []}


@pytest.mark.parametrize("limit", [0, -1, 201, "x"])
def test_runs_limit_is_validated(env, limit):
    assert env.client.get(f"{BASE}/runs", params={"limit": limit}).status_code == 422


def test_runs_limit_is_used(env):
    for _ in range(3):
        env.history.add(1)
    assert len(env.client.get(f"{BASE}/runs", params={"limit": 2}).json()["runs"]) == 2


# ------------------------------------------------------------------ wiring
def test_real_factories_build_the_shared_objects(monkeypatch, tmp_path):
    from src.ml_lab import datasets as datasets_module
    from src.ml_lab import history as history_module

    monkeypatch.setattr(jobs_module, "_manager", None)
    monkeypatch.setattr(datasets_module, "_store", None)
    monkeypatch.setattr(history_module, "_history", None)
    monkeypatch.chdir(tmp_path)  # data/ml is created lazily, and only inside this folder
    first = get_ml_job_manager()
    assert isinstance(first, jobs_module.MlJobManager) and get_ml_job_manager() is first
    assert get_dataset_store() is get_dataset_store()
    assert get_ml_history() is get_ml_history()
    assert not (tmp_path / "data").exists()  # nothing is written until the first upload


def test_router_exposes_the_ml_routes():
    paths = app.openapi()["paths"]  # works in every FastAPI version, and builds the API schema
    for expected in (
        "/api/v1/ml/status",
        "/api/v1/ml/datasets",
        "/api/v1/ml/datasets/{dataset_id}/profile",
        "/api/v1/ml/preprocess/preview",
        "/api/v1/ml/jobs",
        "/api/v1/ml/jobs/{job_id}/result",
        "/api/v1/ml/runs/{run_id}",
    ):
        assert expected in paths