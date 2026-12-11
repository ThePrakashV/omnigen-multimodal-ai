"""Phase 24G: ML Lab bridge routes (fake job manager, patched source builder and comparison)."""
import uuid
from types import SimpleNamespace

import pytest

from src.api.deps import get_current_user
from src.api.routes import dl_bridge as route
from src.api.routes import dl_studio
from src.core.exceptions import BadRequestError, ConflictError, NotFoundError
from src.dl_studio.jobs import Job, check_choice
from src.dl_studio.specs import ModelSpec
from src.dl_studio.trainer import TrainConfig
from src.main import app

BASE = "/api/v1/dl/bridge/ml-lab"
DATASET_ID = "a" * 32
PRE = {"task": "classification", "target": "label"}


class FakeSource:
    name = f"ml_lab:{DATASET_ID}"
    task = "classification"

    def describe(self) -> dict:
        return {"kind": "ml_lab", "dataset_id": DATASET_ID, "dataset_name": "table.csv", "task": "classification", "target": "label", "test_size": 0.2, "random_state": 42}


class FakeManager:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.submitted: list[tuple] = []
        self.full = False

    async def submit(self, user_id, model, training, source=None):
        self.submitted.append((user_id, model, training, source))
        if self.full:
            raise ConflictError("You already have training jobs waiting.")
        spec = ModelSpec.from_dict(model)
        config = TrainConfig.from_dict(training)
        check_choice(spec, config, source)
        job = Job(id=uuid.uuid4().hex, seq=len(self.jobs) + 1, user_id=user_id, spec=spec, config=config, source=source)
        self.jobs[job.id] = job
        return job

    def get(self, user_id, job_id):
        job = self.jobs.get(job_id)
        if job is None or job.user_id != user_id:
            raise NotFoundError("Training job not found")
        return job

    def finish(self, job: Job, with_source: bool = True) -> None:
        job.status = "succeeded"
        job.result = {"metrics": {"accuracy": 0.9}}
        job.outcome = SimpleNamespace(dataset="the dataset")
        if not with_source:
            job.source = None


class Who:
    def __init__(self) -> None:
        self.id = 1


@pytest.fixture()
def env(client, monkeypatch):
    who, manager = Who(), FakeManager()
    built, compared = [], []

    def fake_build(_store, user_id, request):
        built.append((user_id, request))
        if request["dataset_id"] != DATASET_ID:
            raise NotFoundError("Dataset not found")
        if request["preprocess"].get("target") == "bad":
            raise BadRequestError("Target column 'bad' does not exist")
        return FakeSource()

    def fake_compare(job, algorithms):
        compared.append((job, algorithms))
        if "gpt" in algorithms:
            raise BadRequestError("Unknown algorithm")
        return {"task": "classification", "models": [{"model": "ann"}] + [{"model": a} for a in algorithms], "same_split": True}

    monkeypatch.setattr(route, "_build_source", fake_build)
    monkeypatch.setattr(route, "_compare", fake_compare)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=who.id, role="user", is_active=True)
    app.dependency_overrides[dl_studio.get_manager] = lambda: manager  # the very dependency the bridge uses
    app.dependency_overrides[route.get_store] = lambda: "the store"
    yield SimpleNamespace(client=client, who=who, manager=manager, built=built, compared=compared)
    for dependency in (get_current_user, dl_studio.get_manager, route.get_store):
        app.dependency_overrides.pop(dependency, None)


def request(**extra) -> dict:
    return {"dataset_id": DATASET_ID, "preprocess": PRE, "model": {"arch": "ann"}, "training": {"epochs": 3}, **extra}


def submit(env, **extra):
    return env.client.post(f"{BASE}/jobs", json=request(**extra))


# --------------------------------------------------------------------- auth
@pytest.mark.parametrize("method,path", [("post", "/jobs"), ("post", "/jobs/x/compare")])
def test_routes_need_login(client, method, path):
    assert getattr(client, method)(BASE + path).status_code == 401


# --------------------------------------------------------------------- jobs
def test_submit_queues_an_ann_job_on_the_table(env):
    response = submit(env, test_size=0.3, random_state=7)
    assert response.status_code == 202
    job = response.json()
    assert job["status"] == "queued" and job["arch"] == "ann" and job["dataset"] == f"ml_lab:{DATASET_ID}"
    assert job["source"]["dataset_name"] == "table.csv" and job["source"]["target"] == "label"
    assert env.built == [(1, {"dataset_id": DATASET_ID, "preprocess": PRE, "test_size": 0.3, "random_state": 7})]
    user_id, model, training, source = env.manager.submitted[0]
    assert (user_id, model) == (1, {"arch": "ann"}) and isinstance(source, FakeSource)
    assert training == {"epochs": 3, "dataset": f"ml_lab:{DATASET_ID}"}  # the route adds the table name


def test_the_dataset_name_is_never_taken_from_the_caller(env):
    response = env.client.post(f"{BASE}/jobs", json=request(training={"epochs": 3, "dataset": "digits"}))
    assert response.status_code == 400 and response.json()["error"]["code"] == "bad_request"
    assert env.manager.submitted == [] and env.built == []


def test_problems_of_the_table_use_the_common_error_format(env):
    missing = submit(env, dataset_id="b" * 32)
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"
    bad = submit(env, preprocess={"task": "classification", "target": "bad"})
    assert bad.status_code == 400 and "does not exist" in bad.json()["error"]["message"]
    assert env.manager.submitted == []


def test_only_the_ann_can_use_a_table(env):
    response = submit(env, model={"arch": "lstm"})
    assert response.status_code == 400 and "ann" in response.json()["error"]["message"]


def test_a_full_queue_is_a_409(env):
    env.manager.full = True
    assert submit(env).status_code == 409


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"dataset_id": DATASET_ID},
        {"dataset_id": "", "preprocess": PRE, "model": {"arch": "ann"}, "training": {}},
        {"dataset_id": "a" * 65, "preprocess": PRE, "model": {"arch": "ann"}, "training": {}},
        {"dataset_id": DATASET_ID, "preprocess": "x", "model": {"arch": "ann"}, "training": {}},
        {"dataset_id": DATASET_ID, "preprocess": PRE, "model": {"arch": "ann"}, "training": {}, "extra": 1},
        {"dataset_id": DATASET_ID, "preprocess": PRE, "model": {"arch": "ann"}, "training": {}, "test_size": "x"},
        {"dataset_id": DATASET_ID, "preprocess": PRE, "model": {"arch": "ann"}, "training": {}, "random_state": 1.5},
    ],
)
def test_malformed_bodies_are_a_422(env, body):
    assert env.client.post(f"{BASE}/jobs", json=body).status_code == 422
    assert env.built == []


# ------------------------------------------------------------------ compare
def make_finished_job(env, user_id: int = 1, with_source: bool = True) -> Job:
    env.who.id = user_id
    job_id = submit(env).json()["id"]
    job = env.manager.jobs[job_id]
    env.manager.finish(job, with_source)
    return job


def test_compare_passes_the_job_and_the_algorithms_on(env):
    job = make_finished_job(env)
    response = env.client.post(f"{BASE}/jobs/{job.id}/compare", json={"algorithms": ["logistic_regression", "knn"]})
    assert response.status_code == 200
    assert [m["model"] for m in response.json()["models"]] == ["ann", "logistic_regression", "knn"]
    assert env.compared[0][0] is job and env.compared[0][1] == ["logistic_regression", "knn"]


def test_compare_needs_a_finished_job_with_its_network(env):
    job_id = submit(env).json()["id"]  # still queued
    waiting = env.client.post(f"{BASE}/jobs/{job_id}/compare", json={"algorithms": ["knn"]})
    assert waiting.status_code == 409 and "queued" in waiting.json()["error"]["message"]
    env.manager.jobs[job_id].status = "succeeded"  # but no network kept
    assert env.client.post(f"{BASE}/jobs/{job_id}/compare", json={"algorithms": ["knn"]}).status_code == 409
    assert env.compared == []


def test_compare_needs_a_job_that_used_an_ml_lab_table(env):
    job = make_finished_job(env, with_source=False)
    response = env.client.post(f"{BASE}/jobs/{job.id}/compare", json={"algorithms": ["knn"]})
    assert response.status_code == 400 and "ML Lab" in response.json()["error"]["message"]


def test_compare_of_another_users_job_is_a_404(env):
    job = make_finished_job(env)
    env.who.id = 2
    assert env.client.post(f"{BASE}/jobs/{job.id}/compare", json={"algorithms": ["knn"]}).status_code == 404
    assert env.client.post(f"{BASE}/jobs/{'0' * 32}/compare", json={"algorithms": ["knn"]}).status_code == 404


def test_an_unknown_algorithm_is_a_400_from_the_ml_lab_checks(env):
    job = make_finished_job(env)
    response = env.client.post(f"{BASE}/jobs/{job.id}/compare", json={"algorithms": ["gpt"]})
    assert response.status_code == 400 and response.json()["error"]["code"] == "bad_request"


@pytest.mark.parametrize("body", [{}, {"algorithms": []}, {"algorithms": ["a", "b", "c", "d"]}, {"algorithms": "knn"}, {"algorithms": [1]}, {"algorithms": ["knn"], "x": 1}])
def test_compare_bodies_are_checked(env, body):
    job = make_finished_job(env)
    assert env.client.post(f"{BASE}/jobs/{job.id}/compare", json=body).status_code == 422
    assert env.compared == []


def test_compare_job_ids_are_length_checked(env):
    assert env.client.post(f"{BASE}/jobs/{'a' * 65}/compare", json={"algorithms": ["knn"]}).status_code == 422