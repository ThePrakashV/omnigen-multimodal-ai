"""Phase 24E: export, download and attention routes (fake manager, store and attention)."""
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.api.deps import get_current_user
from src.api.routes import dl_studio as route
from src.core.exceptions import BadRequestError, ConflictError, NotFoundError
from src.dl_studio import jobs as jobs_module
from src.dl_studio.jobs import Job
from src.dl_studio.specs import ModelSpec
from src.dl_studio.trainer import TrainConfig
from src.main import app

BASE = "/api/v1/dl"


class FakeManager:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}

    def add(self, user_id: int, status: str = "succeeded", with_outcome: bool = True, arch: str = "ann") -> Job:
        job = Job(
            id=uuid.uuid4().hex, seq=len(self.jobs) + 1, user_id=user_id,
            spec=ModelSpec.from_dict({"arch": arch}), config=TrainConfig(dataset="tabular_classification"), status=status,
        )
        if with_outcome:
            job.outcome = SimpleNamespace(tag="trained", arch=arch)
        self.jobs[job.id] = job
        return job

    def get(self, user_id, job_id):
        job = self.jobs.get(job_id)
        if job is None or job.user_id != user_id:
            raise NotFoundError("Training job not found")
        return job


class FakeStore:
    """Same interface as ExportStore."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.exports: dict[tuple[int, str], dict] = {}
        self.calls: list[tuple] = []

    def export(self, user_id, job_id, outcome):
        self.calls.append((user_id, job_id, outcome.tag))
        (self.folder / f"{job_id}.onnx").write_bytes(b"onnx-bytes")
        info = {"job_id": job_id, "onnx": {"available": True, "verification": {"passed": True, "max_abs_diff": 1e-7}}, "files": {"weights": 10, "onnx": 10, "meta": 5}}
        self.exports[(user_id, job_id)] = info
        return info

    def info(self, user_id, job_id):
        if (user_id, job_id) not in self.exports:
            raise NotFoundError("Export not found")
        return self.exports[(user_id, job_id)]

    def file(self, user_id, job_id, kind):
        self.info(user_id, job_id)
        path = self.folder / f"{job_id}.{kind}"
        if kind == "onnx":
            path = self.folder / f"{job_id}.onnx"
        else:
            path.write_bytes(b"data-of-" + kind.encode())
        if not path.is_file():
            raise NotFoundError("Export not found")
        return path, "application/octet-stream", f"omnigen-{job_id[:8]}-model.{kind}"

    def delete(self, user_id, job_id):
        self.info(user_id, job_id)
        del self.exports[(user_id, job_id)]


class Who:
    def __init__(self) -> None:
        self.id = 1


@pytest.fixture()
def env(client, tmp_path, monkeypatch):
    who, manager, store = Who(), FakeManager(), FakeStore(tmp_path)
    seen = {}

    def fake_attention(outcome, samples):
        seen["samples"] = samples
        if outcome.arch != "transformer":
            raise BadRequestError("Attention maps exist only for transformer networks")
        return {"blocks": 1, "samples": samples, "attention": [[[[1.0]]]]}

    monkeypatch.setattr(route, "_attention", fake_attention)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=who.id, role="user", is_active=True)
    app.dependency_overrides[route.get_manager] = lambda: manager
    app.dependency_overrides[route.get_exports] = lambda: store
    yield SimpleNamespace(client=client, who=who, manager=manager, store=store, seen=seen)
    for dependency in (get_current_user, route.get_manager, route.get_exports):
        app.dependency_overrides.pop(dependency, None)


# --------------------------------------------------------------------- auth
@pytest.mark.parametrize(
    "method,path",
    [
        ("post", "/jobs/x/export"), ("get", "/jobs/x/export"), ("get", "/jobs/x/export/onnx"),
        ("delete", "/jobs/x/export"), ("get", "/jobs/x/attention"),
    ],
)
def test_new_routes_need_login(client, method, path):
    assert getattr(client, method)(BASE + path).status_code == 401


# ------------------------------------------------------------------- export
def test_export_download_and_delete(env):
    job = env.manager.add(1)
    created = env.client.post(f"{BASE}/jobs/{job.id}/export")
    assert created.status_code == 201
    assert created.json()["onnx"]["verification"]["passed"] is True
    assert env.store.calls == [(1, job.id, "trained")]  # the stored outcome of THIS job was exported

    assert env.client.get(f"{BASE}/jobs/{job.id}/export").json()["job_id"] == job.id

    for kind in ("weights", "onnx", "meta"):
        response = env.client.get(f"{BASE}/jobs/{job.id}/export/{kind}")
        assert response.status_code == 200
        assert response.headers["content-disposition"].endswith(f'model.{kind}"')
    assert env.client.get(f"{BASE}/jobs/{job.id}/export/onnx").content == b"onnx-bytes"
    assert env.client.get(f"{BASE}/jobs/{job.id}/export/weights").content == b"data-of-weights"

    assert env.client.delete(f"{BASE}/jobs/{job.id}/export").status_code == 204
    assert env.client.get(f"{BASE}/jobs/{job.id}/export").status_code == 404
    assert env.client.delete(f"{BASE}/jobs/{job.id}/export").status_code == 404


@pytest.mark.parametrize("status,with_outcome", [("queued", False), ("running", False), ("failed", False), ("cancelled", False), ("succeeded", False)])
def test_only_a_finished_job_with_its_network_can_be_exported(env, status, with_outcome):
    job = env.manager.add(1, status=status, with_outcome=with_outcome)
    response = env.client.post(f"{BASE}/jobs/{job.id}/export")
    assert response.status_code == 409 and response.json()["error"]["code"] == "conflict"
    assert status in response.json()["error"]["message"]
    assert env.store.calls == []


def test_export_of_an_unknown_job_is_a_404(env):
    assert env.client.post(f"{BASE}/jobs/{'0' * 32}/export").status_code == 404


def test_other_users_cannot_export_or_read(env):
    job = env.manager.add(1)
    env.client.post(f"{BASE}/jobs/{job.id}/export")
    env.who.id = 2
    assert env.client.post(f"{BASE}/jobs/{job.id}/export").status_code == 404
    assert env.client.get(f"{BASE}/jobs/{job.id}/export").status_code == 404
    assert env.client.get(f"{BASE}/jobs/{job.id}/export/onnx").status_code == 404
    assert env.client.delete(f"{BASE}/jobs/{job.id}/export").status_code == 404
    env.who.id = 1
    assert env.client.get(f"{BASE}/jobs/{job.id}/export").status_code == 200


def test_unknown_download_kinds_are_a_422(env):
    job = env.manager.add(1)
    env.client.post(f"{BASE}/jobs/{job.id}/export")
    for kind in ("zip", "ONNX", "model.onnx", "etc"):
        assert env.client.get(f"{BASE}/jobs/{job.id}/export/{kind}").status_code in (404, 422)
    assert env.client.get(f"{BASE}/jobs/{job.id}/export/zip").status_code == 422


def test_export_ids_are_length_checked(env):
    assert env.client.get(f"{BASE}/jobs/{'a' * 65}/export").status_code == 422
    assert env.client.get(f"{BASE}/jobs/{'a' * 32}/export").status_code == 404


# ---------------------------------------------------------------- attention
def test_attention_of_a_transformer_job(env):
    job = env.manager.add(1, arch="transformer")
    response = env.client.get(f"{BASE}/jobs/{job.id}/attention")
    assert response.status_code == 200 and response.json()["blocks"] == 1
    assert env.seen["samples"] == 2  # the default
    assert env.client.get(f"{BASE}/jobs/{job.id}/attention?samples=4").json()["samples"] == 4


def test_attention_of_another_network_is_a_400(env):
    job = env.manager.add(1, arch="ann")
    response = env.client.get(f"{BASE}/jobs/{job.id}/attention")
    assert response.status_code == 400 and response.json()["error"]["code"] == "bad_request"


@pytest.mark.parametrize("samples", [0, 5, -1, "x"])
def test_attention_samples_are_checked(env, samples):
    job = env.manager.add(1, arch="transformer")
    assert env.client.get(f"{BASE}/jobs/{job.id}/attention?samples={samples}").status_code == 422


def test_attention_needs_a_finished_job_of_the_caller(env):
    waiting = env.manager.add(1, status="running", with_outcome=False, arch="transformer")
    assert env.client.get(f"{BASE}/jobs/{waiting.id}/attention").status_code == 409
    done = env.manager.add(1, arch="transformer")
    env.who.id = 2
    assert env.client.get(f"{BASE}/jobs/{done.id}/attention").status_code == 404