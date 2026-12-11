"""Phase 24F: pretrained-model routes (fake registry, no files)."""
from types import SimpleNamespace

import pytest

from src.api.deps import get_current_user
from src.api.routes import dl_pretrained as route
from src.core.exceptions import BadRequestError, ConflictError, NotFoundError
from src.main import app

BASE = "/api/v1/dl/pretrained"


class FakeRegistry:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.busy = False

    def list(self):
        return [
            {"name": "tiny.onnx", "kind": "onnx", "size_bytes": 1234, "inspectable": True},
            {"name": "weights.pt", "kind": "pytorch_pickle", "size_bytes": 99, "inspectable": False},
        ]

    def inspect(self, name):
        self.calls.append(("inspect", name))
        if name == "weights.pt":
            return {"name": name, "inspected": False, "reason": "never opens pickles"}
        if name != "tiny.onnx":
            raise NotFoundError("Model not found")
        return {"name": name, "inspected": True, "parameters": 6}

    def benchmark(self, name, runs):
        self.calls.append(("benchmark", name, runs))
        if name == "weights.pt":
            raise BadRequestError("never opens pickles")
        if name != "tiny.onnx":
            raise NotFoundError("Model not found")
        if self.busy:
            raise ConflictError("Another benchmark is running. Try again in a moment.")
        return {"name": name, "runs": runs, "mean_ms": 0.5}


@pytest.fixture()
def env(client):
    registry = FakeRegistry()
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1, role="user", is_active=True)
    app.dependency_overrides[route.get_registry] = lambda: registry
    yield SimpleNamespace(client=client, registry=registry)
    for dependency in (get_current_user, route.get_registry):
        app.dependency_overrides.pop(dependency, None)


@pytest.mark.parametrize("method,path", [("get", ""), ("get", "/tiny.onnx"), ("post", "/tiny.onnx/benchmark")])
def test_every_route_needs_login(client, method, path):
    assert getattr(client, method)(BASE + path).status_code == 401


def test_list(env):
    body = env.client.get(BASE).json()
    assert [m["name"] for m in body["models"]] == ["tiny.onnx", "weights.pt"]


def test_inspect(env):
    assert env.client.get(f"{BASE}/tiny.onnx").json() == {"name": "tiny.onnx", "inspected": True, "parameters": 6}
    pickle = env.client.get(f"{BASE}/weights.pt").json()
    assert pickle["inspected"] is False
    assert env.client.get(f"{BASE}/missing.onnx").status_code == 404


def test_benchmark_runs_default_and_custom(env):
    assert env.client.post(f"{BASE}/tiny.onnx/benchmark").json()["runs"] == 10
    assert env.client.post(f"{BASE}/tiny.onnx/benchmark?runs=3").json()["runs"] == 3
    assert ("benchmark", "tiny.onnx", 3) in env.registry.calls


@pytest.mark.parametrize("runs", [0, 51, -1, "x"])
def test_benchmark_runs_are_checked(env, runs):
    assert env.client.post(f"{BASE}/tiny.onnx/benchmark?runs={runs}").status_code == 422
    assert env.registry.calls == []


def test_errors_use_the_common_format(env):
    pickle = env.client.post(f"{BASE}/weights.pt/benchmark")
    assert pickle.status_code == 400 and pickle.json()["error"]["code"] == "bad_request"
    assert env.client.post(f"{BASE}/missing.onnx/benchmark").status_code == 404
    env.registry.busy = True
    busy = env.client.post(f"{BASE}/tiny.onnx/benchmark")
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "conflict"


def test_names_are_length_checked(env):
    assert env.client.get(f"{BASE}/{'a' * 129}").status_code == 422
    assert env.client.post(f"{BASE}/{'a' * 129}/benchmark").status_code == 422