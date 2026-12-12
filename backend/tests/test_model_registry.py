"""Phase 34: registry service and API, with real DL Studio exports of tiny networks."""

from dataclasses import replace
from functools import lru_cache

import pytest

from src.core.exceptions import BadRequestError, ConflictError, NotFoundError
from src.dl_studio.export import ExportStore
from src.dl_studio.specs import ModelSpec
from src.dl_studio.trainer import TrainConfig, train_model
from src.main import app
from src.model_registry import service
from src.model_registry.service import ModelRegistry, get_registry

URL = "/api/v1/models"
JOB_A, JOB_B = "a" * 32, "b" * 32


@lru_cache
def _outcome(seed: int):
    spec = ModelSpec.from_dict({"arch": "ann"})
    config = replace(TrainConfig(dataset="tabular_classification"), epochs=1, seed=seed)
    return train_model(spec, config)


@pytest.fixture()
def registry(client, tmp_path):
    exports = ExportStore(tmp_path / "exports")
    exports.export(1, JOB_A, _outcome(1))
    exports.export(1, JOB_B, _outcome(2))
    return ModelRegistry(tmp_path / "registry", exports)


def _folders(registry, user_id=1) -> list:
    path = registry.root / str(user_id)
    return list(path.iterdir()) if path.is_dir() else []


def test_exports_are_listed_for_their_owner_only(registry):
    items = registry.available_exports(1)
    assert {item["job_id"] for item in items} == {JOB_A, JOB_B}
    assert items[0]["arch"] == "ann" and items[0]["onnx_passed"] is True
    assert "accuracy" in items[0]["metrics"] and items[0]["dataset"]
    assert registry.available_exports(2) == []


def test_register_makes_versions_and_survives_export_delete(registry):
    first = registry.register(1, JOB_A, "iris", "demo")
    second = registry.register(1, JOB_B, "iris", "ignored for an existing model")
    assert first["id"] == second["id"] and second["description"] == "demo"
    assert [v["version"] for v in second["versions"]] == [2, 1]
    assert second["versions"][0]["onnx_passed"] is True
    assert second["versions"][0]["files"]["onnx"] > 0

    registry.exports.delete(1, JOB_A)
    assert registry.verify(1, first["id"], 1)["ok"] is True


def test_same_weights_twice_is_refused_and_leaves_no_files(registry):
    registry.register(1, JOB_A, "iris")
    with pytest.raises(ConflictError):
        registry.register(1, JOB_A, "iris")
    assert len(_folders(registry)) == 1


def test_unknown_export_and_other_user(registry):
    with pytest.raises(NotFoundError):
        registry.register(1, "c" * 32, "x")
    with pytest.raises(NotFoundError):
        registry.register(2, JOB_A, "x")
    model = registry.register(1, JOB_A, "iris")
    for call in (
        lambda: registry.get_model(2, model["id"]),
        lambda: registry.set_stage(2, model["id"], 1, "staging"),
        lambda: registry.file(2, model["id"], 1, "onnx"),
        lambda: registry.delete_model(2, model["id"]),
    ):
        with pytest.raises(NotFoundError):
            call()
    assert registry.list_models(2) == []


def test_only_one_production_version(registry):
    model_id = registry.register(1, JOB_A, "iris")["id"]
    registry.register(1, JOB_B, "iris")
    registry.set_stage(1, model_id, 1, "production")
    model = registry.set_stage(1, model_id, 2, "production")
    assert {v["version"]: v["stage"] for v in model["versions"]} == {1: "archived", 2: "production"}


def test_production_is_protected_from_delete(registry):
    model_id = registry.register(1, JOB_A, "iris")["id"]
    registry.set_stage(1, model_id, 1, "production")
    with pytest.raises(ConflictError):
        registry.delete_version(1, model_id, 1)
    with pytest.raises(ConflictError):
        registry.delete_model(1, model_id)
    registry.set_stage(1, model_id, 1, "none")
    registry.delete_model(1, model_id)
    assert registry.list_models(1) == [] and _folders(registry) == []


def test_version_numbers_are_not_used_again(registry):
    model_id = registry.register(1, JOB_A, "iris")["id"]
    registry.delete_version(1, model_id, 1)
    assert registry.register(1, JOB_A, "iris")["versions"][0]["version"] == 2


def test_a_changed_file_is_detected(registry):
    model_id = registry.register(1, JOB_A, "iris")["id"]
    (_folders(registry)[0] / "model.onnx").write_bytes(b"changed")

    check = registry.verify(1, model_id, 1)
    assert check["ok"] is False and check["files"]["model.onnx"] is False
    with pytest.raises(ConflictError):
        registry.file(1, model_id, 1, "onnx")
    with pytest.raises(ConflictError):
        registry.set_stage(1, model_id, 1, "production")
    assert registry.file(1, model_id, 1, "weights")[0].is_file()


def test_a_failed_onnx_check_blocks_production(registry, monkeypatch):
    monkeypatch.setattr(service, "_onnx_passed", lambda meta: False)
    model_id = registry.register(1, JOB_A, "iris")["id"]
    with pytest.raises(ConflictError):
        registry.set_stage(1, model_id, 1, "production")
    assert registry.set_stage(1, model_id, 1, "staging")["versions"][0]["stage"] == "staging"


def test_bad_stage_and_limits(registry, monkeypatch):
    model_id = registry.register(1, JOB_A, "iris")["id"]
    with pytest.raises(BadRequestError):
        registry.set_stage(1, model_id, 1, "live")
    monkeypatch.setattr(service, "MAX_MODELS_PER_USER", 1)
    monkeypatch.setattr(service, "MAX_VERSIONS_PER_MODEL", 1)
    with pytest.raises(BadRequestError):
        registry.register(1, JOB_B, "another")
    with pytest.raises(BadRequestError):
        registry.register(1, JOB_B, "iris")
    assert len(_folders(registry)) == 1


def test_delete_all_removes_rows_and_files(registry):
    model_id = registry.register(1, JOB_A, "iris")["id"]
    registry.set_stage(1, model_id, 1, "production")
    assert registry.export_all(1)[0]["name"] == "iris"
    assert registry.delete_all(1) == 1
    assert registry.list_models(1) == [] and _folders(registry) == []


# ---------- API ----------

def _headers(client, email) -> dict:
    password = "StrongPass123"
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Model Tester", "password": password},
    )
    token = client.post(
        "/api/v1/auth/login", data={"username": email, "password": password}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def api(client, registry):
    me = _headers(client, "a@example.com")  # the first user of a new database has id 1
    other = _headers(client, "b@example.com")
    app.dependency_overrides[get_registry] = lambda: registry
    yield client, me, other
    app.dependency_overrides.pop(get_registry, None)


def test_api_needs_login(client):
    assert client.get(URL).status_code == 401


def test_api_flow(api):
    client, me, other = api
    assert len(client.get(f"{URL}/exports", headers=me).json()) == 2
    made = client.post(f"{URL}/register", headers=me, json={"job_id": JOB_A, "name": "  iris "})
    assert made.status_code == 201 and made.json()["name"] == "iris"
    base = f"{URL}/{made.json()['id']}"

    assert client.get(base, headers=other).status_code == 404
    assert client.get(URL, headers=other).json() == []
    patched = client.patch(base, headers=me, json={"description": "flowers"})
    assert patched.json()["description"] == "flowers"
    staged = client.patch(f"{base}/versions/1", headers=me, json={"stage": "production"})
    assert staged.json()["versions"][0]["stage"] == "production"
    assert client.post(f"{base}/versions/1/verify", headers=me).json()["ok"] is True
    download = client.get(f"{base}/versions/1/files/onnx", headers=me)
    assert download.status_code == 200 and len(download.content) > 0
    assert client.delete(base, headers=me).status_code == 409
    client.patch(f"{base}/versions/1", headers=me, json={"stage": "archived"})
    assert client.delete(f"{base}/versions/1", headers=me).status_code == 204
    assert client.delete(base, headers=me).status_code == 204


def test_api_rejects_bad_input(api):
    client, me, _other = api
    for body in (
        {"job_id": "../../etc", "name": "x"},
        {"job_id": JOB_A, "name": "   "},
        {"job_id": JOB_A, "name": "x" * 101},
    ):
        assert client.post(f"{URL}/register", headers=me, json=body).status_code == 422
    assert client.patch(f"{URL}/1/versions/1", headers=me, json={"stage": "live"}).status_code == 422
    assert client.get(f"{URL}/1/versions/1/files/secret", headers=me).status_code == 422


def test_privacy_export_and_delete_include_models_and_workflows(api):
    client, me, _other = api
    client.post(f"{URL}/register", headers=me, json={"job_id": JOB_A, "name": "iris"})
    spec = {"nodes": [{"id": "in", "type": "input", "config": {}}], "edges": []}
    saved = client.post("/api/v1/workflows", headers=me, json={"name": "mine", "spec": spec})
    assert saved.status_code == 201

    export = client.get("/api/v1/security/privacy/export", headers=me).json()
    assert [m["name"] for m in export["models"]] == ["iris"]
    assert [w["name"] for w in export["workflows"]] == ["mine"]

    gone = client.delete("/api/v1/security/privacy/data", headers=me).json()
    assert (gone["models"], gone["workflows"]) == (1, 1)
    assert client.get(URL, headers=me).json() == []
    assert client.get("/api/v1/workflows", headers=me).json() == []