import asyncio
import json

import httpx
import pytest

from src.api.routes.images import get_image_backend, get_job_manager
from src.core.config import get_settings
from src.core.exceptions import ConflictError, NotFoundError, ServiceUnavailableError
from src.images.base import GeneratedImage, ImageBackend, ImageParams
from src.images.comfy_client import (
    ComfyBackend,
    history_error,
    interpret_message,
    pick_image,
)
from src.images.jobs import ImageJobManager
from src.images.workflow import build_workflow
from src.main import app

PID = "pid-1"
PNG = b"\x89PNG\r\n\x1a\n" + b"fake-image-data"
PARAMS = ImageParams(
    prompt="a red robot",
    negative_prompt="",
    width=512,
    height=512,
    steps=2,
    cfg=1.0,
    seed=42,
)
HISTORY = {
    PID: {
        "outputs": {
            "9": {
                "images": [
                    {"filename": "omnigen_00001_.png", "subfolder": "", "type": "output"}
                ]
            }
        },
        "status": {"status_str": "success"},
    }
}
CHECKPOINTS = {
    "CheckpointLoaderSimple": {
        "input": {
            "required": {"ckpt_name": [["sd_turbo.safetensors"], {"tooltip": "model"}]}
        }
    }
}


# ---------- test doubles and helpers ----------

class FakeBackend(ImageBackend):
    """Pretends to be ComfyUI, so tests need neither ComfyUI nor the model."""

    def __init__(self, error=None, delay=0.0, ready=True):
        self.error = error
        self.delay = delay
        self.ready = ready
        self.calls: list[ImageParams] = []
        self.running = 0
        self.max_running = 0

    async def generate(self, params, on_progress):
        self.calls.append(params)
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.error is not None:
                raise self.error
            await on_progress(1, 2)
            await on_progress(2, 2)
            return GeneratedImage(PNG, "fake_00001_.png")
        finally:
            self.running -= 1

    async def describe(self) -> dict:
        return {
            "base_url": "http://fake",
            "reachable": self.ready,
            "checkpoint": "sd_turbo.safetensors",
            "checkpoint_available": self.ready,
            "message": "ok" if self.ready else "down",
        }


class FakeWS:
    """Stands in for the ComfyUI progress socket."""

    def __init__(self, messages):
        self.messages = list(messages)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def recv(self):
        if self.messages:
            return self.messages.pop(0)
        await asyncio.sleep(10)


class ScriptedBackend(ComfyBackend):
    def __init__(self, transport, messages):
        super().__init__(transport)
        self._messages = messages

    def _connect(self, client_id):
        return FakeWS(self._messages)


class DownBackend(ComfyBackend):
    def _connect(self, client_id):
        raise ConnectionRefusedError("nothing is listening")


def _backend(handler) -> ComfyBackend:
    return ComfyBackend(transport=httpx.MockTransport(handler))


def _comfy_handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/prompt":
        return httpx.Response(200, json={"prompt_id": PID, "number": 1, "node_errors": {}})
    if path == f"/history/{PID}":
        return httpx.Response(200, json=HISTORY)
    if path == "/view":
        return httpx.Response(200, content=PNG)
    return httpx.Response(404)


def _manager(tmp_path, backend=None, spawn=False):
    sent: list[tuple[int, dict]] = []

    async def notify(user_id, message):
        sent.append((user_id, message))

    manager = ImageJobManager(backend or FakeBackend(), tmp_path, notify)
    if not spawn:
        manager._spawn = lambda job: None  # tests run jobs by hand
    return manager, sent


async def _submit_and_run(manager, user_id=1, params=PARAMS):
    job = await manager.submit(user_id, params)
    await manager.run_job(job.id)
    return job


def _types(sent) -> list[str]:
    return [message["type"] for _, message in sent]


# ---------- workflow ----------

def test_workflow_node_links():
    workflow = build_workflow(PARAMS, "sd_turbo.safetensors", "euler", "normal")
    assert workflow["4"]["class_type"] == "CheckpointLoaderSimple"
    assert workflow["4"]["inputs"]["ckpt_name"] == "sd_turbo.safetensors"
    sampler = workflow["3"]["inputs"]
    assert sampler["model"] == ["4", 0]
    assert sampler["positive"] == ["6", 0]
    assert sampler["negative"] == ["7", 0]
    assert sampler["latent_image"] == ["5", 0]
    assert workflow["6"]["inputs"]["clip"] == ["4", 1]
    assert workflow["7"]["inputs"]["clip"] == ["4", 1]
    assert workflow["8"]["inputs"]["samples"] == ["3", 0]
    assert workflow["8"]["inputs"]["vae"] == ["4", 2]
    assert workflow["9"]["class_type"] == "SaveImage"
    assert workflow["9"]["inputs"]["images"] == ["8", 0]


def test_workflow_uses_params():
    params = ImageParams("a cat", "blurry", 640, 384, 3, 1.5, 99)
    workflow = build_workflow(params, "m.safetensors", "euler_ancestral", "simple")
    assert workflow["6"]["inputs"]["text"] == "a cat"
    assert workflow["7"]["inputs"]["text"] == "blurry"
    assert workflow["5"]["inputs"] == {"width": 640, "height": 384, "batch_size": 1}
    sampler = workflow["3"]["inputs"]
    assert sampler["seed"] == 99
    assert sampler["steps"] == 3
    assert sampler["cfg"] == 1.5
    assert sampler["sampler_name"] == "euler_ancestral"
    assert sampler["scheduler"] == "simple"
    assert sampler["denoise"] == 1.0


# ---------- reading ComfyUI messages ----------

def test_interpret_progress():
    message = {"type": "progress", "data": {"value": 1, "max": 2, "prompt_id": PID, "node": "3"}}
    assert interpret_message(message, PID) == ("progress", 1, 2)


@pytest.mark.parametrize(
    "message",
    [
        {"type": "executing", "data": {"node": None, "prompt_id": PID}},
        {"type": "execution_success", "data": {"prompt_id": PID}},
    ],
)
def test_interpret_done(message):
    assert interpret_message(message, PID) == ("done",)


def test_interpret_error():
    message = {
        "type": "execution_error",
        "data": {"prompt_id": PID, "exception_message": "out of memory"},
    }
    assert interpret_message(message, PID) == ("error", "out of memory")


def test_interpret_ignores_other_prompts_and_noise():
    other = {"type": "execution_success", "data": {"prompt_id": "someone-else"}}
    assert interpret_message(other, PID) is None
    assert interpret_message({"type": "status", "data": {"status": {}}}, PID) is None
    still_running = {"type": "executing", "data": {"node": "3", "prompt_id": PID}}
    assert interpret_message(still_running, PID) is None
    assert interpret_message("not a dict", PID) is None


def test_pick_image_finds_output():
    assert pick_image(HISTORY, PID) == {
        "filename": "omnigen_00001_.png",
        "subfolder": "",
        "type": "output",
    }


def test_pick_image_none_without_images():
    assert pick_image({}, PID) is None
    assert pick_image({PID: {"outputs": {}}}, PID) is None
    temp_only = {
        PID: {"outputs": {"9": {"images": [{"filename": "a.png", "subfolder": "", "type": "temp"}]}}}
    }
    assert pick_image(temp_only, PID) is None


def test_history_error():
    bad = {PID: {"status": {"status_str": "error"}}}
    assert history_error(bad, PID) is not None
    assert history_error(HISTORY, PID) is None


# ---------- ComfyBackend (HTTP faked with MockTransport) ----------

def test_describe_ready():
    def handler(request):
        assert request.url.path == "/object_info/CheckpointLoaderSimple"
        return httpx.Response(200, json=CHECKPOINTS)

    result = asyncio.run(_backend(handler).describe())
    assert result["reachable"] is True
    assert result["checkpoint_available"] is True
    assert result["checkpoint"] == get_settings().comfy_checkpoint


def test_describe_unreachable():
    def handler(request):
        raise httpx.ConnectError("refused")

    result = asyncio.run(_backend(handler).describe())
    assert result["reachable"] is False
    assert result["checkpoint_available"] is False
    assert "not reachable" in result["message"]


def test_describe_checkpoint_missing():
    other = {
        "CheckpointLoaderSimple": {
            "input": {"required": {"ckpt_name": [["other.safetensors"], {}]}}
        }
    }

    def handler(request):
        return httpx.Response(200, json=other)

    result = asyncio.run(_backend(handler).describe())
    assert result["reachable"] is True
    assert result["checkpoint_available"] is False


def test_submit_returns_prompt_id():
    def handler(request):
        assert request.url.path == "/prompt"
        body = json.loads(request.content)
        assert body["client_id"] == "cid"
        assert "3" in body["prompt"]
        return httpx.Response(200, json={"prompt_id": PID, "number": 1, "node_errors": {}})

    async def scenario():
        backend = _backend(handler)
        workflow = build_workflow(PARAMS, "sd_turbo.safetensors", "euler", "normal")
        async with backend._client() as client:
            return await backend._submit(client, workflow, "cid")

    assert asyncio.run(scenario()) == PID


def test_submit_rejected():
    def handler(request):
        return httpx.Response(
            400,
            json={
                "error": {"type": "prompt_outputs_failed_validation", "message": "Prompt outputs failed validation"},
                "node_errors": {},
            },
        )

    async def scenario():
        backend = _backend(handler)
        async with backend._client() as client:
            return await backend._submit(client, {}, "cid")

    with pytest.raises(ServiceUnavailableError) as info:
        asyncio.run(scenario())
    assert "rejected" in info.value.message


def test_fetch_image_ok():
    def handler(request):
        if request.url.path == "/view":
            assert request.url.params["filename"] == "omnigen_00001_.png"
            assert request.url.params["type"] == "output"
        return _comfy_handler(request)

    async def scenario():
        backend = _backend(handler)
        async with backend._client() as client:
            return await backend._fetch_image(client, PID)

    image = asyncio.run(scenario())
    assert image.data == PNG
    assert image.filename == "omnigen_00001_.png"


def test_fetch_image_rejects_invalid_png():
    def handler(request):
        if request.url.path == "/view":
            return httpx.Response(200, content=b"this is not a png")
        return _comfy_handler(request)

    async def scenario():
        backend = _backend(handler)
        async with backend._client() as client:
            return await backend._fetch_image(client, PID)

    with pytest.raises(ServiceUnavailableError) as info:
        asyncio.run(scenario())
    assert "invalid image" in info.value.message


def test_generate_full_flow():
    messages = [
        json.dumps({"type": "progress", "data": {"value": 1, "max": 2, "prompt_id": PID}}),
        b"\x00preview-bytes",
        json.dumps({"type": "progress", "data": {"value": 2, "max": 2, "prompt_id": PID}}),
        json.dumps({"type": "execution_success", "data": {"prompt_id": PID}}),
    ]
    backend = ScriptedBackend(httpx.MockTransport(_comfy_handler), messages)
    progress: list[tuple[int, int]] = []

    async def on_progress(value, maximum):
        progress.append((value, maximum))

    image = asyncio.run(backend.generate(PARAMS, on_progress))
    assert image.data == PNG
    assert progress == [(1, 2), (2, 2)]


def test_generate_when_comfyui_is_not_running():
    backend = DownBackend(transport=httpx.MockTransport(_comfy_handler))

    async def on_progress(value, maximum):
        pass

    with pytest.raises(ServiceUnavailableError) as info:
        asyncio.run(backend.generate(PARAMS, on_progress))
    assert "not running" in info.value.message


def test_wait_polls_history_when_socket_is_silent(monkeypatch):
    monkeypatch.setattr(get_settings(), "comfy_poll_interval_seconds", 0.01)
    backend = ScriptedBackend(httpx.MockTransport(_comfy_handler), [])

    async def on_progress(value, maximum):
        pass

    image = asyncio.run(backend.generate(PARAMS, on_progress))
    assert image.data == PNG


# ---------- job manager ----------

def test_job_succeeds_and_saves_file(tmp_path):
    manager, sent = _manager(tmp_path)
    job = asyncio.run(_submit_and_run(manager))
    assert job.status == "succeeded"
    assert isinstance(job.elapsed_ms, int)
    assert job.file_path == tmp_path / "1" / f"{job.id}.png"
    assert job.file_path.read_bytes() == PNG
    assert _types(sent) == [
        "image_status",
        "image_status",
        "image_progress",
        "image_progress",
        "image_done",
    ]
    assert sent[-1][1]["image_url"] == f"/api/v1/images/jobs/{job.id}/file"
    assert all(user_id == 1 for user_id, _ in sent)


def test_job_fails_with_known_error(tmp_path):
    backend = FakeBackend(error=ServiceUnavailableError("ComfyUI is down"))
    manager, sent = _manager(tmp_path, backend)
    job = asyncio.run(_submit_and_run(manager))
    assert job.status == "failed"
    assert job.error_code == "service_unavailable"
    assert job.error == "ComfyUI is down"
    assert sent[-1][1]["type"] == "image_error"
    assert sent[-1][1]["code"] == "service_unavailable"


def test_job_fails_with_unknown_error_and_hides_details(tmp_path):
    backend = FakeBackend(error=RuntimeError("secret internal detail"))
    manager, sent = _manager(tmp_path, backend)
    job = asyncio.run(_submit_and_run(manager))
    assert job.status == "failed"
    assert job.error_code == "internal_error"
    assert job.error == "Image generation failed"
    assert "secret" not in json.dumps(sent)


def test_jobs_run_one_at_a_time(tmp_path):
    backend = FakeBackend(delay=0.05)
    manager, _ = _manager(tmp_path, backend)

    async def scenario():
        first = await manager.submit(1, PARAMS)
        second = await manager.submit(2, PARAMS)
        await asyncio.gather(manager.run_job(first.id), manager.run_job(second.id))
        return first, second

    first, second = asyncio.run(scenario())
    assert backend.max_running == 1
    assert first.status == "succeeded"
    assert second.status == "succeeded"


def test_cancel_running_job(tmp_path):
    backend = FakeBackend(delay=5)
    manager, sent = _manager(tmp_path, backend, spawn=True)

    async def scenario():
        job = await manager.submit(1, PARAMS)
        await asyncio.sleep(0.1)
        status_before = job.status
        await manager.cancel(1, job.id)
        return job, status_before

    job, status_before = asyncio.run(scenario())
    assert status_before == "running"
    assert job.status == "cancelled"
    assert job.finished_at is not None
    assert "image_cancelled" in _types(sent)


def test_cancel_finished_job_conflicts(tmp_path):
    manager, _ = _manager(tmp_path)
    job = asyncio.run(_submit_and_run(manager))
    with pytest.raises(ConflictError):
        asyncio.run(manager.cancel(1, job.id))


def test_active_jobs_per_user_limit(tmp_path):
    manager, _ = _manager(tmp_path)

    async def scenario():
        await manager.submit(1, PARAMS)
        await manager.submit(1, PARAMS)
        with pytest.raises(ConflictError):
            await manager.submit(1, PARAMS)
        await manager.submit(2, PARAMS)  # another user is not affected

    asyncio.run(scenario())


def test_queue_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "image_max_queue", 1)
    manager, _ = _manager(tmp_path)

    async def scenario():
        await manager.submit(1, PARAMS)
        with pytest.raises(ConflictError):
            await manager.submit(2, PARAMS)

    asyncio.run(scenario())


def test_job_hidden_from_other_users(tmp_path):
    manager, _ = _manager(tmp_path)
    job = asyncio.run(manager.submit(1, PARAMS))
    with pytest.raises(NotFoundError):
        manager.get(2, job.id)
    assert manager.get(1, job.id) is job


def test_delete_finished_job_removes_file(tmp_path):
    manager, _ = _manager(tmp_path)
    job = asyncio.run(_submit_and_run(manager))
    assert job.file_path.exists()
    manager.delete(1, job.id)
    assert not job.file_path.exists()
    with pytest.raises(NotFoundError):
        manager.get(1, job.id)


def test_delete_active_job_conflicts(tmp_path):
    manager, _ = _manager(tmp_path)
    job = asyncio.run(manager.submit(1, PARAMS))
    with pytest.raises(ConflictError):
        manager.delete(1, job.id)


def test_old_jobs_are_pruned(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "image_max_jobs_kept_per_user", 2)
    manager, _ = _manager(tmp_path)
    first = asyncio.run(_submit_and_run(manager))
    asyncio.run(_submit_and_run(manager))
    asyncio.run(_submit_and_run(manager))
    assert len(manager.list_for_user(1)) == 2
    assert not first.file_path.exists()
    with pytest.raises(NotFoundError):
        manager.get(1, first.id)


# ---------- endpoints ----------

@pytest.fixture()
def image_env(client, tmp_path, monkeypatch):
    backend = FakeBackend()
    sent: list[tuple[int, dict]] = []

    async def notify(user_id, message):
        sent.append((user_id, message))

    jobs = ImageJobManager(backend, tmp_path, notify)
    monkeypatch.setattr(jobs, "_spawn", lambda job: None)  # no background tasks in TestClient
    app.dependency_overrides[get_image_backend] = lambda: backend
    app.dependency_overrides[get_job_manager] = lambda: jobs
    return client, backend, jobs, sent


def _auth_headers(client, email: str = "image@example.com") -> dict:
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Image Tester", "password": "StrongPass123"},
    )
    response = client.post(
        "/api/v1/auth/login", data={"username": email, "password": "StrongPass123"}
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _generate(client, headers, **body):
    payload = {"prompt": "a small red robot"}
    payload.update(body)
    return client.post("/api/v1/images/generate", json=payload, headers=headers)


def test_images_require_login(client):
    response = client.post("/api/v1/images/generate", json={"prompt": "a robot"})
    assert response.status_code == 401


def test_status_endpoint(image_env):
    client, backend, _, _ = image_env
    response = client.get("/api/v1/images/status", headers=_auth_headers(client))
    assert response.status_code == 200
    assert response.json() == {
        "base_url": "http://fake",
        "reachable": True,
        "checkpoint": "sd_turbo.safetensors",
        "checkpoint_available": True,
        "message": "ok",
    }


def test_generate_is_accepted_and_queued(image_env):
    client, backend, _, sent = image_env
    response = _generate(client, _auth_headers(client))
    assert response.status_code == 202
    body = response.json()
    settings = get_settings()
    assert body["status"] == "queued"
    assert (body["width"], body["height"]) == (512, 512)
    assert body["steps"] == settings.image_default_steps
    assert body["cfg"] == settings.image_default_cfg
    assert isinstance(body["seed"], int)
    assert body["image_url"] is None
    assert backend.calls == []
    assert sent[0][1]["type"] == "image_status"
    assert sent[0][1]["status"] == "queued"


def test_generate_with_custom_values(image_env):
    client, _, _, _ = image_env
    response = _generate(
        client, _auth_headers(client), seed=7, steps=3, cfg=1.5, width=384, height=640
    )
    assert response.status_code == 202
    body = response.json()
    assert (body["seed"], body["steps"], body["cfg"]) == (7, 3, 1.5)
    assert (body["width"], body["height"]) == (384, 640)


@pytest.mark.parametrize(
    "body, status",
    [
        ({"prompt": "   "}, 422),
        ({"prompt": "x", "width": 500}, 400),
        ({"prompt": "x", "width": 1024}, 400),
        ({"prompt": "x", "steps": 50}, 400),
    ],
)
def test_generate_validation(image_env, body, status):
    client, _, _, _ = image_env
    response = client.post(
        "/api/v1/images/generate", json=body, headers=_auth_headers(client)
    )
    assert response.status_code == status


def test_list_and_get_jobs(image_env):
    client, _, _, _ = image_env
    headers = _auth_headers(client)
    first = _generate(client, headers, prompt="first picture").json()
    second = _generate(client, headers, prompt="second picture").json()
    listing = client.get("/api/v1/images/jobs", headers=headers).json()
    assert listing["count"] == 2
    assert listing["jobs"][0]["prompt"] == "second picture"
    assert listing["jobs"][1]["prompt"] == "first picture"
    fetched = client.get(f"/api/v1/images/jobs/{first['job_id']}", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["job_id"] == first["job_id"]
    assert second["job_id"] != first["job_id"]


def test_other_user_gets_404(image_env):
    client, _, _, _ = image_env
    owner = _auth_headers(client, "owner@example.com")
    stranger = _auth_headers(client, "stranger@example.com")
    job = _generate(client, owner).json()
    response = client.get(f"/api/v1/images/jobs/{job['job_id']}", headers=stranger)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_download_image(image_env):
    client, _, jobs, _ = image_env
    headers = _auth_headers(client)
    job = _generate(client, headers).json()
    asyncio.run(jobs.run_job(job["job_id"]))
    done = client.get(f"/api/v1/images/jobs/{job['job_id']}", headers=headers).json()
    assert done["status"] == "succeeded"
    assert done["image_url"] == f"/api/v1/images/jobs/{job['job_id']}/file"
    response = client.get(done["image_url"], headers=headers)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content == PNG


def test_download_before_finished_is_404(image_env):
    client, _, _, _ = image_env
    headers = _auth_headers(client)
    job = _generate(client, headers).json()
    response = client.get(f"/api/v1/images/jobs/{job['job_id']}/file", headers=headers)
    assert response.status_code == 404


def test_cancel_endpoint(image_env):
    client, backend, _, _ = image_env
    headers = _auth_headers(client)
    job = _generate(client, headers).json()
    response = client.post(f"/api/v1/images/jobs/{job['job_id']}/cancel", headers=headers)
    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"
    assert backend.calls == []


def test_delete_active_job_conflicts_endpoint(image_env):
    client, _, _, _ = image_env
    headers = _auth_headers(client)
    job = _generate(client, headers).json()
    response = client.delete(f"/api/v1/images/jobs/{job['job_id']}", headers=headers)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


def test_delete_finished_job_endpoint(image_env):
    client, _, _, _ = image_env
    headers = _auth_headers(client)
    job = _generate(client, headers).json()
    client.post(f"/api/v1/images/jobs/{job['job_id']}/cancel", headers=headers)
    response = client.delete(f"/api/v1/images/jobs/{job['job_id']}", headers=headers)
    assert response.status_code == 204
    gone = client.get(f"/api/v1/images/jobs/{job['job_id']}", headers=headers)
    assert gone.status_code == 404


def test_generate_limit_returns_409(image_env):
    client, _, _, _ = image_env
    headers = _auth_headers(client)
    assert _generate(client, headers).status_code == 202
    assert _generate(client, headers).status_code == 202
    third = _generate(client, headers)
    assert third.status_code == 409
    assert third.json()["error"]["code"] == "conflict"