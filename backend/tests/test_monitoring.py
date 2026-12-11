import asyncio

from src.core.config import get_settings
from src.monitoring import metrics, overview


def _auth_headers(client, email: str) -> dict:
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Monitor Tester", "password": "StrongPass123"},
    )
    response = client.post(
        "/api/v1/auth/login", data={"username": email, "password": "StrongPass123"}
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _requests(route: str, status: str = "200", method: str = "GET") -> float:
    value = metrics.REGISTRY.get_sample_value(
        "omnigen_http_requests_total", {"method": method, "route": route, "status": status}
    )
    return value or 0.0


def _patch_checks(monkeypatch, down=()):
    """Replace the four real health checks with fakes (nothing touches a real service)."""
    for name in ("database", "redis", "ollama", "comfyui"):

        async def fake(name=name):
            if name in down:
                raise overview.CheckFailed(f"{name} stopped")
            return "fine"

        monkeypatch.setattr(overview, f"check_{name}", fake)

    async def fake_cache():
        return {"enabled": True, "hits": 0, "misses": 0}

    monkeypatch.setattr(overview, "_cache_stats", fake_cache)


# ---------- metrics ----------

def test_route_template_uses_matched_route_or_unmatched():
    class FakeRoute:
        path = "/api/v1/items/{item_id}"

    assert metrics.route_template({"route": FakeRoute()}) == "/api/v1/items/{item_id}"
    assert metrics.route_template({}) == "unmatched"


def test_request_counter_increases(client):
    before = _requests("/api/v1/health")
    assert client.get("/api/v1/health").status_code == 200
    assert _requests("/api/v1/health") == before + 1


def test_ids_never_become_labels(client):
    assert client.get("/api/v1/images/jobs/secret-job-id-123").status_code == 401
    body = client.get("/metrics").text
    assert "secret-job-id-123" not in body
    assert "omnigen_http_requests_total" in body


def test_unknown_path_counts_as_unmatched(client):
    before = _requests("unmatched", "404")
    assert client.get("/no-such-page-xyz").status_code == 404
    assert _requests("unmatched", "404") == before + 1


def test_metrics_endpoint_format_and_not_self_counted(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    for name in ("omnigen_build_info", "omnigen_websocket_connections", "omnigen_image_jobs"):
        assert name in body
    assert not any('route="/metrics"' in line for line in body.splitlines())


def test_image_job_counts_without_manager(monkeypatch):
    from src.images import jobs

    monkeypatch.setattr(jobs, "_manager", None)
    assert metrics.image_job_counts() == {status: 0 for status in metrics.JOB_STATUSES}


def test_image_job_counts_with_jobs(monkeypatch):
    from src.images import jobs

    class FakeJob:
        def __init__(self, status):
            self.status = status

    class FakeManager:
        _jobs = {"a": FakeJob("queued"), "b": FakeJob("queued"), "c": FakeJob("failed")}

    monkeypatch.setattr(jobs, "_manager", FakeManager())
    counts = metrics.image_job_counts()
    assert counts["queued"] == 2
    assert counts["failed"] == 1
    assert counts["running"] == 0


# ---------- admin overview ----------

def test_timed_ok_failed_and_timeout():
    async def ok():
        return "fine"

    async def boom():
        raise RuntimeError("secret internal url")

    async def slow():
        await asyncio.sleep(1)

    async def run():
        return [
            await overview._timed(ok(), 1),
            await overview._timed(boom(), 1),
            await overview._timed(slow(), 0.05),
        ]

    good, bad, late = asyncio.run(run())
    assert good["status"] == "ok" and good["detail"] == "fine"
    assert bad["status"] == "down" and bad["detail"] == "RuntimeError"
    assert "secret" not in bad["detail"]
    assert late["status"] == "down" and late["detail"] == "timed out"


def test_build_overview_all_ok_and_degraded(monkeypatch):
    _patch_checks(monkeypatch)
    healthy = asyncio.run(overview.build_overview())
    assert healthy["overall"] == "ok"
    assert set(healthy["services"]) == {"database", "redis", "ollama", "comfyui"}
    assert healthy["image_jobs"]["total"] >= 0
    assert isinstance(healthy["websocket"]["connections"], int)

    _patch_checks(monkeypatch, down=("comfyui",))
    degraded = asyncio.run(overview.build_overview())
    assert degraded["overall"] == "degraded"
    assert degraded["services"]["comfyui"]["status"] == "down"
    assert degraded["services"]["comfyui"]["detail"] == "comfyui stopped"
    assert degraded["services"]["database"]["status"] == "ok"


def test_admin_overview_is_admin_only(client, monkeypatch):
    _patch_checks(monkeypatch)
    url = "/api/v1/admin/overview"
    assert client.get(url).status_code == 401

    normal = _auth_headers(client, "user@example.com")
    assert client.get(url, headers=normal).status_code == 403

    admin = _auth_headers(client, get_settings().admin_email)
    response = client.get(url, headers=admin)
    assert response.status_code == 200
    body = response.json()
    assert body["overall"] == "ok"
    assert body["app"]["name"] == get_settings().app_name
    assert "image_jobs" in body and "websocket" in body