from fastapi.testclient import TestClient

from src.main import app

client = TestClient(app)


def test_root_returns_welcome():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health_check_ok():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_module_failure_returns_503_and_app_survives():
    failed = client.get("/api/v1/health/simulate-error")
    assert failed.status_code == 503
    assert failed.json()["error"]["code"] == "service_unavailable"

    # App must still be alive after the module failure
    healthy = client.get("/api/v1/health")
    assert healthy.status_code == 200


def test_unknown_route_returns_404():
    response = client.get("/api/v1/does-not-exist")
    assert response.status_code == 404