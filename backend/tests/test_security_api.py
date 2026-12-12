from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.deps import get_current_user
from src.api.routes import security as security_route
from src.core.exceptions import register_exception_handlers
from src.db import session as db_session
from src.models.assistant import AssistantTask
from src.models.knowledge import KgEntity, KgRelation, KgSource
from src.models.model_registry import ModelVersion, RegisteredModel
from src.models.security import AuditLog, ConsentRecord, SecurityEvent, VoiceProfile
from src.models.simulation import SimulationRun
from src.models.task import TaskRun
from src.models.workflow import Workflow, WorkflowRun
from src.models.workspace import (
    Workspace,
    WorkspaceActivity,
    WorkspaceItem,
    WorkspaceMember,
)
from src.security import store, tool_guard


def make_settings(mode="block"):
    return SimpleNamespace(
        security_mode=mode,
        security_max_total_chars=32_000,
        security_chat_rate_max=120,
        security_chat_rate_window_seconds=60.0,
        security_approval_timeout_seconds=60.0,
        security_approval_max_pending=5,
    )


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    """Fresh approvals and a throw-away SQLite database for the audit / event tables."""
    tool_guard.reset_approval_store()
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    for model in (
        SecurityEvent, AuditLog, ConsentRecord, VoiceProfile, KgEntity, KgRelation, KgSource,
        AssistantTask, RegisteredModel, ModelVersion, Workflow, WorkflowRun, TaskRun, SimulationRun,
        Workspace, WorkspaceMember, WorkspaceItem, WorkspaceActivity,
    ):
        model.__table__.create(bind=engine)
    monkeypatch.setattr(
        db_session, "SessionLocal", sessionmaker(bind=engine, autoflush=False, autocommit=False)
    )
    yield
    tool_guard.reset_approval_store()
    engine.dispose()


def make_client(monkeypatch, mode="block", role="user", user_id=7) -> TestClient:
    settings = make_settings(mode)
    monkeypatch.setattr(tool_guard, "get_settings", lambda: settings)
    monkeypatch.setattr(security_route, "get_settings", lambda: settings)
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(security_route.router)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=user_id, role=role)
    return TestClient(app)


def test_the_list_is_empty_at_first(monkeypatch):
    response = make_client(monkeypatch).get("/security/approvals")
    assert response.status_code == 200
    assert response.json() == {"items": []}


def test_a_pending_approval_is_listed_with_preview_and_countdown(monkeypatch):
    client = make_client(monkeypatch)
    approval = tool_guard.get_approval_store().request(7, "write_file", "notes.txt")
    items = client.get("/security/approvals").json()["items"]
    assert len(items) == 1
    assert items[0]["id"] == approval.id
    assert items[0]["tool"] == "write_file" and items[0]["preview"] == "notes.txt"
    assert items[0]["status"] == "pending" and 0 < items[0]["seconds_left"] <= 60
    assert "user_id" not in items[0]


def test_approve_marks_it_approved_and_removes_it_from_the_list(monkeypatch):
    client = make_client(monkeypatch)
    approval = tool_guard.get_approval_store().request(7, "write_file", "x")
    response = client.post(f"/security/approvals/{approval.id}/approve")
    assert response.status_code == 200
    assert response.json()["status"] == "approved"
    assert client.get("/security/approvals").json() == {"items": []}


def test_deny_marks_it_denied(monkeypatch):
    client = make_client(monkeypatch)
    approval = tool_guard.get_approval_store().request(7, "write_file", "x")
    response = client.post(f"/security/approvals/{approval.id}/deny")
    assert response.status_code == 200
    assert response.json()["status"] == "denied"


def test_another_users_approval_is_not_found(monkeypatch):
    client = make_client(monkeypatch)
    foreign = tool_guard.get_approval_store().request(9, "write_file", "x")
    assert client.get("/security/approvals").json() == {"items": []}
    response = client.post(f"/security/approvals/{foreign.id}/approve")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
    assert tool_guard.get_approval_store().get(9, foreign.id).status == "pending"


def test_unknown_or_already_decided_approvals_are_not_found(monkeypatch):
    client = make_client(monkeypatch)
    approval = tool_guard.get_approval_store().request(7, "write_file", "x")
    assert client.post("/security/approvals/nope/approve").status_code == 404
    assert client.post(f"/security/approvals/{approval.id}/deny").status_code == 200
    assert client.post(f"/security/approvals/{approval.id}/approve").status_code == 404


def test_secrets_in_the_tool_input_do_not_reach_the_list(monkeypatch):
    client = make_client(monkeypatch)
    tool_guard.get_approval_store().request(7, "send_email", "to bob token=supersecretvalue123")
    assert "supersecretvalue123" not in client.get("/security/approvals").text


def test_status_shows_the_mode_the_limits_and_my_pending_count(monkeypatch):
    client = make_client(monkeypatch, mode="flag")
    tool_guard.get_approval_store().request(7, "write_file", "x")
    tool_guard.get_approval_store().request(9, "write_file", "y")
    body = client.get("/security/status").json()
    assert body["mode"] == "flag"
    assert body["max_total_chars"] == 32_000
    assert body["chat_rate_max"] == 120
    assert body["approval_timeout_seconds"] == 60.0
    assert body["pending_approvals"] == 1  # only mine


def test_my_events_are_listed_newest_first_and_only_mine(monkeypatch):
    client = make_client(monkeypatch)
    store.record_event(7, "injection", "blocked", "ignore_previous")
    store.record_event(8, "rate_limited", "blocked", "")
    store.record_event(7, "tool_approval", "flagged", "write_file")
    body = client.get("/security/events").json()
    assert body["total"] == 2
    assert [e["kind"] for e in body["items"]] == ["tool_approval", "injection"]
    assert {e["user_id"] for e in body["items"]} == {7}


def test_paging_parameters_are_validated(monkeypatch):
    client = make_client(monkeypatch)
    store.record_event(7, "a", "x", "")
    store.record_event(7, "b", "x", "")
    assert client.get("/security/events?limit=0").status_code == 422
    assert client.get("/security/events?limit=1000").status_code == 422
    assert client.get("/security/events?offset=-1").status_code == 422
    one = client.get("/security/events?limit=1").json()
    assert len(one["items"]) == 1 and one["total"] == 2


def test_my_audit_trail_shows_only_my_rows(monkeypatch):
    client = make_client(monkeypatch)
    store.record_audit(7, "tool_approved", "write_file")
    store.record_audit(8, "tool_denied", "write_file")
    items = client.get("/security/audit").json()["items"]
    assert [a["action"] for a in items] == ["tool_approved"]


def test_approve_and_deny_are_written_to_the_audit_trail(monkeypatch):
    client = make_client(monkeypatch)
    approvals = tool_guard.get_approval_store()
    first = approvals.request(7, "write_file", "x")
    second = approvals.request(7, "send_email", "y")
    client.post(f"/security/approvals/{first.id}/approve")
    client.post(f"/security/approvals/{second.id}/deny")
    rows = store.list_audit(7)
    assert [(r["action"], r["target"]) for r in rows] == [
        ("tool_denied", "send_email"),
        ("tool_approved", "write_file"),
    ]


def test_consent_can_be_given_and_withdrawn(monkeypatch):
    client = make_client(monkeypatch)
    assert client.get("/security/consents").json() == {"purposes": {"voice_biometrics": False}}
    on = client.put("/security/consents/voice_biometrics", json={"granted": True})
    assert on.status_code == 200 and on.json()["purposes"]["voice_biometrics"] is True
    off = client.put("/security/consents/voice_biometrics", json={"granted": False})
    assert off.json()["purposes"]["voice_biometrics"] is False
    assert [r["action"] for r in store.list_audit(7)] == ["consent_revoked", "consent_granted"]


def test_unknown_consent_purpose_is_a_bad_request(monkeypatch):
    client = make_client(monkeypatch)
    response = client.put("/security/consents/mind_reading", json={"granted": True})
    assert response.status_code == 400
    assert response.json()["error"]["details"]["allowed"] == ["voice_biometrics"]


def test_export_contains_only_my_data(monkeypatch):
    client = make_client(monkeypatch)
    store.record_event(7, "injection", "blocked", "")
    store.record_event(8, "injection", "blocked", "")
    store.record_audit(7, "tool_approved", "write_file")
    body = client.get("/security/privacy/export").json()
    assert len(body["events"]) == 1 and body["events"][0]["user_id"] == 7
    assert [a["action"] for a in body["audit"]] == ["tool_approved"]
    assert body["consents"] == {"voice_biometrics": False}


def test_delete_my_data_removes_mine_and_keeps_other_users_data(monkeypatch):
    client = make_client(monkeypatch)
    store.record_event(7, "injection", "blocked", "")
    store.record_event(8, "injection", "blocked", "")
    store.set_consent(7, "voice_biometrics", True)
    response = client.delete("/security/privacy/data")
    assert response.status_code == 200
    assert response.json() == {
        "events": 1, "consents": 1, "facts": 0, "tasks": 0, "models": 0, "workflows": 0,
        "task_runs": 0, "simulations": 0, "workspaces": 0,
    }
    assert client.get("/security/events").json()["total"] == 0
    assert len(store.list_events(8)) == 1
    assert "privacy_delete" in [r["action"] for r in store.list_audit(7)]


def test_admin_endpoints_are_forbidden_for_a_normal_user(monkeypatch):
    client = make_client(monkeypatch, role="user")
    for path in ("/security/admin/events", "/security/admin/audit"):
        response = client.get(path)
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "forbidden"


def test_admin_sees_the_events_of_all_users_and_can_filter(monkeypatch):
    client = make_client(monkeypatch, role="admin", user_id=1)
    store.record_event(7, "injection", "blocked", "")
    store.record_event(8, "rate_limited", "blocked", "")
    everyone = client.get("/security/admin/events").json()
    assert everyone["total"] == 2 and {e["user_id"] for e in everyone["items"]} == {7, 8}
    only_eight = client.get("/security/admin/events?user_id=8").json()
    assert only_eight["total"] == 1 and only_eight["items"][0]["kind"] == "rate_limited"


def test_admin_sees_the_audit_trail_of_all_users(monkeypatch):
    client = make_client(monkeypatch, role="admin", user_id=1)
    store.record_audit(7, "tool_approved", "write_file")
    store.record_audit(8, "consent_granted", "voice_biometrics")
    items = client.get("/security/admin/audit").json()["items"]
    assert {a["user_id"] for a in items} == {7, 8}
    assert len(client.get("/security/admin/audit?user_id=7").json()["items"]) == 1