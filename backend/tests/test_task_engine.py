"""Phase 33: Task Execution Engine."""

import asyncio
import time

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from src.db import session as db_session
from src.db.base import Base
from src.db.session import get_db
from src.main import app
from src.agents.tools import TOOLS, Tool
from src.api.routes import task_engine as route
from src.security import tool_guard
from src.security.tool_policy import set_trusted_plugin_tools
from src.tasks import engine as engine_module
from src.tasks import planner, store, verify
from src.tasks.spec import Check, TaskPlan
from src.tasks.validate import order, validate

URL = "/api/v1/tasks"


@pytest.fixture()
def client(client, monkeypatch, tmp_path):
    """A background runner and the API use the database at the same time here.

    The shared in-memory SQLite of conftest.py has only one connection, so closing one
    session can throw away another session's unsaved write. A file database gives each
    session its own connection, like PostgreSQL does.
    """
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}",
                           connect_args={"check_same_thread": False}, poolclass=NullPool)
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_get_db():
        with session_factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(db_session, "SessionLocal", session_factory)
    yield client
    engine.dispose()


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(engine_module, "_executor", None)
    tool_guard.reset_approval_store()
    yield
    tool_guard.reset_approval_store()


def step(step_id, kind="tool", **more):
    data = {"id": step_id, "kind": kind, **more}
    if kind == "tool":
        data.setdefault("tool", "calculator")
        data.setdefault("input", "2 + 3")
    return data


def plan(*steps) -> TaskPlan:
    return TaskPlan(steps=list(steps))


class Scripted:
    """A provider that gives the prepared replies one by one."""

    name = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    async def complete(self, messages, model=None):
        self.seen.append(messages)
        return self.replies.pop(0)


def run(task_plan, tools=None, previous=None, executor=None, decide=None):
    """Run a plan to the end and return (status, steps)."""
    executor = executor or engine_module.TaskExecutor()

    async def main():
        ctx = engine_module.TaskContext(1, engine_module.AgentEngine(), None, tools or TOOLS)
        task = store.create(1, "goal", task_plan.model_dump())
        await executor.start(task["id"], task_plan, previous or {}, ctx)
        for _ in range(500):
            if decide is not None:
                for item in tool_guard.get_approval_store().list_pending(1):
                    tool_guard.get_approval_store().decide(1, item.id, decide)
            if not executor.is_active(task["id"]):
                break
            await asyncio.sleep(0.01)
        return store.get(1, task["id"])

    done = asyncio.run(main())
    return done["status"], done["steps"]


def fake_tool(name, result="ok", fail_times=0):
    calls = []

    async def work(ctx, text):
        calls.append(text)
        if len(calls) <= fail_times:
            raise RuntimeError("boom")
        return result

    return Tool(name, "fake", work), calls


# ---------- plan and verification rules ----------

def test_validate_finds_loops_and_unknown_names():
    loop = plan(step("a", depends_on=["b"]), step("b", depends_on=["a"]))
    assert "loop" in validate(loop, {"calculator"})[0]
    assert "unknown step" in validate(plan(step("a", depends_on=["x"])), {"calculator"})[0]
    assert "not available" in validate(plan(step("a", tool="rm")), {"calculator"})[0]
    assert validate(plan(), {"calculator"}) == ["The plan has no steps"]


def test_placeholder_needs_a_dependency():
    bad = plan(step("a"), step("b", input="{{a}} + 1"))
    assert "must be a step it depends on" in validate(bad, {"calculator"})[0]


def test_order_follows_dependencies():
    steps = plan(step("b", depends_on=["a"]), step("a"))
    assert [s.id for s in order(steps)] == ["a", "b"]


@pytest.mark.parametrize("output,check,tool,verdict", [
    ("5", Check(), "calculator", "verified"),
    ("hello", Check(), "", "unverified"),
    ("", Check(), "calculator", "failed"),
    ("Calculator error: Division by zero", Check(), "calculator", "failed"),
    ("Total: 5", Check(kind="contains", value="total"), "", "verified"),
    ("abc", Check(kind="is_number"), "", "failed"),
    ("all good", Check(kind="not_contains", value="good"), "", "failed"),
])
def test_verify(output, check, tool, verdict):
    assert verify.verify(output, check, tool)[0] == verdict


# ---------- engine ----------

def test_steps_pass_results_on(client):
    status, steps = run(plan(step("a"), step("b", input="{{a}} * 10", depends_on=["a"])))
    assert status == "done"
    assert steps["b"]["output"] == "50" and steps["b"]["verdict"] == "verified"


def test_failed_step_skips_only_what_depends_on_it(client):
    status, steps = run(plan(
        step("a", input="1 / 0"), step("b", depends_on=["a"]), step("c"),
    ))
    assert status == "failed"
    assert [steps[i]["state"] for i in "abc"] == ["failed", "skipped", "done"]


def test_read_tool_is_retried(client):
    tool, calls = fake_tool("calculator", fail_times=2)
    status, steps = run(plan(step("a")), tools={"calculator": tool})
    assert status == "done" and len(calls) == 3 and steps["a"]["attempts"] == 3


@pytest.mark.parametrize("decision,status,count", [(True, "done", 1), (False, "failed", 0)])
def test_sensitive_tool_needs_approval_in_every_mode(client, decision, status, count):
    tool, calls = fake_tool("write_file")
    result, _ = run(plan(step("a", tool="write_file")), tools={"write_file": tool},
                    decide=decision)
    assert result == status and len(calls) == count


def test_sensitive_tool_is_never_retried(client):
    tool, calls = fake_tool("write_file", fail_times=5)
    status, _ = run(plan(step("a", tool="write_file")), tools={"write_file": tool}, decide=True)
    assert status == "failed" and len(calls) == 1


def test_no_answer_to_approval_is_a_no(client, monkeypatch):
    tool, calls = fake_tool("write_file")
    store_ = tool_guard.ApprovalStore(0.05, 5)
    status, steps = run(plan(step("a", tool="write_file")), tools={"write_file": tool},
                        executor=engine_module.TaskExecutor(approvals=lambda: store_))
    assert status == "failed" and not calls and "expired" in steps["a"]["reason"]


def test_untrusted_plugin_needs_approval():
    set_trusted_plugin_tools(["plugin_safe"])
    try:
        assert engine_module.needs_approval("plugin_net")
        assert not engine_module.needs_approval("plugin_safe")
        assert not engine_module.needs_approval("calculator")
    finally:
        set_trusted_plugin_tools([])


def test_resume_does_not_run_done_steps_again(client):
    tool, calls = fake_tool("calculator")
    previous = {"a": {"state": "done", "output": "7", "verdict": "verified", "approval_id": ""}}
    status, steps = run(plan(step("a"), step("b", depends_on=["a"])),
                        tools={"calculator": tool}, previous=previous)
    assert status == "done" and len(calls) == 1 and steps["a"]["output"] == "7"


def test_step_timeout(client):
    async def slow(ctx, text):
        await asyncio.sleep(5)

    status, steps = run(plan(step("a")), tools={"calculator": Tool("calculator", "s", slow)},
                        executor=engine_module.TaskExecutor(step_timeout=0.02))
    assert status == "failed" and "too long" in steps["a"]["reason"]


def test_llm_step_gets_earlier_output_as_data(client, monkeypatch):
    provider = Scripted("The answer is 5")
    monkeypatch.setattr(engine_module, "get_provider", lambda name=None: provider)
    status, steps = run(plan(
        step("a"),
        step("b", "llm", input="Explain {{a}}", depends_on=["a"]),
    ))
    assert status == "done" and steps["b"]["verdict"] == "unverified"
    assert "<data>5</data>" in provider.seen[0][1].content


def test_workflow_step(client):
    from src.workflows import store as workflow_store

    spec = {
        "nodes": [{"id": "text", "type": "input", "config": {"name": "text"}},
                  {"id": "out", "type": "output", "config": {"name": "result"}}],
        "edges": [{"source": "text", "target": "out"}],
    }
    saved = workflow_store.save_workflow(1, None, "copy", "", spec)
    status, steps = run(plan(step("a", "workflow", workflow_id=saved["id"], input="hello")))
    assert status == "done" and steps["a"]["output"] == "hello"


# ---------- planner ----------

def test_planner_retries_then_returns_a_valid_plan():
    good = '{"steps": [{"id": "s1", "kind": "tool", "tool": "calculator", "input": "1+1"}]}'
    provider = Scripted("sure!", good)
    result = asyncio.run(planner.make_plan("add", TOOLS, provider))
    assert result.steps[0].tool == "calculator" and len(provider.seen) == 2


def test_planner_refuses_unknown_tools():
    bad = '{"steps": [{"id": "s1", "kind": "tool", "tool": "shell", "input": "dir"}]}'
    with pytest.raises(Exception, match="could not make a usable plan"):
        asyncio.run(planner.make_plan("x", TOOLS, Scripted(bad, bad)))


# ---------- API ----------

def auth(client, email="task@example.com"):
    body = {"email": email, "full_name": "Task Tester", "password": "StrongPass123"}
    client.post("/api/v1/auth/register", json=body)
    token = client.post(
        "/api/v1/auth/login", data={"username": email, "password": body["password"]}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def wait(client, headers, task_id):
    for _ in range(300):
        task = client.get(f"{URL}/{task_id}", headers=headers).json()
        if task["status"] != "running":
            return task
        time.sleep(0.01)
    raise AssertionError("task did not finish")


def test_api_create_run_history_and_privacy(client):
    with client:
        me = auth(client)
        body = {"goal": "add", "plan": {"steps": [step("a")]}}
        task = client.post(URL, json=body, headers=me).json()
        assert task["status"] == "draft"
        assert client.post(f"{URL}/{task['id']}/run", json={}, headers=me).status_code == 202
        done = wait(client, me, task["id"])
        assert done["status"] == "done" and done["verified"] is True
        assert client.post(f"{URL}/{task['id']}/run", json={}, headers=me).status_code == 409
        assert len(client.get(URL, headers=me).json()) == 1
        export = client.get("/api/v1/security/privacy/export", headers=me).json()
        assert len(export["task_runs"]) == 1
        gone = client.delete("/api/v1/security/privacy/data", headers=me).json()
        assert gone["task_runs"] == 1 and client.get(URL, headers=me).json() == []


def test_api_other_user_sees_nothing(client):
    me, other = auth(client), auth(client, "other@example.com")
    task = client.post(URL, json={"goal": "x"}, headers=me).json()
    assert client.get(f"{URL}/{task['id']}", headers=other).status_code == 404
    assert client.delete(f"{URL}/{task['id']}", headers=other).status_code == 404
    assert client.get(URL, headers=other).json() == []


def test_api_rejects_empty_plan_and_marks_interrupted(client):
    me = auth(client)
    task = client.post(URL, json={"goal": "x"}, headers=me).json()
    assert client.post(f"{URL}/{task['id']}/run", json={}, headers=me).status_code == 400
    store.update(task["id"], status="running")  # as left behind by a restart
    assert client.get(f"{URL}/{task['id']}", headers=me).json()["status"] == "interrupted"


def test_api_cancel_while_waiting_for_approval(client, monkeypatch):
    tool, calls = fake_tool("write_file")
    engine = route.get_agent_engine()
    monkeypatch.setattr(engine, "tools", {**engine.tools, "write_file": tool})
    with client:
        me = auth(client)
        body = {"goal": "w", "plan": {"steps": [step("a", tool="write_file")]}}
        task = client.post(URL, json=body, headers=me).json()
        client.post(f"{URL}/{task['id']}/run", json={}, headers=me)
        for _ in range(200):
            now = client.get(f"{URL}/{task['id']}", headers=me).json()
            if now["steps"]["a"]["state"] == "waiting_approval":
                break
            time.sleep(0.01)
        assert now["steps"]["a"]["approval_id"]
        cancelled = client.post(f"{URL}/{task['id']}/cancel", headers=me).json()
        assert cancelled["status"] == "cancelled" and not calls
        assert client.get("/api/v1/security/approvals", headers=me).json()["items"] == []


def test_voice_command_only_makes_a_draft(client):
    me = auth(client)
    reply = client.post("/api/v1/assistant/command", headers=me,
                        json={"text": "Plan a task to check the total"}).json()
    assert reply["handled"] is True
    tasks = client.get(URL, headers=me).json()
    assert [(t["goal"], t["status"]) for t in tasks] == [("check the total", "draft")]