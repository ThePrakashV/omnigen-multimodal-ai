import asyncio
import time

import pytest

from src.agents.graph import AgentEngine
from src.agents.tools import TOOLS, Tool
from src.api.routes import workflows as route
from src.core.exceptions import BadRequestError
from src.llm.base import LLMProvider
from src.workflows import engine as engine_module
from src.workflows import executor as executor_module
from src.workflows.engine import NodeFailed, RunContext, evaluate, execute_workflow, render
from src.workflows.spec import WorkflowSpec
from src.workflows.templates import TEMPLATES
from src.workflows.validate import validate

URL = "/api/v1/workflows"


class EchoProvider(LLMProvider):
    """Answers with the prompt, and records how many calls ran at the same time."""

    name = "echo"

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.active = self.most = 0

    def is_configured(self) -> bool:
        return True

    async def stream(self, messages, model=None):
        self.active += 1
        self.most = max(self.most, self.active)
        await asyncio.sleep(self.delay)
        self.active -= 1
        yield "echo: " + messages[-1].content


@pytest.fixture()
def echo(monkeypatch):
    provider = EchoProvider()
    monkeypatch.setattr(engine_module, "get_provider", lambda name=None: provider)
    return provider


@pytest.fixture(autouse=True)
def fresh_executor(monkeypatch):
    monkeypatch.setattr(executor_module, "_executor", None)


def node(node_id, kind, **config):
    return {"id": node_id, "type": kind, "config": config}


def edge(source, target, port="out"):
    return {"source": source, "target": target, "port": port}


def make(nodes, edges) -> WorkflowSpec:
    return WorkflowSpec(nodes=nodes, edges=edges)


def simple() -> WorkflowSpec:
    return make(
        [node("text", "input", name="text"), node("out", "output", name="result")],
        [edge("text", "out")],
    )


def run(spec, inputs=None, tools=None, events=None):
    async def notify(node_id, state, message):
        if events is not None:
            events.append((node_id, state))

    ctx = RunContext(1, AgentEngine(), None, inputs or {}, tools if tools is not None else TOOLS)
    return asyncio.run(execute_workflow(spec, ctx, notify))


def messages(spec):
    return " | ".join(p.message for p in validate(spec, set(TOOLS)))


# ---------- validation ----------

def test_every_template_is_valid():
    for template in TEMPLATES:
        assert validate(WorkflowSpec(**template["spec"]), set(TOOLS)) == [], template["id"]


def test_empty_workflow_needs_input_and_output():
    text = messages(make([], []))
    assert "input node" in text and "output node" in text


def test_a_loop_is_refused():
    spec = make(
        [node("a", "input", name="a"), node("b", "template", template="x"),
         node("c", "template", template="y"), node("o", "output", name="o")],
        [edge("a", "b"), edge("b", "c"), edge("c", "b"), edge("c", "o")],
    )
    assert "loop" in messages(spec)


@pytest.mark.parametrize("spec, expected", [
    (make([node("a", "input", name="a"), node("o", "output", name="o"),
           node("t", "template", template="x")], [edge("a", "o")]), "Nothing is connected"),
    (make([node("a", "input", name="a"), node("o", "output", name="o")],
          [edge("a", "missing")]), "does not exist"),
    (make([node("a", "input", name="a"), node("t", "tool", tool="rm_rf"),
           node("o", "output", name="o")], [edge("a", "t"), edge("t", "o")]), "not available"),
    (make([node("a", "input", name="a"), node("c", "condition", operator="contains"),
           node("o", "output", name="o")], [edge("a", "c"), edge("c", "o")]), "true or false"),
    (make([node("a", "input", name="a"), node("t", "template", template="{{later}}"),
           node("o", "output", name="o")], [edge("a", "t"), edge("t", "o")]), "runs before"),
    (make([node("a", "input", name="a", shell="ls"), node("o", "output", name="o")],
          [edge("a", "o")]), "Unknown setting"),
    (make([node("a", "input", name="a"), node("m", "llm", prompt="x", system="{{a}}"),
           node("o", "output", name="o")], [edge("a", "m"), edge("m", "o")]), "system instruction"),
])
def test_problems_are_named(spec, expected):
    assert expected in messages(spec)


# ---------- engine ----------

def test_sequential_run(echo):
    spec = make(
        [node("q", "input", name="q"), node("m", "llm", prompt="Say {{input}}"),
         node("o", "output", name="answer")],
        [edge("q", "m"), edge("m", "o")],
    )
    assert run(spec, {"q": "hi"}) == {"answer": "echo: Say hi"}


@pytest.mark.parametrize("text, expected", [("yes please", "YES"), ("no", "NO")])
def test_only_the_chosen_branch_runs(text, expected):
    spec = make(
        [node("q", "input", name="q"), node("c", "condition", operator="contains", value="yes"),
         node("y", "template", template="YES"), node("n", "template", template="NO"),
         node("o", "output", name="o")],
        [edge("q", "c"), edge("c", "y", "true"), edge("c", "n", "false"),
         edge("y", "o"), edge("n", "o")],
    )
    events = []
    assert run(spec, {"q": text}, events=events) == {"o": expected}
    assert len([e for e in events if e[1] == "skipped"]) == 1


def test_independent_tools_run_in_parallel():
    started = []

    async def slow(ctx, text):
        started.append(time.perf_counter())
        await asyncio.sleep(0.2)
        return text

    tools = {"calculator": Tool("calculator", "d", slow)}
    spec = make(
        [node("q", "input", name="q"), node("a", "tool", tool="calculator"),
         node("b", "tool", tool="calculator"), node("o", "output", name="o")],
        [edge("q", "a"), edge("q", "b"), edge("a", "o"), edge("b", "o")],
    )
    run(spec, {"q": "1"}, tools=tools)
    assert abs(started[0] - started[1]) < 0.1


def test_model_calls_run_one_at_a_time(monkeypatch):
    provider = EchoProvider(delay=0.05)
    monkeypatch.setattr(engine_module, "get_provider", lambda name=None: provider)
    run(WorkflowSpec(**TEMPLATES[2]["spec"]), {"topic": "Docker"})
    assert provider.most == 1


def test_a_failing_node_stops_the_run():
    spec = make(
        [node("q", "input", name="q"),
         node("c", "condition", operator="greater_than", value="1"),
         node("o", "output", name="o")],
        [edge("q", "c"), edge("c", "o", "true")],
    )
    with pytest.raises(NodeFailed, match="not a number"):
        run(spec, {"q": "abc"})


@pytest.mark.parametrize("found, expected", [
    ("No matching passages found in the uploaded documents.", "Answer briefly"),
    ("[1] office opens at 9", "Answer only from these passages"),
])
def test_documents_template_picks_the_branch(echo, found, expected):
    async def search(ctx, text):
        return found

    tools = {"rag_search": Tool("rag_search", "d", search)}
    out = run(WorkflowSpec(**TEMPLATES[1]["spec"]), {"question": "When?"}, tools=tools)
    assert expected in out["answer"]


def test_live_status_frames_are_sent(client, monkeypatch):
    frames = []

    async def capture(user_id, frame):
        frames.append(frame)
        return 1

    monkeypatch.setattr(route.manager, "send_to_user", capture)
    headers = _headers(client)
    with client:
        run_id = client.post(f"{URL}/runs", headers=headers,
                             json={"spec": simple().model_dump()}).json()["id"]
        _wait(client, headers, run_id)
    assert {f["type"] for f in frames} == {"workflow_status"}
    assert ("out", "done") in [(f["node_id"], f["state"]) for f in frames]
    assert frames[-1]["state"] == "done" and frames[-1]["run_id"] == run_id


def test_inserted_text_is_not_expanded_again():
    assert render("{{input}}", "{{secret}}", {"secret": "x"}) == "{{secret}}"


def test_numbers_in_conditions():
    assert evaluate("greater_than", "1,200", "1000")
    assert not evaluate("less_than", "5", "3")
    with pytest.raises(BadRequestError):
        evaluate("less_than", "five", "3")


# ---------- API ----------

def _headers(client, email="flow@example.com") -> dict:
    password = "StrongPass123"
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Flow Tester", "password": password},
    )
    token = client.post(
        "/api/v1/auth/login", data={"username": email, "password": password}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _wait(client, headers, run_id) -> dict:
    for _ in range(200):
        data = client.get(f"{URL}/runs/{run_id}", headers=headers).json()
        if data["status"] != "running":
            return data
        time.sleep(0.02)
    raise AssertionError("run did not finish")


def test_login_is_needed(client):
    assert client.get(URL).status_code == 401
    assert client.get(f"{URL}/catalog").status_code == 401


def test_save_load_and_owner_only(client):
    mine, other = _headers(client), _headers(client, "other@example.com")
    body = {"name": "draft", "spec": {"nodes": [], "edges": []}}  # drafts may be unfinished
    created = client.post(URL, json=body, headers=mine)
    assert created.status_code == 201
    one = f"{URL}/{created.json()['id']}"
    assert client.get(one, headers=mine).json()["name"] == "draft"
    assert client.put(one, json={**body, "name": "new"}, headers=mine).json()["name"] == "new"
    assert client.get(one, headers=other).status_code == 404
    assert client.put(one, json=body, headers=other).status_code == 404
    assert client.delete(one, headers=other).status_code == 404
    assert client.get(URL, headers=other).json() == []
    assert client.delete(one, headers=mine).status_code == 204


def test_invalid_workflow_does_not_run(client):
    response = client.post(f"{URL}/runs", headers=_headers(client),
                           json={"spec": {"nodes": [], "edges": []}})
    assert response.status_code == 400
    assert response.json()["error"]["details"]


def test_run_to_the_end(client):
    headers = _headers(client)
    with client:  # keeps one event loop, so the background task can finish
        started = client.post(f"{URL}/runs", headers=headers,
                              json={"spec": simple().model_dump(), "inputs": {"text": "vanakkam"}})
        assert started.status_code == 202
        done = _wait(client, headers, started.json()["id"])
        assert done["status"] == "done" and done["outputs"] == {"result": "vanakkam"}
        assert done["nodes"]["out"]["state"] == "done"
        other = _headers(client, "other@example.com")
        assert client.get(f"{URL}/runs/{done['id']}", headers=other).status_code == 404
        assert client.delete(f"{URL}/runs/{done['id']}", headers=headers).status_code == 204


def test_one_run_at_a_time_and_cancel(client, monkeypatch):
    monkeypatch.setattr(engine_module, "get_provider", lambda name=None: EchoProvider(delay=30))
    headers = _headers(client)
    body = {"spec": TEMPLATES[0]["spec"], "inputs": {"text": "abc"}}
    with client:
        first = client.post(f"{URL}/runs", headers=headers, json=body).json()
        assert client.post(f"{URL}/runs", headers=headers, json=body).status_code == 409
        assert client.delete(f"{URL}/runs/{first['id']}", headers=headers).status_code == 409
        other = _headers(client, "other@example.com")
        assert client.post(f"{URL}/runs/{first['id']}/cancel", headers=other).status_code == 404
        stopped = client.post(f"{URL}/runs/{first['id']}/cancel", headers=headers).json()
        assert stopped["status"] == "cancelled"
        assert client.post(f"{URL}/runs", headers=headers, json=body).status_code == 202


def test_unknown_input_is_refused(client):
    response = client.post(f"{URL}/runs", headers=_headers(client),
                           json={"spec": simple().model_dump(), "inputs": {"nope": "x"}})
    assert response.status_code == 400


def test_catalog_lists_tools_and_templates(client):
    data = client.get(f"{URL}/catalog", headers=_headers(client)).json()
    assert "calculator" in [t["name"] for t in data["tools"]]
    assert len(data["templates"]) == 3
    assert route.MAX_INPUT_CHARS == 4000