import asyncio

import pytest

import src.mcp_tools.registry as registry_module
from src.agents.graph import AgentEngine, get_agent_engine
from src.api.routes import agents as agents_route
from src.core.exceptions import BadRequestError, ServiceUnavailableError
from src.llm.base import LLMProvider
from src.main import app
from src.mcp_tools.adapter import agent_tool_name, describe
from src.mcp_tools.client import McpClient, RemoteTool
from src.mcp_tools.registry import (
    McpToolRegistry,
    attach_mcp_tools,
    get_mcp_registry,
    get_utcp_registry,
)
from src.utcp_tools.client import (
    UTCP_URL_ENV,
    UtcpToolClient,
    map_utcp_error,
    result_to_text,
    schema_to_dict,
)

TEXT_SCHEMA = {"properties": {"text": {"type": "string"}}, "required": ["text"]}
BUILTIN = ["calculator", "current_time", "rag_search", "memory_search"]
MCP_NAME = "mcp_local_word_count"
UTCP_NAME = "utcp_omnigen_slugify"
TOOL_UTCP = '{"action": "tool", "tool": "utcp_omnigen_slugify", "input": "Hello OmniGen World"}'
FINAL = '{"action": "final", "answer": "The slug is hello-omnigen-world."}'


# ---------- test doubles and helpers ----------

class FakeClient(McpClient):
    def __init__(self, server="local", tool="word_count", list_error=None,
                 call_error=None, output="3"):
        self.server = server
        self.tool = tool
        self.list_error = list_error
        self.call_error = call_error
        self.output = output
        self.calls = []

    def servers(self):
        return [self.server]

    async def list_tools(self, server):
        if self.list_error:
            raise self.list_error
        return [RemoteTool(self.tool, "Does something.", TEXT_SCHEMA)]

    async def call_tool(self, server, tool, arguments):
        self.calls.append((server, tool, arguments))
        if self.call_error:
            raise self.call_error
        return self.output


class ScriptedProvider(LLMProvider):
    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def is_configured(self) -> bool:
        return True

    async def stream(self, messages, model=None):
        self.prompts.append(messages)
        yield self.replies.pop(0) if self.replies else FINAL


class _Status422(Exception):
    status = 422


def _mcp_registry(**kwargs):
    return McpToolRegistry(FakeClient(**kwargs), clock=lambda: 0.0)


def _utcp_registry(**kwargs):
    client = FakeClient(server="omnigen", tool="slugify", output='{"slug": "hello-omnigen-world"}', **kwargs)
    return McpToolRegistry(client, clock=lambda: 0.0, protocol="utcp"), client


def _run(engine, provider, question="Make a slug.", **kwargs):
    async def emit(frame):
        return None

    return asyncio.run(
        engine.run(
            user_id=1,
            question=question,
            provider=provider,
            model=None,
            embedder=None,
            emit=emit,
            **kwargs,
        )
    )


def _auth_headers(client, email: str = "utcpagent@example.com") -> dict:
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Utcp Agent", "password": "StrongPass123"},
    )
    response = client.post(
        "/api/v1/auth/login", data={"username": email, "password": "StrongPass123"}
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


@pytest.fixture()
def real_engine():
    engine = get_agent_engine()
    original = engine.tools
    yield engine
    engine.tools = original


# ---------- error mapping and result handling ----------

def test_map_error_422_is_a_short_bad_request():
    error = map_utcp_error(_Status422("x" * 5000), "omnigen")
    assert isinstance(error, BadRequestError)
    assert "422" in error.message
    assert len(error.message) < 100


def test_map_error_connection_problem_is_503():
    error = map_utcp_error(ConnectionError("x" * 5000), "omnigen")
    assert isinstance(error, ServiceUnavailableError)
    assert "x" * 50 not in error.message


def test_map_error_timeout_is_503():
    assert isinstance(map_utcp_error(asyncio.TimeoutError(), "omnigen"), ServiceUnavailableError)


def test_map_error_tool_not_found_is_400():
    error = map_utcp_error(ValueError("Tool not found: omnigen.nope"), "omnigen")
    assert isinstance(error, BadRequestError)


def test_result_to_text():
    assert result_to_text({"slug": "a"}) == '{"slug": "a"}'
    assert result_to_text("  hello ") == "hello"
    assert result_to_text(None) == "(empty result)"


def test_result_to_text_is_cut():
    assert len(result_to_text("x" * 9000)) == 5000


def test_schema_to_dict_from_the_real_json_schema_model():
    from utcp.data.tool import JsonSchema

    schema = JsonSchema(
        type="object",
        properties={"text": JsonSchema(type="string")},
        required=["text"],
    )
    result = schema_to_dict(schema)
    assert result["properties"]["text"]["type"] == "string"
    assert result["required"] == ["text"]


# ---------- client rules that need no network ----------

def test_client_lists_manuals():
    assert UtcpToolClient.from_url("http://example.com/manual").servers() == ["omnigen"]


def test_client_unknown_manual_is_400():
    client = UtcpToolClient.from_url("http://example.com/manual")
    with pytest.raises(BadRequestError):
        asyncio.run(client.call_tool("nope", "slugify", {}))
    with pytest.raises(BadRequestError):
        asyncio.run(client.list_tools("nope"))


def test_client_blocks_tool_not_in_allowlist():
    client = UtcpToolClient.from_url("http://example.com/manual")
    with pytest.raises(BadRequestError) as info:
        asyncio.run(client.call_tool("omnigen", "delete_everything", {}))
    assert "not allowed" in info.value.message


def test_client_rejects_huge_arguments():
    client = UtcpToolClient.from_url("http://example.com/manual")
    with pytest.raises(BadRequestError):
        asyncio.run(client.call_tool("omnigen", "slugify", {"text": "x" * 20_001}))


def test_real_library_with_an_unreachable_manual_does_not_crash():
    client = UtcpToolClient.from_url("http://127.0.0.1:9/manual")
    try:
        tools = asyncio.run(client.list_tools("omnigen"))
    except ServiceUnavailableError:
        tools = []
    assert tools == []
    with pytest.raises((ServiceUnavailableError, BadRequestError)):
        asyncio.run(client.call_tool("omnigen", "slugify", {"text": "hello"}))


# ---------- names and labels ----------

def test_utcp_names_and_labels():
    assert agent_tool_name("omnigen", "slugify", "utcp") == UTCP_NAME
    assert agent_tool_name("local", "word_count") == MCP_NAME
    remote = RemoteTool("slugify", "Make a slug.", TEXT_SCHEMA)
    assert describe("omnigen", remote, "utcp").startswith("[UTCP omnigen] Make a slug.")
    assert describe("local", remote).startswith("[MCP local]")


# ---------- MCP and UTCP side by side ----------

def test_mcp_and_utcp_tools_do_not_remove_each_other():
    engine = AgentEngine()
    utcp, _ = _utcp_registry()
    asyncio.run(attach_mcp_tools(engine, _mcp_registry()))
    asyncio.run(attach_mcp_tools(engine, utcp))
    assert list(engine.tools) == BUILTIN + [MCP_NAME, UTCP_NAME]
    asyncio.run(attach_mcp_tools(engine, _mcp_registry()))
    assert list(engine.tools) == BUILTIN + [MCP_NAME, UTCP_NAME]


def test_utcp_down_removes_only_the_utcp_tools():
    engine = AgentEngine()
    utcp, _ = _utcp_registry()
    asyncio.run(attach_mcp_tools(engine, _mcp_registry()))
    asyncio.run(attach_mcp_tools(engine, utcp))
    broken, _ = _utcp_registry(list_error=ServiceUnavailableError("down"))
    asyncio.run(attach_mcp_tools(engine, broken))
    assert list(engine.tools) == BUILTIN + [MCP_NAME]


def test_agent_uses_utcp_tool():
    engine = AgentEngine()
    registry, client = _utcp_registry()
    asyncio.run(attach_mcp_tools(engine, registry))
    result = _run(engine, ScriptedProvider([TOOL_UTCP, FINAL]))
    assert result.stopped == "final"
    assert result.steps[0].tool == UTCP_NAME
    assert result.steps[0].output == '{"slug": "hello-omnigen-world"}'
    assert client.calls == [("omnigen", "slugify", {"text": "Hello OmniGen World"})]


def test_utcp_failure_becomes_an_observation():
    engine = AgentEngine()
    registry, _ = _utcp_registry(
        call_error=ServiceUnavailableError("UTCP manual 'omnigen' is not available")
    )
    asyncio.run(attach_mcp_tools(engine, registry))
    result = _run(engine, ScriptedProvider([TOOL_UTCP, FINAL]))
    assert result.stopped == "final"
    assert result.steps[0].output == "Tool error: UTCP manual 'omnigen' is not available"


# ---------- UTCP is switched on by an environment variable ----------

def test_utcp_is_off_without_the_environment_variable(monkeypatch):
    monkeypatch.delenv(UTCP_URL_ENV, raising=False)
    monkeypatch.setattr(registry_module, "_utcp_cache", None)
    assert get_utcp_registry() is None


def test_utcp_registry_is_created_from_the_environment_variable(monkeypatch):
    monkeypatch.setenv(UTCP_URL_ENV, "http://127.0.0.1:8000/api/v1/utcp/manual")
    monkeypatch.setattr(registry_module, "_utcp_cache", None)
    registry = get_utcp_registry()
    assert registry is not None
    assert registry.protocol == "utcp"
    assert get_utcp_registry() is registry


def test_utcp_registry_is_rebuilt_when_the_url_changes(monkeypatch):
    monkeypatch.setattr(registry_module, "_utcp_cache", None)
    monkeypatch.setenv(UTCP_URL_ENV, "http://a.example/manual")
    first = get_utcp_registry()
    monkeypatch.setenv(UTCP_URL_ENV, "http://b.example/manual")
    assert get_utcp_registry() is not first


# ---------- endpoints ----------

def test_api_status_lists_mcp_and_utcp_tools(client, real_engine):
    utcp, _ = _utcp_registry()
    mcp = _mcp_registry()
    app.dependency_overrides[get_mcp_registry] = lambda: mcp
    app.dependency_overrides[get_utcp_registry] = lambda: utcp
    response = client.get("/api/v1/agents/status", headers=_auth_headers(client))
    assert response.status_code == 200
    names = [t["name"] for t in response.json()["tools"]]
    assert names == BUILTIN + [MCP_NAME, UTCP_NAME]


def test_api_status_works_when_utcp_is_down(client, real_engine):
    utcp, _ = _utcp_registry(list_error=ServiceUnavailableError("down"))
    mcp = _mcp_registry()
    app.dependency_overrides[get_mcp_registry] = lambda: mcp
    app.dependency_overrides[get_utcp_registry] = lambda: utcp
    response = client.get("/api/v1/agents/status", headers=_auth_headers(client))
    assert response.status_code == 200
    names = [t["name"] for t in response.json()["tools"]]
    assert names == BUILTIN + [MCP_NAME]


def test_api_run_with_utcp_tool(client, real_engine, monkeypatch):
    utcp, fake = _utcp_registry()
    mcp = _mcp_registry()
    app.dependency_overrides[get_mcp_registry] = lambda: mcp
    app.dependency_overrides[get_utcp_registry] = lambda: utcp
    provider = ScriptedProvider([TOOL_UTCP, FINAL])
    monkeypatch.setattr(agents_route, "get_provider", lambda name=None: provider)
    response = client.post(
        "/api/v1/agents/run",
        json={"question": "Make a slug for: Hello OmniGen World", "tools": [UTCP_NAME]},
        headers=_auth_headers(client),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["steps"][0]["tool"] == UTCP_NAME
    assert body["steps"][0]["output"] == '{"slug": "hello-omnigen-world"}'
    assert fake.calls == [("omnigen", "slugify", {"text": "Hello OmniGen World"})]