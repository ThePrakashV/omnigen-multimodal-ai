import asyncio

import pytest

from src.agents.tools import ToolContext
from src.core.exceptions import BadRequestError, ServiceUnavailableError
from src.main import app
from src.mcp_tools import server as local_server
from src.mcp_tools.adapter import (
    agent_tool_name,
    build_arguments,
    describe,
    to_agent_tools,
)
from src.mcp_tools.client import (
    MAX_ARGUMENT_CHARS,
    McpClient,
    RemoteTool,
    ServerSpec,
    StdioMcpClient,
    get_mcp_client,
)

TEXT_SCHEMA = {"properties": {"text": {"type": "string"}}, "required": ["text"]}
JSON_SCHEMA = {
    "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
    "required": ["a", "b"],
}
CTX = ToolContext(user_id=1, embedder=None)


# ---------- test doubles and helpers ----------

class FakeClient(McpClient):
    """Stands in for the MCP client, so no child process is started."""

    def __init__(self, remotes=None, list_error=None, call_error=None, output="3"):
        self.remotes = remotes if remotes is not None else [
            RemoteTool("word_count", "Count the words.", TEXT_SCHEMA)
        ]
        self.list_error = list_error
        self.call_error = call_error
        self.output = output
        self.calls = []

    def servers(self):
        return ["local"]

    async def list_tools(self, server):
        if self.list_error:
            raise self.list_error
        return self.remotes

    async def call_tool(self, server, tool, arguments):
        self.calls.append((server, tool, arguments))
        if self.call_error:
            raise self.call_error
        return self.output


def _auth_headers(client, email: str = "mcp@example.com") -> dict:
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Mcp Tester", "password": "StrongPass123"},
    )
    response = client.post(
        "/api/v1/auth/login", data={"username": email, "password": "StrongPass123"}
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


@pytest.fixture()
def mcp_client(client):
    fake = FakeClient()
    app.dependency_overrides[get_mcp_client] = lambda: fake
    return client, fake


# ---------- adapter: names and arguments ----------

def test_agent_tool_name():
    assert agent_tool_name("local", "word_count") == "mcp_local_word_count"
    assert agent_tool_name("my-server", "a.b") == "mcp_my_server_a_b"


def test_build_arguments_single_string():
    assert build_arguments(TEXT_SCHEMA, "  hello world ") == {"text": "hello world"}


def test_build_arguments_single_string_empty_is_400():
    with pytest.raises(BadRequestError):
        build_arguments(TEXT_SCHEMA, "   ")


def test_build_arguments_no_parameters():
    assert build_arguments({}, "anything") == {}
    assert build_arguments({"properties": {}}, "anything") == {}


def test_build_arguments_json_object():
    assert build_arguments(JSON_SCHEMA, '{"a": 1, "b": 2}') == {"a": 1, "b": 2}


def test_build_arguments_not_json_is_400():
    with pytest.raises(BadRequestError):
        build_arguments(JSON_SCHEMA, "1 and 2")


def test_build_arguments_json_not_object_is_400():
    with pytest.raises(BadRequestError):
        build_arguments(JSON_SCHEMA, "[1, 2]")


def test_build_arguments_unknown_key_is_400():
    with pytest.raises(BadRequestError):
        build_arguments(JSON_SCHEMA, '{"a": 1, "b": 2, "c": 3}')


def test_build_arguments_missing_key_is_400():
    with pytest.raises(BadRequestError):
        build_arguments(JSON_SCHEMA, '{"a": 1}')


def test_describe_hints():
    assert "plain text" in describe("local", RemoteTool("t", "Does t.", TEXT_SCHEMA))
    assert "JSON object" in describe("local", RemoteTool("t", "Does t.", JSON_SCHEMA))
    assert "ignored" in describe("local", RemoteTool("t", "Does t.", {}))
    long = describe("local", RemoteTool("t", "x" * 1000, TEXT_SCHEMA))
    assert len(long) <= 300


def test_to_agent_tools_runs_through_client():
    fake = FakeClient()
    tools = to_agent_tools(fake, "local", fake.remotes)
    assert list(tools) == ["mcp_local_word_count"]
    assert tools["mcp_local_word_count"].description.startswith("[MCP local]")
    output = asyncio.run(tools["mcp_local_word_count"].run(CTX, "one two three"))
    assert output == "3"
    assert fake.calls == [("local", "word_count", {"text": "one two three"})]


def test_to_agent_tools_bad_input_never_reaches_client():
    fake = FakeClient(remotes=[RemoteTool("add", "Add.", JSON_SCHEMA)])
    tools = to_agent_tools(fake, "local", fake.remotes)
    with pytest.raises(BadRequestError):
        asyncio.run(tools["mcp_local_add"].run(CTX, "not json"))
    assert fake.calls == []


# ---------- our own MCP server: the tool functions ----------

def test_server_word_count():
    assert local_server.word_count("one two  three") == "3"
    assert local_server.word_count("") == "0"


def test_server_text_stats():
    stats = local_server.text_stats("Hello world. Bye!")
    assert stats == "characters=17; words=3; lines=1; sentences=2"


def test_server_title_case():
    assert local_server.title_case("hello omnigen") == "Hello Omnigen"


def test_server_rejects_too_long_text():
    with pytest.raises(ValueError):
        local_server.word_count("x" * (local_server.MAX_TEXT_CHARS + 1))


# ---------- client: rules that need no child process ----------

def test_client_lists_servers():
    assert StdioMcpClient().servers() == ["local"]


def test_client_unknown_server_is_400():
    with pytest.raises(BadRequestError):
        asyncio.run(StdioMcpClient().call_tool("nope", "word_count", {}))
    with pytest.raises(BadRequestError):
        asyncio.run(StdioMcpClient().list_tools("nope"))


def test_client_blocks_tool_not_in_allowlist():
    with pytest.raises(BadRequestError) as info:
        asyncio.run(StdioMcpClient().call_tool("local", "delete_everything", {}))
    assert "not allowed" in info.value.message


def test_client_rejects_huge_arguments():
    huge = {"text": "x" * (MAX_ARGUMENT_CHARS + 1)}
    with pytest.raises(BadRequestError):
        asyncio.run(StdioMcpClient().call_tool("local", "word_count", huge))


# ---------- client: real child process (our own server) ----------

def test_real_stdio_list_tools():
    tools = asyncio.run(StdioMcpClient().list_tools("local"))
    assert {t.name for t in tools} == {"word_count", "text_stats", "title_case"}
    word_count = next(t for t in tools if t.name == "word_count")
    assert word_count.input_schema["properties"]["text"]["type"] == "string"


def test_real_stdio_call_tool():
    output = asyncio.run(
        StdioMcpClient().call_tool("local", "word_count", {"text": "one two three"})
    )
    assert output == "3"


def test_real_stdio_tool_error_is_400():
    with pytest.raises(BadRequestError):
        asyncio.run(StdioMcpClient().call_tool("local", "word_count", {"wrong": "x"}))


def test_real_missing_command_is_503():
    spec = ServerSpec(
        name="bad",
        command="this-command-does-not-exist-omnigen",
        args=(),
        allowed_tools=frozenset({"x"}),
    )
    with pytest.raises(ServiceUnavailableError):
        asyncio.run(StdioMcpClient({"bad": spec}).list_tools("bad"))


# ---------- endpoints ----------

def test_api_requires_login(client):
    assert client.get("/api/v1/mcp/status").status_code == 401
    body = {"tool": "word_count", "arguments": {"text": "a"}}
    assert client.post("/api/v1/mcp/call", json=body).status_code == 401


def test_api_status_lists_tools(mcp_client):
    client, _ = mcp_client
    response = client.get("/api/v1/mcp/status", headers=_auth_headers(client))
    assert response.status_code == 200
    body = response.json()
    server = body["servers"][0]
    assert server["name"] == "local"
    assert server["available"] is True
    assert server["tools"][0]["name"] == "word_count"
    assert server["tools"][0]["agent_name"] == "mcp_local_word_count"
    assert body["call_timeout_seconds"] == 30


def test_api_status_server_down_is_not_an_error(client):
    fake = FakeClient(list_error=ServiceUnavailableError("MCP server 'local' is not available"))
    app.dependency_overrides[get_mcp_client] = lambda: fake
    response = client.get("/api/v1/mcp/status", headers=_auth_headers(client))
    assert response.status_code == 200
    server = response.json()["servers"][0]
    assert server["available"] is False
    assert "not available" in server["error"]
    assert server["tools"] == []


def test_api_call_success(mcp_client):
    client, fake = mcp_client
    response = client.post(
        "/api/v1/mcp/call",
        json={"tool": "word_count", "arguments": {"text": "one two three"}},
        headers=_auth_headers(client),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["output"] == "3"
    assert body["server"] == "local"
    assert fake.calls == [("local", "word_count", {"text": "one two three"})]


def test_api_call_not_allowed_is_400(client):
    fake = FakeClient(call_error=BadRequestError("Tool 'x' is not allowed on MCP server 'local'"))
    app.dependency_overrides[get_mcp_client] = lambda: fake
    response = client.post(
        "/api/v1/mcp/call", json={"tool": "x"}, headers=_auth_headers(client)
    )
    assert response.status_code == 400


def test_api_call_server_down_is_503(client):
    fake = FakeClient(call_error=ServiceUnavailableError("MCP server 'local' is not available"))
    app.dependency_overrides[get_mcp_client] = lambda: fake
    response = client.post(
        "/api/v1/mcp/call", json={"tool": "word_count"}, headers=_auth_headers(client)
    )
    assert response.status_code == 503


def test_api_call_validation_is_422(mcp_client):
    client, _ = mcp_client
    headers = _auth_headers(client)
    for payload in ({"tool": ""}, {"arguments": {}}, {"tool": "x" * 101}):
        response = client.post("/api/v1/mcp/call", json=payload, headers=headers)
        assert response.status_code == 422