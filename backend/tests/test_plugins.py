import asyncio
import json
import shutil
from pathlib import Path

import pytest

from src.agents.graph import AgentEngine
from src.core.config import get_settings
from src.core.exceptions import BadRequestError, ConflictError
from src.db import session as db_session
from src.mcp_tools.registry import attach_mcp_tools
from src.models.user import User
from src.plugins import runtime, service
from src.plugins.manifest import PluginManifest, incompatibility
from src.plugins.registry import PluginRegistry
from src.security import tool_guard, tool_policy

URL = "/api/v1/plugins"
SAMPLE = Path(__file__).resolve().parents[1] / "plugins" / "textextras"


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    shutil.copytree(SAMPLE, tmp_path / "textextras", ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(get_settings(), "plugins_dir", str(tmp_path))
    runtime.call_limiter.reset()
    yield tmp_path
    tool_policy.set_trusted_plugin_tools(())


def _headers(client, email, admin=False) -> dict:
    password = "StrongPass123"
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Plugin Tester", "password": password},
    )
    if admin:
        with db_session.SessionLocal() as db:
            db.query(User).filter(User.email == email).update({"role": "admin"})
            db.commit()
    token = client.post(
        "/api/v1/auth/login", data={"username": email, "password": password}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _manifest(**changes) -> dict:
    data = json.loads((SAMPLE / "plugin.json").read_text())
    data.update(changes)
    return data


def _utcp(**changes) -> dict:
    data = {
        "id": "webtools",
        "name": "Web Tools",
        "version": "1.0.0",
        "type": "utcp_http",
        "manual_url": "http://127.0.0.1:8000/api/v1/utcp/manual",
        "permissions": ["network"],
        "tools": [
            {
                "name": "slugify",
                "description": "Make a slug.",
                "input_schema": {"properties": {"text": {"type": "string"}}, "required": ["text"]},
            }
        ],
    }
    data.update(changes)
    return data


def _ready(permissions=("compute",)) -> None:
    service.register(1, "textextras", None)
    service.install(1, "textextras", "1.0.0", list(permissions))
    service.set_enabled(1, "textextras", True)


# ---------- manifest and compatibility ----------

@pytest.mark.parametrize(
    "changes",
    [
        {"id": "text_extras"},
        {"permissions": ["root"]},
        {"permissions": []},
        {"unknown_key": 1},
        {"manual_url": "http://127.0.0.1/x"},
        {"config": {"max_words": {"type": "integer", "default": "five"}}},
    ],
)
def test_bad_manifests(changes):
    with pytest.raises(BadRequestError):
        service.parse_manifest(_manifest(**changes))


def test_utcp_must_declare_network():
    with pytest.raises(BadRequestError):
        service.parse_manifest(_utcp(permissions=["compute"]))


def test_compatibility():
    manifest = PluginManifest.model_validate(
        _manifest(omnigen={"min_version": "0.2.0", "max_version": "0.9.0"})
    )
    assert "newer" in incompatibility(manifest, "0.1.0")
    assert incompatibility(manifest, "0.2.0") is None
    assert "up to" in incompatibility(manifest, "1.0.0")


def test_upload_cannot_bring_code(client):
    with pytest.raises(BadRequestError, match="cannot be uploaded"):
        service.register(1, None, _manifest())


def test_utcp_host_allowlist(client):
    with pytest.raises(BadRequestError, match="not allowed"):
        service.register(1, None, _utcp(manual_url="https://example.com/manual"))
    assert service.register(1, None, _utcp()) == "webtools"


@pytest.mark.parametrize("folder", ["..", ".", "a/b", "/etc"])
def test_folder_cannot_leave_the_plugins_folder(client, folder):
    with pytest.raises(BadRequestError):
        service.register(1, folder, None)


# ---------- lifecycle ----------

def test_install_needs_the_exact_permissions(client):
    service.register(1, "textextras", None)
    with pytest.raises(BadRequestError, match="compute"):
        service.install(1, "textextras", "1.0.0", ["compute", "network"])
    with pytest.raises(BadRequestError):
        service.install(1, "textextras", "1.0.0", ["network"])


def test_changed_files_switch_the_plugin_off(client, clean):
    _ready()
    (clean / "textextras" / "server.py").write_text("# changed\n")

    with pytest.raises(ConflictError, match="changed"):
        service.enabled_plugin("textextras")
    assert service.enabled_ids() == []
    with pytest.raises(BadRequestError, match="changed"):
        service.set_enabled(1, "textextras", True)


def test_registering_changed_code_needs_new_consent(client, clean):
    _ready()
    (clean / "textextras" / "server.py").write_text("# changed\n")
    service.register(1, "textextras", None)

    assert service.catalogue(True)[0]["installed_version"] is None


def test_upgrade_and_rollback(client, clean):
    _ready()
    service.configure(1, "textextras", {"max_words": 2})
    shutil.copytree(clean / "textextras", clean / "textextras2")
    (clean / "textextras2" / "plugin.json").write_text(json.dumps(_manifest(version="1.1.0")))
    service.register(1, "textextras2", None)

    service.install(1, "textextras", "1.1.0", ["compute"])
    item = service.catalogue(True)[0]
    assert (item["installed_version"], item["enabled"]) == ("1.1.0", False)
    assert item["config"] == {"max_words": 2}

    service.install(1, "textextras", "1.0.0", ["compute"])
    assert service.catalogue(True)[0]["installed_version"] == "1.0.0"


def test_config_is_validated(client):
    _ready()
    for values in ({"max_words": "3"}, {"max_words": True}, {"other": 1}):
        with pytest.raises(BadRequestError):
            service.configure(1, "textextras", values)


# ---------- execution (starts the real sample server) ----------

def test_real_plugin_process_and_config(client):
    _ready()
    service.configure(1, "textextras", {"max_words": 2})

    out = asyncio.run(runtime.run_tool(1, "textextras", "shorten", {"text": "one two three"}))

    assert out == "one two ..."
    calls = [a for a in service.activity() if a["action"] == "plugin_call"]
    assert "status=ok" in calls[0]["detail"]
    assert "three" not in calls[0]["detail"]


@pytest.mark.parametrize(
    "arguments", [{}, {"text": 5}, {"text": "a", "max_words": 99}]
)
def test_arguments_are_checked_before_anything_runs(client, monkeypatch, arguments):
    _ready()
    monkeypatch.setattr(runtime, "build_client", lambda *a: pytest.fail("must not run"))
    with pytest.raises(BadRequestError):
        asyncio.run(runtime.run_tool(1, "textextras", "shorten", arguments))


def test_disabled_plugin_and_parallel_limit(client, monkeypatch):
    _ready()
    monkeypatch.setattr(runtime, "_running", runtime.MAX_PARALLEL_PLUGIN_CALLS)
    with pytest.raises(ConflictError, match="running"):
        asyncio.run(runtime.run_tool(1, "textextras", "reverse_words", {"text": "a b"}))
    service.set_enabled(1, "textextras", False)
    with pytest.raises(ConflictError, match="not active"):
        asyncio.run(runtime.run_tool(1, "textextras", "reverse_words", {"text": "a b"}))


# ---------- agent integration and approval ----------

def test_plugin_tools_join_and_leave_the_agent(client):
    _ready()
    engine = AgentEngine()
    before = list(engine.tools)

    asyncio.run(attach_mcp_tools(engine, PluginRegistry()))
    assert "plugin_textextras_shorten" in engine.tools
    assert list(engine.tools)[: len(before)] == before

    service.set_enabled(1, "textextras", False)
    asyncio.run(attach_mcp_tools(engine, PluginRegistry()))
    assert list(engine.tools) == before


@pytest.mark.parametrize("mode", ["off", "flag", "block"])
def test_approval_in_every_mode(monkeypatch, mode):
    monkeypatch.setattr(get_settings(), "security_mode", mode)
    monkeypatch.setattr(get_settings(), "security_approval_timeout_seconds", 0.05)
    tool_guard.reset_approval_store()
    tool_policy.set_trusted_plugin_tools({"plugin_safe_tool"})

    assert asyncio.run(tool_guard.authorize_tool(1, "plugin_safe_tool", "x")) is None
    refusal = asyncio.run(tool_guard.authorize_tool(1, "plugin_web_tool", "x"))
    assert "did not approve" in refusal
    tool_guard.reset_approval_store()


# ---------- UTCP manual content ----------

@pytest.mark.parametrize(
    "template_type,url,ok",
    [
        ("http", "http://127.0.0.1:8000/x", True),
        ("http", "https://evil.example/x", False),
        ("cli", "http://127.0.0.1:8000/x", False),
    ],
)
def test_every_tool_in_a_manual_is_checked(monkeypatch, template_type, url, ok):
    class Template:
        call_template_type = template_type
        auth = None

    Template.url = url

    class Fake:
        closed = False

        async def search_tools(self, name, limit):
            return [type("T", (), {"tool_call_template": Template()})()]

        async def close(self):
            self.closed = True

    fake = Fake()
    spec = runtime.ManualSpec("a", url, frozenset())

    async def opened(self, spec):
        return fake

    monkeypatch.setattr(runtime.UtcpToolClient, "_open", opened)
    client = runtime.CheckedUtcpClient({})
    if ok:
        assert asyncio.run(client._open(spec)) is fake
    else:
        with pytest.raises(BadRequestError):
            asyncio.run(client._open(spec))
        assert fake.closed


# ---------- API ----------

def test_needs_login_and_admin(client):
    assert client.get(URL).status_code == 401
    user = _headers(client, "plain@example.com")
    assert client.get(f"{URL}/discover", headers=user).status_code == 403
    assert client.get(f"{URL}/activity", headers=user).status_code == 403
    response = client.post(f"{URL}/register", headers=user, json={"folder": "textextras"})
    assert response.status_code == 403


def test_api_flow(client):
    admin = _headers(client, "boss@example.com", admin=True)
    user = _headers(client, "plain@example.com")

    assert client.get(f"{URL}/discover", headers=admin).json()[0]["folder"] == "textextras"
    client.post(f"{URL}/register", headers=admin, json={"folder": "textextras"})
    client.post(
        f"{URL}/textextras/install", headers=admin,
        json={"version": "1.0.0", "permissions": ["compute"]},
    )
    assert client.get(URL, headers=user).json()["plugins"] == []
    client.post(f"{URL}/textextras/enable", headers=admin)
    assert client.get(URL, headers=user).json()["plugins"][0]["config"] == {}

    result = client.post(
        f"{URL}/textextras/test", headers=admin,
        json={"tool": "reverse_words", "arguments": {"text": "a b c"}},
    )
    assert result.json()["output"] == "c b a"
    agents = client.get("/api/v1/agents/status", headers=user).json()
    assert "plugin_textextras_reverse_words" in [t["name"] for t in agents["tools"]]

    client.delete(f"{URL}/textextras", headers=admin)
    assert client.get(URL, headers=admin).json()["plugins"] == []