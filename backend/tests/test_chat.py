import asyncio
import json

import httpx
import pytest

from src.core.config import get_settings
from src.core.exceptions import BadRequestError, ServiceUnavailableError
from src.core.security import create_access_token
from src.llm import registry
from src.llm.base import LLMProvider
from src.llm.ollama_provider import OllamaProvider
from src.schemas.chat import ChatMessage

USER_MESSAGE = [ChatMessage(role="user", content="hi")]


class FakeProvider(LLMProvider):
    """Stands in for Ollama so tests never need a real model."""

    name = "ollama"

    def __init__(self, tokens=None, error=None):
        self.tokens = tokens or []
        self.error = error

    def is_configured(self) -> bool:
        return True

    async def stream(self, messages, model=None):
        if self.error:
            raise self.error
        for token in self.tokens:
            yield token


def _ws_url() -> str:
    return f"/api/v1/ws?token={create_access_token('1', 'user')}"


def _chat_frame(**extra) -> dict:
    frame = {"type": "chat", "id": "t1", "messages": [{"role": "user", "content": "hi"}]}
    frame.update(extra)
    return frame


def _auth_headers(client) -> dict:
    client.post(
        "/api/v1/auth/register",
        json={
            "email": "chat@example.com",
            "full_name": "Chat Tester",
            "password": "StrongPass123",
        },
    )
    response = client.post(
        "/api/v1/auth/login",
        data={"username": "chat@example.com", "password": "StrongPass123"},
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _ndjson(*tokens: str) -> bytes:
    lines = [
        json.dumps({"message": {"role": "assistant", "content": t}, "done": False})
        for t in tokens
    ]
    lines.append(json.dumps({"done": True}))
    return ("\n".join(lines) + "\n").encode()


async def _collect(provider, messages):
    return [token async for token in provider.stream(messages)]


# ---------- WebSocket chat ----------

def test_ws_chat_streams_tokens(client, monkeypatch):
    monkeypatch.setitem(registry._PROVIDERS, "ollama", FakeProvider(["Vanakkam", " Prakash"]))
    with client.websocket_connect(_ws_url()) as ws:
        assert ws.receive_json()["type"] == "connected"
        ws.send_json(_chat_frame())
        start = ws.receive_json()
        assert start == {"type": "chat_start", "id": "t1", "provider": "ollama"}
        assert ws.receive_json() == {"type": "chat_token", "id": "t1", "token": "Vanakkam"}
        assert ws.receive_json() == {"type": "chat_token", "id": "t1", "token": " Prakash"}
        assert ws.receive_json() == {"type": "chat_end", "id": "t1"}


def test_ws_chat_unknown_provider_returns_chat_error(client):
    with client.websocket_connect(_ws_url()) as ws:
        ws.receive_json()
        ws.send_json(_chat_frame(provider="nope"))
        frame = ws.receive_json()
        assert frame["type"] == "chat_error"
        assert frame["code"] == "bad_request"


def test_ws_chat_provider_down_and_connection_survives(client, monkeypatch):
    down = FakeProvider(error=ServiceUnavailableError("Ollama is not running"))
    monkeypatch.setitem(registry._PROVIDERS, "ollama", down)
    with client.websocket_connect(_ws_url()) as ws:
        ws.receive_json()
        ws.send_json(_chat_frame())
        assert ws.receive_json()["type"] == "chat_start"
        error = ws.receive_json()
        assert error["type"] == "chat_error"
        assert error["code"] == "service_unavailable"
        # the socket must still work after a failed chat
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}


def test_ws_chat_invalid_request(client):
    with client.websocket_connect(_ws_url()) as ws:
        ws.receive_json()
        ws.send_json({"type": "chat", "id": "t2", "messages": []})
        frame = ws.receive_json()
        assert frame["type"] == "chat_error"
        assert frame["code"] == "invalid_request"
        assert frame["id"] == "t2"


# ---------- REST chat ----------

def test_providers_requires_token(client):
    assert client.get("/api/v1/chat/providers").status_code == 401


def test_providers_lists_ollama(client):
    response = client.get("/api/v1/chat/providers", headers=_auth_headers(client))
    assert response.status_code == 200
    names = [p["name"] for p in response.json()["providers"]]
    assert "ollama" in names


def test_complete_returns_full_text(client, monkeypatch):
    monkeypatch.setitem(registry._PROVIDERS, "ollama", FakeProvider(["Hello", " world"]))
    response = client.post(
        "/api/v1/chat/complete",
        json={"messages": [{"role": "user", "content": "hi"}]},
        headers=_auth_headers(client),
    )
    assert response.status_code == 200
    assert response.json() == {"provider": "ollama", "content": "Hello world"}


# ---------- Registry ----------

def test_registry_unknown_provider_raises_bad_request():
    with pytest.raises(BadRequestError):
        registry.get_provider("does-not-exist")


# ---------- Ollama provider (fake HTTP, no real Ollama) ----------

def test_ollama_streams_tokens():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_ndjson("Hi", " there"))

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    assert asyncio.run(_collect(provider, USER_MESSAGE)) == ["Hi", " there"]


def test_ollama_not_running_raises_service_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    with pytest.raises(ServiceUnavailableError) as exc_info:
        asyncio.run(_collect(provider, USER_MESSAGE))
    assert "not running" in exc_info.value.message


def test_ollama_falls_back_when_primary_model_missing():
    settings = get_settings()
    tried: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        tried.append(model)
        if model == settings.ollama_model:
            return httpx.Response(404, json={"error": "model not found"})
        return httpx.Response(200, content=_ndjson("ok"))

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    assert asyncio.run(_collect(provider, USER_MESSAGE)) == ["ok"]
    assert tried == [settings.ollama_model, settings.ollama_fallback_model]