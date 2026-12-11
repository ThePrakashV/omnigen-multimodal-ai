import asyncio

import pytest

from src.cache import cag
from src.core.config import get_settings
from src.core.exceptions import BadRequestError, ServiceUnavailableError
from src.core.security import create_access_token
from src.llm import registry
from src.llm.base import LLMProvider
from src.memory import short_term
from src.schemas.chat import ChatMessage


class CountingProvider(LLMProvider):
    """Fake LLM: counts calls and remembers the messages it received."""

    name = "ollama"

    def __init__(self, tokens):
        self.tokens = tokens
        self.calls = 0
        self.last_messages = None

    def is_configured(self) -> bool:
        return True

    async def stream(self, messages, model=None):
        self.calls += 1
        self.last_messages = list(messages)
        for token in self.tokens:
            yield token


def _ws_url(user: str = "1") -> str:
    return f"/api/v1/ws?token={create_access_token(user, 'user')}"


def _auth_headers(client, email: str = "mem@example.com") -> dict:
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Mem Tester", "password": "StrongPass123"},
    )
    response = client.post(
        "/api/v1/auth/login", data={"username": email, "password": "StrongPass123"}
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _ask(ws, text: str, request_id: str, conversation_id: str | None = None) -> list:
    """Send one chat frame, collect frames until the chat ends."""
    frame = {
        "type": "chat",
        "id": request_id,
        "messages": [{"role": "user", "content": text}],
    }
    if conversation_id:
        frame["conversation_id"] = conversation_id
    ws.send_json(frame)

    frames = []
    while True:
        item = ws.receive_json()
        frames.append(item)
        if item["type"] in ("chat_end", "chat_error"):
            break

    # ping/pong makes sure the server finished the chat task before the next message
    ws.send_json({"type": "ping"})
    assert ws.receive_json() == {"type": "pong"}
    return frames


def _answer(frames: list) -> str:
    return "".join(f["token"] for f in frames if f["type"] == "chat_token")


# ---------- pure functions ----------

def test_cag_key_depends_on_user_and_messages():
    first = [ChatMessage(role="user", content="hi")]
    second = [ChatMessage(role="user", content="hello")]
    base = cag.make_key("1", "ollama", None, first)

    assert base == cag.make_key("1", "ollama", None, first)
    assert base != cag.make_key("2", "ollama", None, first)
    assert base != cag.make_key("1", "ollama", None, second)
    assert base != cag.make_key("1", "openai", None, first)
    assert base != cag.make_key("1", "ollama", "other-model", first)


def test_split_tokens_roundtrip():
    for text in ("Hello  world\nnext line ", "  starts with spaces", "single", ""):
        assert "".join(cag.split_tokens(text)) == text


def test_conversation_id_validation():
    assert short_term.validate_conversation_id("abc-123_X") == "abc-123_X"
    for bad in ("", "a b", "../x", "x" * 65, "a:b"):
        with pytest.raises(BadRequestError):
            short_term.validate_conversation_id(bad)


# ---------- short-term memory ----------

def test_short_term_append_load_and_trim(monkeypatch, fake_redis):
    monkeypatch.setattr(get_settings(), "stm_max_messages", 4)

    async def scenario():
        for i in range(3):
            await short_term.append_messages(
                "1",
                "conv",
                [
                    ChatMessage(role="user", content=f"q{i}"),
                    ChatMessage(role="assistant", content=f"a{i}"),
                ],
            )
        return await short_term.load_messages("1", "conv")

    loaded = asyncio.run(scenario())
    assert [m.content for m in loaded] == ["q1", "a1", "q2", "a2"]
    assert list(fake_redis.ttl.values()) == [get_settings().stm_ttl_seconds]


def test_redis_down_is_handled_quietly(fake_redis):
    fake_redis.fail = True
    message = ChatMessage(role="user", content="x")

    assert asyncio.run(short_term.load_messages("1", "c")) == []
    assert asyncio.run(short_term.append_messages("1", "c", [message])) is False
    assert asyncio.run(cag.lookup("k")) is None
    assert asyncio.run(cag.store("k", "answer")) is False
    with pytest.raises(ServiceUnavailableError):
        asyncio.run(short_term.load_messages("1", "c", strict=True))


# ---------- WebSocket: memory and cache ----------

def test_ws_conversation_memory_used_on_next_message(client, monkeypatch):
    provider = CountingProvider(["Vanakkam"])
    monkeypatch.setitem(registry._PROVIDERS, "ollama", provider)

    with client.websocket_connect(_ws_url()) as ws:
        ws.receive_json()
        _ask(ws, "My name is Prakash", "a1", "conv-1")
        provider.tokens = ["Prakash"]
        _ask(ws, "What is my name?", "a2", "conv-1")

    contents = [m.content for m in provider.last_messages]
    assert contents == ["My name is Prakash", "Vanakkam", "What is my name?"]


def test_ws_repeat_question_served_from_cache(client, monkeypatch):
    provider = CountingProvider(["Hello", " world"])
    monkeypatch.setitem(registry._PROVIDERS, "ollama", provider)

    with client.websocket_connect(_ws_url()) as ws:
        ws.receive_json()
        first = _ask(ws, "Say hello", "c1")
        provider.tokens = ["DIFFERENT"]
        second = _ask(ws, "Say hello", "c2")

    assert provider.calls == 1  # second answer never reached the LLM
    assert "cached" not in first[0]
    assert second[0]["cached"] is True
    assert _answer(second) == "Hello world"


def test_ws_chat_works_when_redis_down(client, monkeypatch, fake_redis):
    fake_redis.fail = True
    monkeypatch.setitem(registry._PROVIDERS, "ollama", CountingProvider(["Still", " works"]))

    with client.websocket_connect(_ws_url()) as ws:
        ws.receive_json()
        frames = _ask(ws, "Redis is down", "d1", "conv-down")

    assert [f["type"] for f in frames][0] == "chat_start"
    assert frames[-1]["type"] == "chat_end"
    assert _answer(frames) == "Still works"


# ---------- REST: conversations ----------

def test_conversation_rest_get_and_delete(client, monkeypatch):
    monkeypatch.setitem(registry._PROVIDERS, "ollama", CountingProvider(["Vanakkam"]))
    headers = _auth_headers(client)  # first user in a fresh DB gets id 1

    with client.websocket_connect(_ws_url("1")) as ws:
        ws.receive_json()
        _ask(ws, "hi there", "m1", "conv-1")

    response = client.get("/api/v1/conversations/conv-1/messages", headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["conversation_id"] == "conv-1"
    assert [(m["role"], m["content"]) for m in body["messages"]] == [
        ("user", "hi there"),
        ("assistant", "Vanakkam"),
    ]

    assert client.delete("/api/v1/conversations/conv-1", headers=headers).status_code == 204
    after = client.get("/api/v1/conversations/conv-1/messages", headers=headers)
    assert after.json()["messages"] == []


def test_conversation_rest_requires_token_and_valid_id(client):
    assert client.get("/api/v1/conversations/conv-1/messages").status_code == 401
    headers = _auth_headers(client)
    response = client.get("/api/v1/conversations/bad!id/messages", headers=headers)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def test_conversation_isolated_per_user(client):
    headers = _auth_headers(client)  # user id 1
    asyncio.run(
        short_term.append_messages(
            "2", "secret", [ChatMessage(role="user", content="private")]
        )
    )
    body = client.get("/api/v1/conversations/secret/messages", headers=headers).json()
    assert body["messages"] == []


# ---------- health and stats ----------

def test_health_redis(client, fake_redis):
    ok = client.get("/api/v1/health/redis")
    assert ok.status_code == 200
    assert ok.json() == {"status": "ok", "redis": "connected"}

    fake_redis.fail = True
    down = client.get("/api/v1/health/redis")
    assert down.status_code == 503
    assert down.json()["error"]["code"] == "service_unavailable"


def test_cache_stats_admin_only(client):
    normal = _auth_headers(client, "user@example.com")
    assert client.get("/api/v1/cache/stats", headers=normal).status_code == 403

    admin = _auth_headers(client, get_settings().admin_email)
    asyncio.run(cag.lookup("some-key"))  # one miss
    response = client.get("/api/v1/cache/stats", headers=admin)
    assert response.status_code == 200
    body = response.json()
    assert body["misses"] == 1
    assert body["hits"] == 0
    assert body["hit_rate"] == 0.0