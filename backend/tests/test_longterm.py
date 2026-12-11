import re
import zlib

import numpy as np
import pytest

from src.api.routes import ws as ws_routes
from src.core.config import get_settings
from src.core.exceptions import ServiceUnavailableError
from src.core.security import create_access_token
from src.llm import registry
from src.llm.base import LLMProvider
from src.main import app
from src.rag.embedder import Embedder, get_embedder


class FakeEmbedder(Embedder):
    """Bag-of-words hashing: similar words give similar vectors, no model needed."""

    DIM = 512

    def _vec(self, text: str) -> np.ndarray:
        vector = np.zeros(self.DIM, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[zlib.crc32(word.encode()) % self.DIM] += 1.0
        return vector

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts])

    async def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class DownEmbedder(Embedder):
    """Pretends Ollama is not running."""

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        raise ServiceUnavailableError("Ollama is not running")

    async def embed_query(self, text: str) -> np.ndarray:
        raise ServiceUnavailableError("Ollama is not running")


class CountingProvider(LLMProvider):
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


@pytest.fixture()
def mem_client(client, monkeypatch):
    """Client with a fake embedder (REST and WebSocket) and a low recall threshold."""
    monkeypatch.setattr(get_settings(), "mem_min_score", 0.1)
    app.dependency_overrides[get_embedder] = lambda: FakeEmbedder()
    monkeypatch.setattr(ws_routes, "get_embedder", lambda: FakeEmbedder())
    return client


def _auth_headers(client, email: str = "mem7b@example.com") -> dict:
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Mem Tester", "password": "StrongPass123"},
    )
    response = client.post(
        "/api/v1/auth/login", data={"username": email, "password": "StrongPass123"}
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _add(client, headers, content: str, kind: str = "fact"):
    return client.post(
        "/api/v1/memories",
        json={"content": content, "kind": kind},
        headers=headers,
    )


def _ws_url(user: str = "1") -> str:
    return f"/api/v1/ws?token={create_access_token(user, 'user')}"


def _ask(ws, text: str, request_id: str, memory: bool = False) -> list:
    frame = {
        "type": "chat",
        "id": request_id,
        "messages": [{"role": "user", "content": text}],
    }
    if memory:
        frame["memory"] = True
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


# ---------- REST ----------

def test_memories_require_token(mem_client):
    assert mem_client.get("/api/v1/memories").status_code == 401
    assert mem_client.post("/api/v1/memories", json={"content": "x"}).status_code == 401
    assert mem_client.get("/api/v1/memories/search?q=x").status_code == 401


def test_create_list_delete_memory(mem_client):
    headers = _auth_headers(mem_client)
    created = _add(mem_client, headers, "I like filter coffee")
    assert created.status_code == 201
    body = created.json()
    assert body["content"] == "I like filter coffee"
    assert body["kind"] == "fact"
    assert "embedding" not in body

    listing = mem_client.get("/api/v1/memories", headers=headers).json()
    assert [m["content"] for m in listing] == ["I like filter coffee"]

    url = f"/api/v1/memories/{body['id']}"
    assert mem_client.delete(url, headers=headers).status_code == 204
    assert mem_client.get("/api/v1/memories", headers=headers).json() == []
    assert mem_client.delete(url, headers=headers).status_code == 404


def test_memory_limit_per_user(mem_client, monkeypatch):
    monkeypatch.setattr(get_settings(), "mem_max_per_user", 2)
    headers = _auth_headers(mem_client)
    assert _add(mem_client, headers, "first note").status_code == 201
    assert _add(mem_client, headers, "second note").status_code == 201
    third = _add(mem_client, headers, "third note")
    assert third.status_code == 400
    assert "limit" in third.json()["error"]["message"].lower()


def test_other_user_cannot_see_or_delete_memory(mem_client):
    owner = _auth_headers(mem_client, "owner7b@example.com")
    memory_id = _add(mem_client, owner, "private note").json()["id"]

    other = _auth_headers(mem_client, "other7b@example.com")
    assert mem_client.get("/api/v1/memories", headers=other).json() == []
    response = mem_client.delete(f"/api/v1/memories/{memory_id}", headers=other)
    assert response.status_code == 404


def test_search_ranks_relevant_memory_first(mem_client):
    headers = _auth_headers(mem_client)
    _add(mem_client, headers, "I drink filter coffee every morning")
    _add(mem_client, headers, "The rover uses an L298N motor driver")

    results = mem_client.get("/api/v1/memories/search?q=coffee", headers=headers).json()
    assert results[0]["content"].startswith("I drink")
    assert results[0]["score"] > 0
    assert all("motor" not in r["content"] for r in results)


def test_search_applies_min_score(mem_client, monkeypatch):
    headers = _auth_headers(mem_client)
    _add(mem_client, headers, "I drink filter coffee every morning")
    monkeypatch.setattr(get_settings(), "mem_min_score", 0.99)
    results = mem_client.get("/api/v1/memories/search?q=coffee", headers=headers).json()
    assert results == []


def test_memory_validation(mem_client):
    headers = _auth_headers(mem_client)
    for payload in (
        {"content": ""},
        {"content": "x" * 1001},
        {"content": "ok", "kind": "weird"},
    ):
        response = mem_client.post("/api/v1/memories", json=payload, headers=headers)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "validation_error"


# ---------- WebSocket: MAG ----------

def test_ws_memory_injected_into_prompt(mem_client, monkeypatch):
    headers = _auth_headers(mem_client)  # first user gets id 1
    _add(mem_client, headers, "My favourite drink is filter coffee")
    provider = CountingProvider(["Coffee"])
    monkeypatch.setitem(registry._PROVIDERS, "ollama", provider)

    with mem_client.websocket_connect(_ws_url("1")) as ws:
        ws.receive_json()
        frames = _ask(ws, "What coffee do I like?", "g1", memory=True)

    assert frames[0]["type"] == "chat_start"
    assert frames[1]["type"] == "memory_used"
    assert frames[1]["memories"][0]["content"] == "My favourite drink is filter coffee"
    assert provider.last_messages[0].role == "system"
    assert "filter coffee" in provider.last_messages[0].content
    assert provider.last_messages[-1].content == "What coffee do I like?"


def test_ws_memory_off_does_not_inject(mem_client, monkeypatch):
    headers = _auth_headers(mem_client)
    _add(mem_client, headers, "My favourite drink is filter coffee")
    provider = CountingProvider(["Hi"])
    monkeypatch.setitem(registry._PROVIDERS, "ollama", provider)

    with mem_client.websocket_connect(_ws_url("1")) as ws:
        ws.receive_json()
        frames = _ask(ws, "What coffee do I like?", "g2", memory=False)

    assert all(f["type"] != "memory_used" for f in frames)
    assert provider.last_messages[0].role == "user"


def test_ws_chat_works_when_embedder_down(mem_client, monkeypatch):
    headers = _auth_headers(mem_client)
    _add(mem_client, headers, "My favourite drink is filter coffee")
    monkeypatch.setattr(ws_routes, "get_embedder", lambda: DownEmbedder())
    monkeypatch.setitem(registry._PROVIDERS, "ollama", CountingProvider(["Still", " works"]))

    with mem_client.websocket_connect(_ws_url("1")) as ws:
        ws.receive_json()
        frames = _ask(ws, "What coffee do I like?", "g3", memory=True)

    assert all(f["type"] != "memory_used" for f in frames)
    assert frames[-1]["type"] == "chat_end"
    assert "".join(f["token"] for f in frames if f["type"] == "chat_token") == "Still works"


def test_ws_memory_is_part_of_cache_key(mem_client, monkeypatch):
    headers = _auth_headers(mem_client)
    _add(mem_client, headers, "My favourite drink is filter coffee")
    provider = CountingProvider(["Hi"])
    monkeypatch.setitem(registry._PROVIDERS, "ollama", provider)

    with mem_client.websocket_connect(_ws_url("1")) as ws:
        ws.receive_json()
        plain = _ask(ws, "What coffee do I like?", "k1", memory=False)
        with_memory = _ask(ws, "What coffee do I like?", "k2", memory=True)
        again = _ask(ws, "What coffee do I like?", "k3", memory=True)

    assert "cached" not in plain[0]
    assert "cached" not in with_memory[0]  # different prompt, so no stale cache hit
    assert again[0]["cached"] is True
    assert provider.calls == 2