import asyncio

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.core.config import get_settings
from src.core.security import create_access_token
from src.main import app
from src.realtime.manager import ConnectionManager, manager


@pytest.fixture()
def ws_client(monkeypatch):
    """TestClient with a long heartbeat (no surprise pings) and a clean manager."""
    settings = get_settings()
    monkeypatch.setattr(settings, "ws_heartbeat_interval_seconds", 30.0)
    manager._connections.clear()
    yield TestClient(app)
    manager._connections.clear()


def _url(email: str = "ws_user@example.com", role: str = "user") -> str:
    return f"/api/v1/ws?token={create_access_token(email, role)}"


def test_connect_with_valid_token_gets_welcome(ws_client):
    with ws_client.websocket_connect(_url()) as ws:
        data = ws.receive_json()
        assert data["type"] == "connected"
        assert data["user"] == "ws_user@example.com"
        assert data["role"] == "user"


def test_connect_without_token_rejected(ws_client):
    with pytest.raises(WebSocketDisconnect) as exc:
        with ws_client.websocket_connect("/api/v1/ws"):
            pass
    assert exc.value.code == 1008


def test_connect_with_invalid_token_rejected(ws_client):
    with pytest.raises(WebSocketDisconnect) as exc:
        with ws_client.websocket_connect("/api/v1/ws?token=not-a-real-token"):
            pass
    assert exc.value.code == 1008


def test_ping_gets_pong(ws_client):
    with ws_client.websocket_connect(_url()) as ws:
        ws.receive_json()
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}


def test_echo_message(ws_client):
    with ws_client.websocket_connect(_url()) as ws:
        ws.receive_json()
        ws.send_json({"type": "echo", "data": "vanakkam"})
        assert ws.receive_json() == {"type": "echo", "data": "vanakkam"}


def test_invalid_json_returns_error_and_connection_survives(ws_client):
    with ws_client.websocket_connect(_url()) as ws:
        ws.receive_json()
        ws.send_text("this is not json")
        assert ws.receive_json()["code"] == "invalid_json"
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}


def test_unknown_type_returns_error(ws_client):
    with ws_client.websocket_connect(_url()) as ws:
        ws.receive_json()
        ws.send_json({"type": "dance"})
        assert ws.receive_json()["code"] == "unknown_type"


def test_binary_message_returns_error(ws_client):
    with ws_client.websocket_connect(_url()) as ws:
        ws.receive_json()
        ws.send_bytes(b"\x00\x01")
        assert ws.receive_json()["code"] == "unsupported_frame"


def test_server_sends_ping_and_pong_keeps_connection_alive(ws_client, monkeypatch):
    monkeypatch.setattr(get_settings(), "ws_heartbeat_interval_seconds", 0.2)
    with ws_client.websocket_connect(_url()) as ws:
        assert ws.receive_json()["type"] == "connected"
        assert ws.receive_json() == {"type": "ping"}
        ws.send_json({"type": "pong"})
        assert ws.receive_json() == {"type": "ping"}


def test_missing_pong_closes_connection(ws_client, monkeypatch):
    monkeypatch.setattr(get_settings(), "ws_heartbeat_interval_seconds", 0.2)
    with ws_client.websocket_connect(_url()) as ws:
        ws.receive_json()
        assert ws.receive_json() == {"type": "ping"}
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 4000


def test_oldest_connection_replaced_when_limit_reached(ws_client, monkeypatch):
    monkeypatch.setattr(get_settings(), "ws_max_connections_per_user", 2)
    url = _url()
    with ws_client.websocket_connect(url) as ws1:
        ws1.receive_json()
        with ws_client.websocket_connect(url) as ws2:
            ws2.receive_json()
            with ws_client.websocket_connect(url) as ws3:
                ws3.receive_json()
                with pytest.raises(WebSocketDisconnect) as exc:
                    ws1.receive_json()
                assert exc.value.code == 4001
                assert manager.active_count == 2


def test_oversized_message_closes_connection(ws_client, monkeypatch):
    monkeypatch.setattr(get_settings(), "ws_max_message_bytes", 50)
    with ws_client.websocket_connect(_url()) as ws:
        ws.receive_json()
        ws.send_text("x" * 100)
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 1009


def test_disconnect_cleans_up_manager(ws_client):
    with ws_client.websocket_connect(_url()) as ws:
        ws.receive_json()
        assert manager.active_count == 1
    assert manager.active_count == 0


class FakeSocket:
    """Minimal stand-in for a WebSocket, used to unit-test the manager."""

    def __init__(self, fail: bool = False) -> None:
        self.sent: list[dict] = []
        self.closed = None
        self.fail = fail

    async def accept(self) -> None:
        pass

    async def send_json(self, data: dict) -> None:
        if self.fail:
            raise RuntimeError("socket closed")
        self.sent.append(data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = (code, reason)


def test_manager_send_to_user_and_broadcast():
    async def scenario():
        m = ConnectionManager()
        a, b, c = FakeSocket(), FakeSocket(), FakeSocket()
        await m.connect(a, "alice")
        await m.connect(b, "alice")
        await m.connect(c, "bob")

        assert await m.send_to_user("alice", {"x": 1}) == 2
        assert c.sent == []
        assert await m.broadcast({"y": 2}) == 3
        assert c.sent == [{"y": 2}]

        m.disconnect(a, "alice")
        m.disconnect(a, "alice")  # calling twice is safe
        assert m.active_count == 2

    asyncio.run(scenario())


def test_manager_drops_dead_socket_on_broadcast():
    async def scenario():
        m = ConnectionManager()
        alive, dead = FakeSocket(), FakeSocket(fail=True)
        await m.connect(alive, "alice")
        await m.connect(dead, "carol")

        assert await m.broadcast({"hello": "all"}) == 1
        assert m.connected_users == ["alice"]
        assert m.active_count == 1

    asyncio.run(scenario())