from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.core.security import create_access_token
from src.main import app
from src.realtime.manager import CLOSE_AUTH_FAILED
from src.security import ws_auth
from src.speech.transcriber import get_transcriber


def use_block_mode(monkeypatch, active: bool) -> None:
    settings = SimpleNamespace(security_mode="block", security_max_total_chars=32_000)
    monkeypatch.setattr(ws_auth, "get_settings", lambda: settings)
    monkeypatch.setattr(ws_auth, "_default_lookup", lambda: (lambda user_id: active))


def url(path: str, user_id: str) -> str:
    return f"{path}?token={create_access_token(user_id, 'user')}"


def test_chat_socket_refuses_an_inactive_user_in_block_mode(monkeypatch):
    use_block_mode(monkeypatch, active=False)
    with pytest.raises(WebSocketDisconnect) as caught:
        with TestClient(app).websocket_connect(url("/api/v1/ws", "9201")):
            pass
    assert caught.value.code == CLOSE_AUTH_FAILED


def test_chat_socket_accepts_an_active_user_in_block_mode(monkeypatch):
    use_block_mode(monkeypatch, active=True)
    with TestClient(app).websocket_connect(url("/api/v1/ws", "9202")) as socket:
        assert socket.receive_json()["type"] == "connected"


def test_voice_socket_refuses_an_inactive_user_in_block_mode(monkeypatch):
    use_block_mode(monkeypatch, active=False)
    app.dependency_overrides[get_transcriber] = lambda: object()  # no Whisper model needed
    try:
        with pytest.raises(WebSocketDisconnect) as caught:
            with TestClient(app).websocket_connect(url("/api/v1/voice/ws", "9203")):
                pass
        assert caught.value.code == CLOSE_AUTH_FAILED
    finally:
        app.dependency_overrides.pop(get_transcriber, None)