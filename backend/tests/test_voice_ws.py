import time

import numpy as np
import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.api.router import api_router
from src.api.routes import voice_ws
from src.core.exceptions import ConflictError, ServiceUnavailableError
from src.speech.transcriber import Segment, Transcriber, Transcription, get_transcriber
from src.voice.vad import FRAME_BYTES, FRAME_SAMPLES, VadScorer

LOUD = np.full(FRAME_SAMPLES, 16384, dtype="<i2").tobytes()
QUIET = bytes(FRAME_BYTES)
SENTENCE = LOUD * 20 + QUIET * 25
URL = "/voice/ws?token=t"


class FakeVad(VadScorer):
    def score(self, frame):
        return 1.0 if float(np.max(np.abs(frame))) > 0.1 else 0.0

    def reset(self):
        pass


class FakeTranscriber(Transcriber):
    """The wake check gets an initial_prompt, the command does not."""

    def __init__(self):
        self.wake_text = "Hey OmniGen."
        self.command_text = "open the notes"
        self.error = None
        self.prompts = []

    def transcribe(self, data, language, initial_prompt=None):
        self.prompts.append(initial_prompt)
        if self.error is not None:
            raise self.error
        text = self.wake_text if initial_prompt else self.command_text
        return Transcription(
            language="en",
            language_probability=1.0,
            duration=1.0,
            segments=[Segment(0.0, 1.0, text)],
        )

    def describe(self):
        return {}


def _make_client(fake):
    app = FastAPI()
    app.include_router(voice_ws.router)
    app.dependency_overrides[get_transcriber] = lambda: fake
    return TestClient(app)


@pytest.fixture
def env(monkeypatch):
    fake = FakeTranscriber()
    monkeypatch.setattr(
        voice_ws,
        "decode_access_token",
        lambda token: {"sub": "7", "role": "user", "exp": time.time() + 3600},
    )
    monkeypatch.setattr(voice_ws, "create_vad", lambda: FakeVad())
    return _make_client(fake), fake


def _types(ws, count):
    return [ws.receive_json()["type"] for _ in range(count)]


def test_ready_frame(env):
    client, _ = env
    with client.websocket_connect(URL) as ws:
        frame = ws.receive_json()
    assert frame == {"type": "ready", "sample_rate": 16000, "frame_bytes": FRAME_BYTES}


def test_wake_then_command(env):
    client, fake = env
    with client.websocket_connect(URL) as ws:
        ws.receive_json()  # ready
        ws.send_bytes(SENTENCE)
        assert _types(ws, 4) == ["speech_start", "speech_end", "wake", "armed"]
        ws.send_bytes(SENTENCE)
        assert _types(ws, 2) == ["speech_start", "speech_end"]
        assert ws.receive_json() == {"type": "command", "text": "open the notes"}
    assert fake.prompts == [voice_ws.WAKE_PROMPT, None]


def test_wake_and_command_in_one_sentence(env):
    client, fake = env
    fake.wake_text = "Hey OmniGen, what time is it?"
    with client.websocket_connect(URL) as ws:
        ws.receive_json()
        ws.send_bytes(SENTENCE)
        assert _types(ws, 3) == ["speech_start", "speech_end", "wake"]
        assert ws.receive_json() == {"type": "command", "text": "what time is it?"}


def test_other_speech_sends_no_text_back(env):
    client, fake = env
    fake.wake_text = "Hello there, my secret is blue"
    with client.websocket_connect(URL) as ws:
        ws.receive_json()
        ws.send_bytes(SENTENCE)
        assert _types(ws, 2) == ["speech_start", "speech_end"]
        assert ws.receive_json() == {"type": "no_wake"}


def test_ping_and_reset(env):
    client, _ = env
    with client.websocket_connect(URL) as ws:
        ws.receive_json()
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}
        ws.send_json({"type": "reset"})
        assert ws.receive_json() == {"type": "reset_done"}


def test_unknown_type(env):
    client, _ = env
    with client.websocket_connect(URL) as ws:
        ws.receive_json()
        ws.send_json({"type": "foo"})
        frame = ws.receive_json()
    assert frame["type"] == "error"
    assert frame["code"] == "unknown_type"


def test_too_large_frame_closes_socket(env):
    client, _ = env
    with client.websocket_connect(URL) as ws:
        ws.receive_json()
        ws.send_bytes(b"\x00" * (voice_ws.MAX_FRAME_BYTES + 1))
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_missing_token_is_rejected():
    client = _make_client(FakeTranscriber())
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/voice/ws"):
            pass


def test_invalid_token_is_rejected():
    client = _make_client(FakeTranscriber())
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/voice/ws?token=garbage"):
            pass


def test_second_session_of_same_user_is_rejected(env):
    client, _ = env
    with client.websocket_connect(URL) as first:
        assert first.receive_json()["type"] == "ready"
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(URL):
                pass


def test_busy_engine_is_reported(env):
    client, fake = env
    fake.error = ConflictError("busy")
    with client.websocket_connect(URL) as ws:
        ws.receive_json()
        ws.send_bytes(SENTENCE)
        assert _types(ws, 3) == ["speech_start", "speech_end", "busy"]
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}


def test_engine_error_is_reported(env):
    client, fake = env
    fake.error = ServiceUnavailableError("model missing")
    with client.websocket_connect(URL) as ws:
        ws.receive_json()
        ws.send_bytes(SENTENCE)
        assert _types(ws, 3) == ["speech_start", "speech_end", "error"]


def test_voice_route_is_registered():
    paths = [route.path for route in api_router.routes]
    assert "/api/v1/voice/ws" in paths