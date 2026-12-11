import io
import wave
from types import SimpleNamespace

import pytest

from src.api.deps import get_current_user
from src.core.exceptions import ConflictError, NotFoundError, ServiceUnavailableError
from src.main import app
from src.voice.text_prep import prepare_text
from src.voice.tts_engine import (
    PiperTtsEngine,
    SpeechAudio,
    TtsEngine,
    _base_length_scale,
    get_tts_engine,
)


def _wav_bytes() -> bytes:
    """A tiny valid WAV (0.1 second of silence), so no real voice is needed."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * 2205)
    return buffer.getvalue()


class FakeTtsEngine(TtsEngine):
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.error: Exception | None = None

    @property
    def default_voice(self) -> str:
        return "fake-voice"

    def describe(self) -> dict:
        return {
            "voice_dir": "models/piper",
            "default_voice": "fake-voice",
            "default_voice_exists": True,
            "voices_found": 1,
            "loaded_voice": None,
        }

    def list_voices(self) -> list[dict]:
        return [
            {
                "name": "fake-voice",
                "language": "en_US",
                "sample_rate": 22050,
                "speakers": 1,
            }
        ]

    def synthesize(self, text, voice, speed, volume) -> SpeechAudio:
        self.calls.append((text, voice, speed, volume))
        if self.error is not None:
            raise self.error
        return SpeechAudio(
            wav=_wav_bytes(),
            sample_rate=22050,
            duration_seconds=0.1,
            voice=voice or "fake-voice",
        )


@pytest.fixture()
def engine() -> FakeTtsEngine:
    return FakeTtsEngine()


@pytest.fixture()
def authed(client, engine):
    """Logged-in client with the fake engine. `client` clears the overrides afterwards."""
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[get_tts_engine] = lambda: engine
    return client


# ---------- text_prep (pure functions) ----------


def test_prepare_removes_markdown():
    assert prepare_text("## Title\n**Bold** text and `code`") == (
        "Title. Bold text and code."
    )


def test_prepare_skips_code_blocks():
    text = "Before\n```python\nprint(1)\n```\nAfter"
    assert prepare_text(text) == "Before. After."


def test_prepare_links_and_urls():
    text = "See [docs](https://x.com/a) now. Visit https://example.com today"
    assert prepare_text(text) == "See docs now. Visit link today."


def test_prepare_bullets_and_separator_lines():
    assert prepare_text("- one\n- two\n1. three\n---\nEnd") == "one. two. three. End."


def test_prepare_keeps_existing_punctuation():
    assert prepare_text("Hello there! Is it ok?\nNext line:") == (
        "Hello there! Is it ok? Next line:"
    )


def test_prepare_only_code_gives_empty():
    assert prepare_text("```python\nprint(1)\n```") == ""


def test_prepare_underscores():
    assert prepare_text("snake_case and _italic_ text") == (
        "snake_case and italic text."
    )


# ---------- engine (no real voice, no piper load) ----------


def test_engine_describe_and_list_voices(tmp_path):
    (tmp_path / "en_US-test-low.onnx").write_bytes(b"x")
    (tmp_path / "en_US-test-low.onnx.json").write_text(
        '{"audio": {"sample_rate": 16000}, "num_speakers": 1}', encoding="utf-8"
    )
    (tmp_path / "orphan.onnx").write_bytes(b"x")  # no .json: must be ignored

    engine = PiperTtsEngine(str(tmp_path), "en_US-test-low")
    status = engine.describe()
    assert status["voices_found"] == 1
    assert status["default_voice_exists"] is True
    assert status["loaded_voice"] is None
    assert engine.list_voices() == [
        {
            "name": "en_US-test-low",
            "language": "en_US",
            "sample_rate": 16000,
            "speakers": 1,
        }
    ]


def test_engine_missing_default_voice_is_503(tmp_path):
    engine = PiperTtsEngine(str(tmp_path), "missing-voice")
    assert engine.describe()["default_voice_exists"] is False
    with pytest.raises(ServiceUnavailableError):
        engine.synthesize("hello", None, 1.0, 1.0)


def test_engine_unknown_voice_is_404(tmp_path):
    engine = PiperTtsEngine(str(tmp_path), "missing-voice")
    with pytest.raises(NotFoundError):
        engine.synthesize("hello", "other-voice", 1.0, 1.0)


def test_base_length_scale():
    voice = SimpleNamespace(config=SimpleNamespace(length_scale=0.5))
    assert _base_length_scale(voice) == 0.5
    assert _base_length_scale(SimpleNamespace()) == 1.0
    assert _base_length_scale(SimpleNamespace(config=SimpleNamespace(length_scale=0))) == 1.0


# ---------- routes ----------


def test_tts_requires_login(client):
    assert client.get("/api/v1/tts/status").status_code == 401
    assert client.get("/api/v1/tts/voices").status_code == 401
    assert client.post("/api/v1/tts/speak", json={"text": "hi"}).status_code == 401


def test_status(authed):
    response = authed.get("/api/v1/tts/status")
    assert response.status_code == 200
    body = response.json()
    assert body["default_voice"] == "fake-voice"
    assert body["voices_found"] == 1
    assert body["loaded_voice"] is None


def test_voices(authed):
    response = authed.get("/api/v1/tts/voices")
    assert response.status_code == 200
    body = response.json()
    assert body["default_voice"] == "fake-voice"
    assert body["voices"][0]["name"] == "fake-voice"


def test_speak_returns_wav(authed, engine):
    response = authed.post("/api/v1/tts/speak", json={"text": "Hello world"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers["cache-control"] == "no-store"
    assert response.content[:4] == b"RIFF"
    assert engine.calls[-1] == ("Hello world.", None, 1.0, 1.0)


def test_speak_passes_options(authed, engine):
    response = authed.post(
        "/api/v1/tts/speak",
        json={
            "text": "**Hello** world",
            "voice": "en_US-test-low",
            "speed": 1.5,
            "volume": 0.8,
        },
    )
    assert response.status_code == 200
    assert engine.calls[-1] == ("Hello world.", "en_US-test-low", 1.5, 0.8)


def test_speak_nothing_to_speak_is_400(authed, engine):
    response = authed.post(
        "/api/v1/tts/speak", json={"text": "```python\nprint(1)\n```"}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"
    assert engine.calls == []


def test_speak_too_long_is_400(authed, engine):
    response = authed.post("/api/v1/tts/speak", json={"text": "a" * 2500})
    assert response.status_code == 400
    assert engine.calls == []


def test_speak_validation_is_422(authed, engine):
    payloads = [
        {"text": "hi", "speed": 3.0},
        {"text": "hi", "volume": 0.0},
        {"text": "hi", "voice": "../secret"},
        {"text": ""},
    ]
    for payload in payloads:
        response = authed.post("/api/v1/tts/speak", json=payload)
        assert response.status_code == 422, payload
        assert response.json()["error"]["code"] == "validation_error"
    assert engine.calls == []


def test_speak_unknown_voice_is_404(authed, engine):
    engine.error = NotFoundError("Voice not found")
    response = authed.post(
        "/api/v1/tts/speak", json={"text": "hi", "voice": "no-such-voice"}
    )
    assert response.status_code == 404


def test_speak_busy_is_409(authed, engine):
    engine.error = ConflictError("Speech engine is busy. Try again in a moment.")
    response = authed.post("/api/v1/tts/speak", json={"text": "hi"})
    assert response.status_code == 409