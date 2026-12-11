import pytest

from src.api.routes.speech import get_transcriber
from src.core.exceptions import BadRequestError, ServiceUnavailableError
from src.main import app
from src.speech.transcriber import Segment, Transcriber, Transcription, WhisperTranscriber


# ---------- test doubles and helpers ----------

class FakeTranscriber(Transcriber):
    """Returns a fixed transcription, so tests need neither the model nor audio."""

    def __init__(self, error=None):
        self.error = error
        self.last_language = "unset"

    def transcribe(self, data, language):
        self.last_language = language
        if self.error is not None:
            raise self.error
        return Transcription(
            language="en",
            language_probability=0.98,
            duration=2.5,
            segments=[Segment(0.0, 2.5, "Hello world.")],
        )

    def describe(self) -> dict:
        return {"model_dir": "fake", "model_exists": True, "loaded": True}


@pytest.fixture()
def speech_client(client):
    fake = FakeTranscriber()
    app.dependency_overrides[get_transcriber] = lambda: fake
    return client, fake


def _auth_headers(client, email: str = "speech@example.com") -> dict:
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Speech Tester", "password": "StrongPass123"},
    )
    response = client.post(
        "/api/v1/auth/login", data={"username": email, "password": "StrongPass123"}
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _post(client, headers, data=b"RIFFfakeaudio", params=None, name="clip.wav"):
    return client.post(
        "/api/v1/speech/transcribe",
        files={"file": (name, data, "audio/wav")},
        params=params,
        headers=headers,
    )


# ---------- endpoints ----------

def test_speech_requires_login(client):
    response = client.post(
        "/api/v1/speech/transcribe", files={"file": ("clip.wav", b"abc", "audio/wav")}
    )
    assert response.status_code == 401


def test_status(speech_client):
    client, _ = speech_client
    response = client.get("/api/v1/speech/status", headers=_auth_headers(client))
    assert response.status_code == 200
    assert response.json() == {"model_dir": "fake", "model_exists": True, "loaded": True}


def test_transcribe_success(speech_client):
    client, fake = speech_client
    response = _post(client, _auth_headers(client), name="folder\\clip.wav")
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "clip.wav"
    assert body["language"] == "en"
    assert body["duration_seconds"] == 2.5
    assert body["text"] == "Hello world."
    assert body["segments"] == [{"start": 0.0, "end": 2.5, "text": "Hello world."}]
    assert fake.last_language is None


def test_transcribe_passes_language(speech_client):
    client, fake = speech_client
    response = _post(client, _auth_headers(client), params={"language": "ta"})
    assert response.status_code == 200
    assert fake.last_language == "ta"


def test_transcribe_rejects_invalid_language(speech_client):
    client, _ = speech_client
    response = _post(client, _auth_headers(client), params={"language": "English"})
    assert response.status_code == 422


def test_transcribe_rejects_empty_file(speech_client):
    client, _ = speech_client
    assert _post(client, _auth_headers(client), data=b"").status_code == 400


def test_transcribe_rejects_too_large_file(speech_client, monkeypatch):
    client, _ = speech_client
    monkeypatch.setattr("src.api.routes.speech.MAX_AUDIO_BYTES", 10)
    assert _post(client, _auth_headers(client), data=b"x" * 11).status_code == 400


def test_transcribe_requires_file(speech_client):
    client, _ = speech_client
    response = client.post("/api/v1/speech/transcribe", headers=_auth_headers(client))
    assert response.status_code == 422


def test_transcribe_bad_audio_returns_400(client):
    app.dependency_overrides[get_transcriber] = lambda: FakeTranscriber(
        error=BadRequestError("Could not process this audio")
    )
    assert _post(client, _auth_headers(client)).status_code == 400


def test_transcribe_engine_failure_returns_503(client):
    app.dependency_overrides[get_transcriber] = lambda: FakeTranscriber(
        error=ServiceUnavailableError("Speech model could not be loaded")
    )
    assert _post(client, _auth_headers(client)).status_code == 503


# ---------- units ----------

def test_whisper_transcriber_missing_model():
    transcriber = WhisperTranscriber("models/does_not_exist")
    assert transcriber.describe() == {
        "model_dir": "models/does_not_exist",
        "model_exists": False,
        "loaded": False,
    }
    with pytest.raises(ServiceUnavailableError):
        transcriber.transcribe(b"abc", None)