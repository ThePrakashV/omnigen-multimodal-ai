import io

import numpy as np
import pytest
import soundfile as sf

from src.api.routes.audio import get_analyzer, get_engine, get_transcriber
from src.core.exceptions import BadRequestError, ConflictError
from src.main import app
from src.nlp.engine import Analysis, Entity, NlpEngine
from src.speech.analyzer import AudioAnalyzer, AudioStats, LibrosaAnalyzer
from src.speech.transcriber import Segment, Transcriber, Transcription


# ---------- test doubles and helpers ----------

STATS = AudioStats(
    duration=9.05,
    sample_rate=16000,
    rms_db=-20.5,
    peak_db=-3.0,
    silence_ratio=0.25,
    speech_seconds=6.8,
    intervals=[(0.1, 4.0), (4.2, 8.9)],
)


class FakeAnalyzer(AudioAnalyzer):
    def __init__(self, error=None):
        self.error = error

    def analyze(self, data):
        if self.error is not None:
            raise self.error
        return STATS


class FakeTranscriber(Transcriber):
    def __init__(self, text="Ravi lives in Chennai.", error=None):
        self.text = text
        self.error = error
        self.last_language = "unset"

    def transcribe(self, data, language):
        self.last_language = language
        if self.error is not None:
            raise self.error
        segments = [Segment(0.0, 2.0, self.text)] if self.text else []
        return Transcription("en", 0.99, 2.0, segments)

    def describe(self) -> dict:
        return {}


class FakeEngine(NlpEngine):
    def __init__(self):
        self.calls = 0

    def analyze(self, text):
        self.calls += 1
        return Analysis(
            token_count=5,
            sentences=["Ravi lives in Chennai."],
            entities=[Entity("Ravi", "PERSON", 0, 4), Entity("Chennai", "GPE", 14, 21)],
        )

    def describe(self) -> dict:
        return {}


@pytest.fixture()
def audio_client(client):
    fakes = {
        "analyzer": FakeAnalyzer(),
        "transcriber": FakeTranscriber(),
        "engine": FakeEngine(),
    }
    app.dependency_overrides[get_analyzer] = lambda: fakes["analyzer"]
    app.dependency_overrides[get_transcriber] = lambda: fakes["transcriber"]
    app.dependency_overrides[get_engine] = lambda: fakes["engine"]
    return client, fakes


def _auth_headers(client, email: str = "audio@example.com") -> dict:
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Audio Tester", "password": "StrongPass123"},
    )
    response = client.post(
        "/api/v1/auth/login", data={"username": email, "password": "StrongPass123"}
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _post(client, path, headers, data=b"RIFFfakeaudio", params=None):
    return client.post(
        f"/api/v1/audio/{path}",
        files={"file": ("clip.wav", data, "audio/wav")},
        params=params,
        headers=headers,
    )


def _wav(samples: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, samples, 16000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


# ---------- endpoints ----------

def test_analyze_requires_login(client):
    response = client.post(
        "/api/v1/audio/analyze", files={"file": ("clip.wav", b"abc", "audio/wav")}
    )
    assert response.status_code == 401


def test_analyze_success(audio_client):
    client, _ = audio_client
    response = _post(client, "analyze", _auth_headers(client))
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "clip.wav"
    assert body["stats"]["duration_seconds"] == 9.05
    assert body["stats"]["analysis_sample_rate"] == 16000
    assert body["stats"]["silence_ratio"] == 0.25
    assert body["stats"]["speech_intervals"][0] == {"start": 0.1, "end": 4.0}


def test_analyze_rejects_empty_file(audio_client):
    client, _ = audio_client
    assert _post(client, "analyze", _auth_headers(client), data=b"").status_code == 400


def test_analyze_bad_audio_returns_400(client):
    app.dependency_overrides[get_analyzer] = lambda: FakeAnalyzer(
        error=BadRequestError("Could not process this audio")
    )
    assert _post(client, "analyze", _auth_headers(client)).status_code == 400


def test_understand_requires_login(client):
    response = client.post(
        "/api/v1/audio/understand", files={"file": ("clip.wav", b"abc", "audio/wav")}
    )
    assert response.status_code == 401


def test_understand_success(audio_client):
    client, fakes = audio_client
    response = _post(client, "understand", _auth_headers(client), params={"language": "en"})
    assert response.status_code == 200
    body = response.json()
    assert body["audio"]["duration_seconds"] == 9.05
    assert body["transcript"]["text"] == "Ravi lives in Chennai."
    assert body["transcript"]["language"] == "en"
    assert body["nlp"]["entity_counts"] == {"PERSON": 1, "GPE": 1}
    assert body["nlp"]["sentence_count"] == 1
    assert fakes["transcriber"].last_language == "en"


def test_understand_empty_transcript_skips_nlp(audio_client):
    client, fakes = audio_client
    fakes["transcriber"].text = ""
    response = _post(client, "understand", _auth_headers(client))
    assert response.status_code == 200
    body = response.json()
    assert body["transcript"]["text"] == ""
    assert body["nlp"] == {
        "sentence_count": 0,
        "sentences": [],
        "entities": [],
        "entity_counts": {},
    }
    assert fakes["engine"].calls == 0


def test_understand_engine_busy_returns_409(audio_client):
    client, fakes = audio_client
    fakes["transcriber"].error = ConflictError("Speech engine is busy")
    assert _post(client, "understand", _auth_headers(client)).status_code == 409


def test_understand_rejects_invalid_language(audio_client):
    client, _ = audio_client
    response = _post(client, "understand", _auth_headers(client), params={"language": "English"})
    assert response.status_code == 422


# ---------- units (real librosa) ----------

def test_librosa_analyzer_tone_between_silences():
    t = np.arange(16000) / 16000
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    silence = np.zeros(16000, dtype=np.float32)
    stats = LibrosaAnalyzer().analyze(_wav(np.concatenate([silence, tone, silence])))
    assert stats.sample_rate == 16000
    assert 2.9 <= stats.duration <= 3.1
    assert len(stats.intervals) == 1
    assert 0.9 <= stats.speech_seconds <= 1.4
    assert 0.5 < stats.silence_ratio < 0.75
    assert -7.0 < stats.peak_db < -5.0
    assert -20.0 < stats.rms_db < -8.0


def test_librosa_analyzer_pure_silence():
    stats = LibrosaAnalyzer().analyze(_wav(np.zeros(16000, dtype=np.float32)))
    assert stats.intervals == []
    assert stats.speech_seconds == 0
    assert stats.silence_ratio == 1.0
    assert stats.rms_db == -200.0


def test_librosa_analyzer_rejects_garbage_bytes():
    with pytest.raises(BadRequestError):
        LibrosaAnalyzer().analyze(b"this is definitely not audio data")