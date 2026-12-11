"""Phase 22B-3: audio + image routes (fake transcriber and detector, no Whisper, no YOLO)."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.api.deps import get_current_user
from src.core.exceptions import BadRequestError, ServiceUnavailableError
from src.main import app
from src.multimodal import crossmodal
from src.speech.transcriber import Segment, Transcriber, Transcription, get_transcriber
from src.vision.detector import Detection, Detector, get_detector

BASE = "/api/v1/multimodal/audio-image"


class FakeDetector(Detector):
    def __init__(self, detections):
        self.detections = detections
        self.calls = 0

    def detect(self, image, conf):
        self.calls += 1
        return list(self.detections)

    def describe(self) -> dict:
        return {"model_path": "fake.pt", "model_exists": True, "loaded": False}


class FakeTranscriber(Transcriber):
    def __init__(self, text="", language="en", error=None):
        self.text = text
        self.language = language
        self.error = error
        self.calls: list[tuple[int, str | None]] = []

    def transcribe(self, data, language, initial_prompt=None):
        self.calls.append((len(data), language))
        if self.error:
            raise self.error
        segments = [Segment(0.0, 2.0, self.text)] if self.text else []
        return Transcription(self.language, 0.97, 2.0, segments)

    def describe(self) -> dict:
        return {"model_dir": "fake", "model_exists": True, "loaded": False}


SCENE = [
    Detection(0, "person", 0.91, 100, 100, 200, 300),
    Detection(0, "person", 0.88, 700, 100, 800, 300),
    Detection(2, "car", 0.95, 300, 350, 600, 550),
]


def png_bytes() -> bytes:
    ok, buffer = cv2.imencode(".png", np.zeros((600, 1000, 3), dtype=np.uint8))
    assert ok
    return buffer.tobytes()


@pytest.fixture()
def fake_detector():
    return FakeDetector(SCENE)


@pytest.fixture()
def fake_speech():
    return FakeTranscriber("Hey, how many people are there?")


@pytest.fixture()
def authed(client, fake_detector, fake_speech):
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1, role="user", is_active=True)
    app.dependency_overrides[get_detector] = lambda: fake_detector
    app.dependency_overrides[get_transcriber] = lambda: fake_speech
    yield client
    for dependency in (get_current_user, get_detector, get_transcriber):
        app.dependency_overrides.pop(dependency, None)


def files(image=None, audio=b"RIFF....WAVEfake", audio_name="question.wav"):
    return {
        "image": ("photo.png", png_bytes() if image is None else image, "image/png"),
        "audio": (audio_name, audio, "audio/wav"),
    }


# ------------------------------------------------------------------------ auth
def test_audio_routes_need_login(client):
    assert client.post(f"{BASE}/ask", files=files()).status_code == 401
    assert client.post(f"{BASE}/check", files=files()).status_code == 401


# ------------------------------------------------------------------------- ask
def test_ask_by_voice(authed, fake_speech):
    response = authed.post(f"{BASE}/ask", files=files())
    assert response.status_code == 200
    body = response.json()
    assert body["transcript"] == "Hey, how many people are there?"
    assert body["question"] == "how many people are there?"
    assert body["answer"]["kind"] == "count" and body["answer"]["value"] == 2
    assert body["language"] == "en" and body["audio_seconds"] == 2.0
    assert body["image_filename"] == "photo.png" and body["audio_filename"] == "question.wav"
    assert set(body["timing"]) == {"transcribe_ms", "detect_ms"}
    assert body["notes"] == []
    assert fake_speech.calls == [(len(b"RIFF....WAVEfake"), None)]


def test_ask_passes_language_hint(authed, fake_speech):
    authed.post(f"{BASE}/ask?language=en", files=files())
    assert fake_speech.calls[0][1] == "en"


def test_ask_non_english_audio_gets_a_note(authed, fake_speech):
    fake_speech.language = "ta"
    body = authed.post(f"{BASE}/ask", files=files()).json()
    assert "'ta'" in body["notes"][0]


def test_ask_unsupported_spoken_question(authed, fake_speech):
    fake_speech.text = "What a lovely day"
    body = authed.post(f"{BASE}/ask", files=files()).json()
    assert body["answer"]["kind"] == "unsupported"


# ----------------------------------------------------------------------- check
def test_check_description(authed, fake_speech):
    fake_speech.text = "I can see a person and a dog"
    response = authed.post(f"{BASE}/check", files=files(audio_name="describe.wav"))
    assert response.status_code == 200
    body = response.json()
    assert body["mentions"] == [{"label": "person", "negated": False}, {"label": "dog", "negated": False}]
    comparison = body["comparison"]
    assert comparison["confirmed"] == ["person"]
    assert comparison["mentioned_not_detected"] == ["dog"]
    assert comparison["detected_not_mentioned"] == ["car"]
    assert body["scene"]["counts"] == {"person": 2, "car": 1}
    assert len(body["limitations"]) == 3


def test_check_with_negation(authed, fake_speech):
    fake_speech.text = "there is no dog and no car"
    comparison = authed.post(f"{BASE}/check", files=files()).json()["comparison"]
    assert comparison["absence_consistent"] == ["dog"]
    assert comparison["absence_contradicted"] == ["car"]
    assert comparison["detected_not_mentioned"] == ["person"]


# ---------------------------------------------------------------------- errors
def test_bad_image_fails_before_whisper_runs(authed, fake_speech, fake_detector):
    response = authed.post(f"{BASE}/ask", files=files(image=b"not an image"))
    assert response.status_code == 400
    assert fake_speech.calls == [] and fake_detector.calls == 0


def test_empty_audio_is_400(authed, fake_speech):
    assert authed.post(f"{BASE}/ask", files=files(audio=b"")).status_code == 400
    assert fake_speech.calls == []


def test_audio_over_the_size_limit_is_400(authed, fake_speech, monkeypatch):
    monkeypatch.setattr(crossmodal, "MAX_AUDIO_BYTES", 5)
    assert authed.post(f"{BASE}/ask", files=files()).status_code == 400
    assert fake_speech.calls == []


def test_silence_is_400_and_skips_detection(authed, fake_speech, fake_detector):
    fake_speech.text = ""
    response = authed.post(f"{BASE}/check", files=files())
    assert response.status_code == 400
    assert "No speech" in response.text
    assert fake_detector.calls == 0


def test_unreadable_audio_is_400(authed, fake_speech):
    fake_speech.error = BadRequestError("Could not process this audio (unsupported file or invalid language)")
    assert authed.post(f"{BASE}/ask", files=files()).status_code == 400


def test_speech_model_missing_is_a_server_error(authed, fake_speech):
    fake_speech.error = ServiceUnavailableError("Speech model not found: models/whisper-base")
    response = authed.post(f"{BASE}/ask", files=files())
    assert response.status_code >= 500
    assert "Speech model" in response.text


def test_bad_language_hint_is_422(authed):
    assert authed.post(f"{BASE}/ask?language=ENGLISH", files=files()).status_code == 422


def test_missing_audio_part_is_422(authed):
    only_image = {"image": ("photo.png", png_bytes(), "image/png")}
    assert authed.post(f"{BASE}/ask", files=only_image).status_code == 422