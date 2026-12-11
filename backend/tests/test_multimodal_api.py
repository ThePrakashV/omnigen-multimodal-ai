"""Phase 22B-1: multimodal image routes (fake detector, no YOLO, no network)."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.api.deps import get_current_user
from src.api.routes import multimodal as mm_route
from src.core.config import get_settings
from src.core.exceptions import ServiceUnavailableError
from src.main import app
from src.vision.detector import Detection, Detector, get_detector

BASE = "/api/v1/multimodal"
W, H = 1000, 600


class FakeDetector(Detector):
    """Returns prepared detections and remembers how it was called."""

    def __init__(self, detections=None, error=None):
        self.detections = detections or []
        self.error = error
        self.calls: list[tuple[tuple, float]] = []

    def detect(self, image, conf):
        self.calls.append((image.shape, conf))
        if self.error:
            raise self.error
        return list(self.detections)

    def describe(self) -> dict:
        return {"model_path": "fake.pt", "model_exists": True, "loaded": False}


SCENE = [
    Detection(0, "person", 0.91, 100, 100, 200, 300),
    Detection(0, "person", 0.88, 700, 100, 800, 300),
    Detection(2, "car", 0.95, 300, 350, 600, 550),
]


def png_bytes(width=W, height=H) -> bytes:
    ok, buffer = cv2.imencode(".png", np.zeros((height, width, 3), dtype=np.uint8))
    assert ok
    return buffer.tobytes()


@pytest.fixture()
def fake():
    return FakeDetector(SCENE)


@pytest.fixture()
def authed(client, fake):
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1, role="user", is_active=True)
    app.dependency_overrides[get_detector] = lambda: fake
    yield client
    app.dependency_overrides.pop(get_current_user, None)
    app.dependency_overrides.pop(get_detector, None)


def upload(content=None, name="photo.png"):
    return {"file": (name, png_bytes() if content is None else content, "image/png")}


# --------------------------------------------------------------- auth, status
def test_routes_need_login(client):
    assert client.get(f"{BASE}/status").status_code == 401
    assert client.post(f"{BASE}/image/analyze", files=upload()).status_code == 401
    assert client.post(f"{BASE}/image/ask", files=upload(), data={"question": "how many cars"}).status_code == 401


def test_status_never_loads_the_model_and_lists_features(authed):
    body = authed.get(f"{BASE}/status").json()
    assert body["vision"]["loaded"] is False
    assert body["features"]["image_scene"] is True
    assert body["features"]["video"] is True
    assert body["features"]["audio_image"] is True
    assert body["features"]["vision_language_model"] is False
    assert body["limits"]["max_objects"] == 50
    assert body["limits"]["max_video_seconds"] == 30
    assert body["limits"]["max_audio_bytes"] == 5 * 1024 * 1024
    assert body["notes"]


# ------------------------------------------------------------------- analyze
def test_analyze_returns_scene(authed, fake):
    response = authed.post(f"{BASE}/image/analyze", files=upload())
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "photo.png"
    assert body["conf_threshold"] == get_settings().vision_conf
    scene = body["scene"]
    assert (scene["width"], scene["height"]) == (W, H)
    assert scene["counts"] == {"person": 2, "car": 1}
    assert scene["objects"][0]["name"] == "person 1"
    assert scene["relations"][0]["text"] == "person 1 is left of person 2"
    assert "3 objects detected" in scene["summary"]
    assert isinstance(body["elapsed_ms"], int)
    assert fake.calls[0][0][:2] == (H, W)  # the detector got the decoded image


def test_analyze_passes_custom_conf(authed, fake):
    response = authed.post(f"{BASE}/image/analyze?conf=0.6", files=upload())
    assert response.json()["conf_threshold"] == 0.6
    assert fake.calls[0][1] == 0.6


def test_analyze_conf_out_of_range_is_422(authed):
    assert authed.post(f"{BASE}/image/analyze?conf=2", files=upload()).status_code == 422


def test_analyze_empty_scene(authed, fake):
    fake.detections = []
    body = authed.post(f"{BASE}/image/analyze", files=upload()).json()
    assert body["scene"]["object_count"] == 0
    assert body["scene"]["summary"].startswith("No objects were detected")


def test_analyze_strips_folders_from_filename(authed):
    body = authed.post(f"{BASE}/image/analyze", files=upload(name="..\\..\\secret\\cat.png")).json()
    assert body["filename"] == "cat.png"


# ----------------------------------------------------------------------- ask
def test_ask_count(authed):
    response = authed.post(f"{BASE}/image/ask", files=upload(), data={"question": "How many people are there?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"]["kind"] == "count"
    assert body["answer"]["value"] == 2
    assert body["answer"]["basis"] == "detections"
    assert body["object_count"] == 3
    assert body["question"] == "How many people are there?"


def test_ask_relation_gives_boolean_value(authed):
    body = authed.post(f"{BASE}/image/ask", files=upload(), data={"question": "is the person above the car?"}).json()
    assert body["answer"]["value"] is True
    assert body["answer"]["evidence"] == ["person 1", "car"]


def test_ask_unsupported_question_is_honest(authed):
    body = authed.post(f"{BASE}/image/ask", files=upload(), data={"question": "why is the sky grey"}).json()
    assert body["answer"]["kind"] == "unsupported"
    assert body["answer"]["value"] is None


def test_ask_blank_question_is_400_and_skips_detection(authed, fake):
    response = authed.post(f"{BASE}/image/ask", files=upload(), data={"question": "   "})
    assert response.status_code == 400
    assert fake.calls == []


def test_ask_too_long_question_is_422(authed):
    response = authed.post(f"{BASE}/image/ask", files=upload(), data={"question": "x" * 301})
    assert response.status_code == 422


def test_ask_needs_a_question(authed):
    assert authed.post(f"{BASE}/image/ask", files=upload()).status_code == 422


# -------------------------------------------------------------------- errors
def test_not_an_image_is_400(authed, fake):
    response = authed.post(f"{BASE}/image/analyze", files=upload(content=b"hello world, not an image"))
    assert response.status_code == 400
    assert fake.calls == []


def test_empty_file_is_400(authed):
    assert authed.post(f"{BASE}/image/analyze", files=upload(content=b"")).status_code == 400


def test_upload_over_the_size_limit_is_400(authed, monkeypatch):
    limits = SimpleNamespace(vision_max_upload_bytes=100, vision_max_pixels=25_000_000, vision_conf=0.25)
    monkeypatch.setattr(mm_route, "get_settings", lambda: limits)
    assert authed.post(f"{BASE}/image/analyze", files=upload()).status_code == 400


def test_image_over_the_pixel_limit_is_400(authed, monkeypatch):
    limits = SimpleNamespace(vision_max_upload_bytes=5_000_000, vision_max_pixels=1000, vision_conf=0.25)
    monkeypatch.setattr(mm_route, "get_settings", lambda: limits)
    assert authed.post(f"{BASE}/image/analyze", files=upload()).status_code == 400


def test_detector_failure_is_a_server_error_not_a_crash(authed, fake):
    fake.error = ServiceUnavailableError("Object detection failed")
    response = authed.post(f"{BASE}/image/analyze", files=upload())
    assert response.status_code >= 500
    assert "failed" in response.text


def test_bad_detection_values_are_400(authed, fake):
    fake.detections = [Detection(0, "car", 0.9, 10, 10, 10, 50)]  # zero-width box
    assert authed.post(f"{BASE}/image/analyze", files=upload()).status_code == 400