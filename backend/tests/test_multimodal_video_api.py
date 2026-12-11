"""Phase 22B-2: POST /multimodal/video/analyze (fake detector, synthetic video)."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.api.deps import get_current_user
from src.main import app
from src.multimodal import video as vd
from src.vision.detector import Detection, Detector, get_detector

URL = "/api/v1/multimodal/video/analyze"


class FakeDetector(Detector):
    def __init__(self, detections):
        self.detections = detections
        self.confs: list[float] = []

    def detect(self, image, conf):
        self.confs.append(conf)
        return list(self.detections)

    def describe(self) -> dict:
        return {"model_path": "fake.pt", "model_exists": True, "loaded": False}


@pytest.fixture(scope="module")
def avi_bytes(tmp_path_factory) -> bytes:
    path = tmp_path_factory.mktemp("video") / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    assert writer.isOpened()
    for i in range(60):  # 6 seconds at 10 fps
        writer.write(np.full((240, 320, 3), (i * 4) % 255, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


@pytest.fixture()
def fake():
    return FakeDetector([Detection(0, "person", 0.9, 10, 10, 60, 90)])


@pytest.fixture()
def authed(client, fake):
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=1, role="user", is_active=True)
    app.dependency_overrides[get_detector] = lambda: fake
    yield client
    app.dependency_overrides.pop(get_current_user, None)
    app.dependency_overrides.pop(get_detector, None)


def upload(content, name="clip.avi"):
    return {"file": (name, content, "video/x-msvideo")}


def test_video_route_needs_login(client, avi_bytes):
    assert client.post(URL, files=upload(avi_bytes)).status_code == 401


def test_video_analyze_returns_timeline(authed, fake, avi_bytes):
    response = authed.post(URL, files=upload(avi_bytes))
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "clip.avi"
    assert body["video"] == {"width": 320, "height": 240, "fps": 10.0, "frame_count": 60, "duration_seconds": 6.0}
    assert body["sampling"]["frames_analyzed"] == 6
    assert body["labels"][0]["label"] == "person"
    assert body["labels"][0]["frames_present"] == 6
    assert body["events"] == [{"time_seconds": 0.0, "label": "person", "event": "present_at_start"}]
    assert body["peak_frame"]["scene"]["counts"] == {"person": 1}
    assert body["truncated"] is False
    assert len(body["limitations"]) == 3
    assert body["timing"]["total_ms"] > 0
    assert len(fake.confs) == 6


def test_video_analyze_uses_query_options(authed, fake, avi_bytes):
    body = authed.post(f"{URL}?every_seconds=2&conf=0.6", files=upload(avi_bytes)).json()
    assert body["sampling"]["frames_analyzed"] == 3
    assert body["conf_threshold"] == 0.6
    assert set(fake.confs) == {0.6}


def test_video_max_frames_option(authed, avi_bytes):
    body = authed.post(f"{URL}?max_frames=2", files=upload(avi_bytes)).json()
    assert body["sampling"]["frames_analyzed"] == 2


@pytest.mark.parametrize("query", ["every_seconds=0.1", "every_seconds=11", "max_frames=0", "max_frames=61", "conf=2"])
def test_video_query_validation_is_422(authed, avi_bytes, query):
    assert authed.post(f"{URL}?{query}", files=upload(avi_bytes)).status_code == 422


def test_video_not_a_video_is_400(authed, fake):
    response = authed.post(URL, files=upload(b"definitely not a video"))
    assert response.status_code == 400
    assert fake.confs == []


def test_video_empty_file_is_400(authed):
    assert authed.post(URL, files=upload(b"")).status_code == 400


def test_video_over_the_size_limit_is_400(authed, avi_bytes, monkeypatch):
    monkeypatch.setattr(vd, "MAX_VIDEO_BYTES", 100)
    assert authed.post(URL, files=upload(avi_bytes)).status_code == 400


def test_video_too_long_is_400(authed, avi_bytes, monkeypatch):
    monkeypatch.setattr(vd, "MAX_DURATION_SECONDS", 2.0)
    response = authed.post(URL, files=upload(avi_bytes))
    assert response.status_code == 400
    assert "limit" in response.text


def test_video_busy_server_refuses_a_second_job(authed, avi_bytes):
    assert vd._job_lock.acquire(blocking=False)
    try:
        response = authed.post(URL, files=upload(avi_bytes))
    finally:
        vd._job_lock.release()
    assert response.status_code >= 400
    assert "Another video" in response.text