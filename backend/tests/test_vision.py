import cv2
import numpy as np
import pytest

from src.api.routes.vision import get_detector
from src.core.config import get_settings
from src.core.exceptions import ConflictError, ServiceUnavailableError
from src.main import app
from src.vision.detector import Detection, Detector, YoloDetector
from src.vision.image_io import sniff_format
from src.vision.processing import draw_detections


# ---------- test doubles and helpers ----------

class FakeDetector(Detector):
    """Returns fixed detections, so tests need neither the model nor torch."""

    def __init__(self, detections=None, error=None):
        self.detections = detections if detections is not None else []
        self.error = error
        self.last_conf = None

    def detect(self, image, conf):
        self.last_conf = conf
        if self.error is not None:
            raise self.error
        return list(self.detections)

    def describe(self) -> dict:
        return {"model_path": "fake.pt", "model_exists": True, "loaded": True}


DETECTIONS = [
    Detection(0, "person", 0.91, 5.0, 5.0, 20.0, 15.0),
    Detection(16, "dog", 0.55, 1.0, 1.0, 10.0, 10.0),
]


@pytest.fixture()
def vision_client(client):
    fake = FakeDetector(DETECTIONS)
    app.dependency_overrides[get_detector] = lambda: fake
    return client, fake


def _png(width: int = 40, height: int = 20) -> bytes:
    image = np.full((height, width, 3), 120, dtype=np.uint8)
    cv2.rectangle(image, (5, 5), (20, 15), (255, 255, 255), -1)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


def _decode(content: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def _auth_headers(client, email: str = "vision@example.com") -> dict:
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Vision Tester", "password": "StrongPass123"},
    )
    response = client.post(
        "/api/v1/auth/login", data={"username": email, "password": "StrongPass123"}
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _post(client, path, headers, data=None, params=None, name="pic.png"):
    return client.post(
        f"/api/v1/vision/{path}",
        files={"file": (name, _png() if data is None else data, "application/octet-stream")},
        params=params,
        headers=headers,
    )


# ---------- endpoints ----------

def test_vision_requires_login(client):
    response = client.post(
        "/api/v1/vision/detect",
        files={"file": ("pic.png", _png(), "image/png")},
    )
    assert response.status_code == 401


def test_status(vision_client):
    client, _ = vision_client
    response = client.get("/api/v1/vision/status", headers=_auth_headers(client))
    assert response.status_code == 200
    assert response.json() == {"model_path": "fake.pt", "model_exists": True, "loaded": True}


def test_detect_returns_boxes(vision_client):
    client, _ = vision_client
    response = _post(client, "detect", _auth_headers(client))
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "pic.png"
    assert (body["width"], body["height"]) == (40, 20)
    assert body["count"] == 2
    assert body["detections"][0]["label"] == "person"
    assert body["detections"][0]["box"] == {"x1": 5.0, "y1": 5.0, "x2": 20.0, "y2": 15.0}
    assert body["detections"][1]["class_id"] == 16


def test_detect_default_and_custom_conf(vision_client):
    client, fake = vision_client
    headers = _auth_headers(client)
    _post(client, "detect", headers)
    assert fake.last_conf == get_settings().vision_conf
    response = _post(client, "detect", headers, params={"conf": 0.6})
    assert response.status_code == 200
    assert response.json()["conf_threshold"] == 0.6
    assert fake.last_conf == 0.6


def test_detect_rejects_non_image(vision_client):
    client, _ = vision_client
    response = _post(client, "detect", _auth_headers(client), data=b"hello world", name="a.png")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def test_detect_rejects_empty_file(vision_client):
    client, _ = vision_client
    response = _post(client, "detect", _auth_headers(client), data=b"")
    assert response.status_code == 400


def test_detect_rejects_too_large_upload(vision_client, monkeypatch):
    client, _ = vision_client
    monkeypatch.setattr(get_settings(), "vision_max_upload_bytes", 10)
    response = _post(client, "detect", _auth_headers(client))
    assert response.status_code == 400
    assert "too large" in response.json()["error"]["message"]


def test_detect_rejects_too_many_pixels(vision_client, monkeypatch):
    client, _ = vision_client
    monkeypatch.setattr(get_settings(), "vision_max_pixels", 100)
    response = _post(client, "detect", _auth_headers(client))
    assert response.status_code == 400
    assert "too large" in response.json()["error"]["message"]


@pytest.mark.parametrize(
    "error, status",
    [(ConflictError("busy"), 409), (ServiceUnavailableError("down"), 503)],
)
def test_detect_engine_errors_pass_through(client, error, status):
    app.dependency_overrides[get_detector] = lambda: FakeDetector(error=error)
    response = _post(client, "detect", _auth_headers(client))
    assert response.status_code == status


def test_annotate_returns_jpeg(vision_client):
    client, _ = vision_client
    response = _post(client, "annotate", _auth_headers(client))
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["x-detection-count"] == "2"
    assert response.content.startswith(b"\xff\xd8")


def test_process_grayscale(vision_client):
    client, _ = vision_client
    response = _post(client, "process", _auth_headers(client), params={"op": "grayscale"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert _decode(response.content).shape == (20, 40)


def test_process_edges(vision_client):
    client, _ = vision_client
    response = _post(client, "process", _auth_headers(client), params={"op": "edges"})
    assert response.status_code == 200
    assert _decode(response.content).shape == (20, 40)


def test_process_resize_keeps_aspect_ratio(vision_client):
    client, _ = vision_client
    response = _post(
        client, "process", _auth_headers(client), params={"op": "resize", "width": 20}
    )
    assert response.status_code == 200
    assert _decode(response.content).shape == (10, 20, 3)


def test_process_blur_odd_kernel(vision_client):
    client, _ = vision_client
    response = _post(
        client, "process", _auth_headers(client), params={"op": "blur", "kernel": 5}
    )
    assert response.status_code == 200
    assert _decode(response.content).shape == (20, 40, 3)


def test_process_blur_even_kernel_rejected(vision_client):
    client, _ = vision_client
    response = _post(
        client, "process", _auth_headers(client), params={"op": "blur", "kernel": 4}
    )
    assert response.status_code == 400


def test_process_unknown_op_is_422(vision_client):
    client, _ = vision_client
    response = _post(client, "process", _auth_headers(client), params={"op": "sparkle"})
    assert response.status_code == 422


# ---------- units ----------

def test_sniff_format():
    assert sniff_format(_png()) == "png"
    assert sniff_format(b"\xff\xd8\xff\xe0rest") == "jpeg"
    assert sniff_format(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "webp"
    assert sniff_format(b"BM\x00\x00") == "bmp"
    assert sniff_format(b"hello world") is None


def test_draw_detections_returns_changed_copy():
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    drawn = draw_detections(image, DETECTIONS)
    assert drawn.shape == image.shape
    assert drawn.sum() > 0
    assert image.sum() == 0


def test_yolo_detector_missing_model_file():
    detector = YoloDetector("models/does_not_exist.pt", 640, 100)
    assert detector.describe() == {
        "model_path": "models/does_not_exist.pt",
        "model_exists": False,
        "loaded": False,
    }
    with pytest.raises(ServiceUnavailableError):
        detector.detect(np.zeros((10, 10, 3), dtype=np.uint8), 0.25)