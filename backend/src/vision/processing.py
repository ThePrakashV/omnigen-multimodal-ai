import cv2
import numpy as np

from src.core.exceptions import BadRequestError
from src.schemas.vision import ProcessOp
from src.vision.detector import Detection

# BGR colours (OpenCV order), one per class id (repeats after 8)
_PALETTE = [
    (56, 56, 255),
    (29, 178, 255),
    (10, 249, 72),
    (255, 194, 0),
    (255, 56, 203),
    (49, 210, 207),
    (200, 149, 255),
    (23, 204, 146),
]


def to_grayscale(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def blur(image: np.ndarray, kernel: int) -> np.ndarray:
    return cv2.GaussianBlur(image, (kernel, kernel), 0)


def detect_edges(image: np.ndarray) -> np.ndarray:
    """Grayscale, light blur to reduce noise, then Canny edge detection."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(smooth, 100, 200)


def resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    """Resize to the given width and keep the aspect ratio."""
    height_now, width_now = image.shape[:2]
    new_height = max(1, round(height_now * width / width_now))
    interpolation = cv2.INTER_AREA if width < width_now else cv2.INTER_LINEAR
    return cv2.resize(image, (width, new_height), interpolation=interpolation)


def apply_operation(
    image: np.ndarray, op: ProcessOp, width: int, kernel: int
) -> np.ndarray:
    if op == ProcessOp.grayscale:
        return to_grayscale(image)
    if op == ProcessOp.blur:
        return blur(image, kernel)
    if op == ProcessOp.edges:
        return detect_edges(image)
    if op == ProcessOp.resize:
        return resize_to_width(image, width)
    raise BadRequestError("Unknown operation")


def _clamp(value: float, limit: int) -> int:
    return int(min(max(round(value), 0), limit - 1))


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Return a COPY of the image with boxes and labels drawn on it."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    scale = min(height, width)
    thickness = max(2, round(scale / 300))
    font_scale = max(0.5, scale / 900)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        color = _PALETTE[det.class_id % len(_PALETTE)]
        p1 = (_clamp(det.x1, width), _clamp(det.y1, height))
        p2 = (_clamp(det.x2, width), _clamp(det.y2, height))
        cv2.rectangle(canvas, p1, p2, color, thickness)

        text = f"{det.label} {det.confidence:.0%}"
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, 1)
        top = max(p1[1] - text_h - baseline - 4, 0)
        cv2.rectangle(
            canvas,
            (p1[0], top),
            (p1[0] + text_w + 6, top + text_h + baseline + 4),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            text,
            (p1[0] + 3, top + text_h + 2),
            font,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas