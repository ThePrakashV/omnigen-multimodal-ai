import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.core.config import get_settings
from src.core.exceptions import ConflictError, ServiceUnavailableError

logger = logging.getLogger("omnigen.vision")


@dataclass(frozen=True)
class Detection:
    """One detected object. Box corners are in pixels of the original image."""

    class_id: int
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class Detector(ABC):
    """Common interface, so routes and tests do not depend on YOLO directly."""

    @abstractmethod
    def detect(self, image: np.ndarray, conf: float) -> list[Detection]:
        """Blocking call (CPU heavy). Routes run it in a worker thread."""

    @abstractmethod
    def describe(self) -> dict:
        """Small status dict for GET /vision/status. Must never load the model."""


class YoloDetector(Detector):
    def __init__(self, model_path: str, imgsz: int, max_det: int) -> None:
        self._path_text = model_path
        self._path = Path(model_path)
        self._imgsz = imgsz
        self._max_det = max_det
        self._model = None
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()

    def describe(self) -> dict:
        return {
            "model_path": self._path_text,
            "model_exists": self._path.is_file(),
            "loaded": self._model is not None,
        }

    def _load(self):
        """Load the model on first use (importing ultralytics also loads torch, which is slow)."""
        with self._load_lock:
            if self._model is None:
                if not self._path.is_file():
                    raise ServiceUnavailableError(
                        f"Vision model file not found: {self._path_text}"
                    )
                try:
                    from ultralytics import YOLO

                    logger.info("Loading vision model: %s", self._path_text)
                    self._model = YOLO(str(self._path))
                except Exception as exc:
                    logger.exception("Vision model failed to load")
                    raise ServiceUnavailableError(
                        "Vision model could not be loaded"
                    ) from exc
        return self._model

    def detect(self, image: np.ndarray, conf: float) -> list[Detection]:
        model = self._load()

        # One detection at a time: a CPU-only laptop cannot run two in parallel nicely
        if not self._run_lock.acquire(blocking=False):
            raise ConflictError("Vision engine is busy. Try again in a moment.")
        try:
            results = model.predict(
                source=image,
                conf=conf,
                imgsz=self._imgsz,
                max_det=self._max_det,
                device="cpu",
                verbose=False,
            )
        except Exception as exc:
            logger.exception("Vision prediction failed")
            raise ServiceUnavailableError("Object detection failed") from exc
        finally:
            self._run_lock.release()

        return self._to_detections(results[0])

    @staticmethod
    def _to_detections(result) -> list[Detection]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        corners = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        names = result.names
        detections: list[Detection] = []
        for (x1, y1, x2, y2), score, class_id in zip(corners, scores, classes):
            class_id = int(class_id)
            detections.append(
                Detection(
                    class_id=class_id,
                    label=str(names.get(class_id, class_id)),
                    confidence=float(score),
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                )
            )
        return detections


_detector: Detector | None = None


def get_detector() -> Detector:
    """FastAPI dependency. Creates the (still unloaded) detector once and reuses it."""
    global _detector
    if _detector is None:
        settings = get_settings()
        _detector = YoloDetector(
            settings.vision_model_path, settings.vision_imgsz, settings.vision_max_det
        )
    return _detector