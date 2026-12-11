from enum import Enum

from pydantic import BaseModel


class ProcessOp(str, Enum):
    grayscale = "grayscale"
    blur = "blur"
    edges = "edges"
    resize = "resize"


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionRead(BaseModel):
    class_id: int
    label: str
    confidence: float
    box: BoundingBox


class DetectResponse(BaseModel):
    filename: str
    width: int
    height: int
    conf_threshold: float
    count: int
    detections: list[DetectionRead]
    elapsed_ms: int


class VisionStatus(BaseModel):
    model_path: str
    model_exists: bool
    loaded: bool