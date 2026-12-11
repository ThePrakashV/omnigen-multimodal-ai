import asyncio
import logging
import re
import time

import numpy as np
from fastapi import APIRouter, Depends, File, Query, Response, UploadFile

from src.api.deps import get_current_user
from src.core.config import get_settings
from src.core.exceptions import BadRequestError
from src.models.user import User
from src.schemas.vision import DetectionRead, DetectResponse, ProcessOp, VisionStatus
from src.vision import processing
from src.vision.detector import Detection, Detector, get_detector
from src.vision.image_io import decode_image, encode_image

logger = logging.getLogger("omnigen.vision")

router = APIRouter(
    prefix="/vision", tags=["Vision"], dependencies=[Depends(get_current_user)]
)


def _clean_filename(raw: str | None) -> str:
    """Keep only the file name (no folders) and drop control characters."""
    name = (raw or "").replace("\\", "/").split("/")[-1]
    return re.sub(r"[\x00-\x1f\x7f]", "", name).strip()[:150]


async def _read_limited(file: UploadFile, limit: int) -> bytes:
    """Read the upload in 1 MB steps and stop as soon as the limit is crossed."""
    parts: list[bytes] = []
    total = 0
    while True:
        part = await file.read(1024 * 1024)
        if not part:
            break
        total += len(part)
        if total > limit:
            raise BadRequestError(f"File is too large (limit {limit:,} bytes)")
        parts.append(part)
    return b"".join(parts)


async def _load_image(file: UploadFile) -> tuple[str, np.ndarray]:
    settings = get_settings()
    data = await _read_limited(file, settings.vision_max_upload_bytes)
    image = await asyncio.to_thread(decode_image, data, settings.vision_max_pixels)
    return _clean_filename(file.filename), image


async def _run_detection(
    detector: Detector, image: np.ndarray, conf: float | None
) -> tuple[list[Detection], float, int]:
    threshold = conf if conf is not None else get_settings().vision_conf
    started = time.perf_counter()
    detections = await asyncio.to_thread(detector.detect, image, threshold)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return detections, threshold, elapsed_ms


def _to_read(det: Detection) -> DetectionRead:
    return DetectionRead(
        class_id=det.class_id,
        label=det.label,
        confidence=round(det.confidence, 4),
        box={
            "x1": round(det.x1, 1),
            "y1": round(det.y1, 1),
            "x2": round(det.x2, 1),
            "y2": round(det.y2, 1),
        },
    )


@router.get("/status", response_model=VisionStatus)
async def vision_status(detector: Detector = Depends(get_detector)) -> dict:
    """Shows whether the model file exists and whether it is already loaded."""
    return detector.describe()


@router.post("/detect", response_model=DetectResponse)
async def detect_objects(
    file: UploadFile = File(...),
    conf: float | None = Query(default=None, ge=0.01, le=0.99),
    current_user: User = Depends(get_current_user),
    detector: Detector = Depends(get_detector),
) -> DetectResponse:
    """Find objects in an image. Returns labels, confidence and boxes as JSON."""
    name, image = await _load_image(file)
    detections, threshold, elapsed_ms = await _run_detection(detector, image, conf)
    height, width = image.shape[:2]
    logger.info(
        "Vision detect: user=%s objects=%s ms=%s", current_user.id, len(detections), elapsed_ms
    )
    return DetectResponse(
        filename=name,
        width=width,
        height=height,
        conf_threshold=threshold,
        count=len(detections),
        detections=[_to_read(d) for d in detections],
        elapsed_ms=elapsed_ms,
    )


@router.post("/annotate")
async def annotate_image(
    file: UploadFile = File(...),
    conf: float | None = Query(default=None, ge=0.01, le=0.99),
    detector: Detector = Depends(get_detector),
) -> Response:
    """Same as /detect, but returns the image (JPEG) with boxes drawn on it."""
    _, image = await _load_image(file)
    detections, _, _ = await _run_detection(detector, image, conf)
    drawn = await asyncio.to_thread(processing.draw_detections, image, detections)
    content = await asyncio.to_thread(encode_image, drawn, ".jpg")
    return Response(
        content=content,
        media_type="image/jpeg",
        headers={"X-Detection-Count": str(len(detections))},
    )


@router.post("/process")
async def process_image(
    file: UploadFile = File(...),
    op: ProcessOp = Query(description="grayscale, blur, edges or resize"),
    width: int = Query(default=640, ge=16, le=4000, description="Only for resize"),
    kernel: int = Query(default=9, ge=3, le=51, description="Only for blur, odd number"),
) -> Response:
    """Basic OpenCV image processing. Returns the result as a PNG image."""
    if op == ProcessOp.blur and kernel % 2 == 0:
        raise BadRequestError("kernel must be an odd number (3, 5, 7, ...)")
    _, image = await _load_image(file)
    result = await asyncio.to_thread(processing.apply_operation, image, op, width, kernel)
    content = await asyncio.to_thread(encode_image, result, ".png")
    return Response(content=content, media_type="image/png")