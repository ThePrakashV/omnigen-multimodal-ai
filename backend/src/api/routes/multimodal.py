import asyncio
import logging
import time

import numpy as np
from fastapi import APIRouter, Depends, File, Form, Query, UploadFile

from src.api.deps import get_current_user
from src.core.config import get_settings
from src.core.exceptions import BadRequestError
from src.models.user import User
from src.multimodal import crossmodal, qa, service
from src.multimodal import scene as sc
from src.multimodal import video
from src.multimodal.errors import MultimodalInputError
from src.multimodal.uploads import clean_filename, read_limited
from src.schemas.multimodal import (
    AudioImageAskResponse,
    AudioImageCheckResponse,
    ImageAnalyzeResponse,
    ImageAskResponse,
    MultimodalStatus,
    VideoAnalyzeResponse,
)
from src.speech.transcriber import Transcriber, Transcription, get_transcriber
from src.vision.detector import Detection, Detector, get_detector
from src.vision.image_io import decode_image

logger = logging.getLogger("omnigen.multimodal")

router = APIRouter(
    prefix="/multimodal", tags=["Multimodal"], dependencies=[Depends(get_current_user)]
)


async def _load_image(file: UploadFile) -> tuple[str, np.ndarray]:
    """Read the upload (size limit) and decode it (pixel limit)."""
    settings = get_settings()
    data = await read_limited(file, settings.vision_max_upload_bytes)
    image: np.ndarray = await asyncio.to_thread(decode_image, data, settings.vision_max_pixels)
    return clean_filename(file.filename), image


async def _run_detector(
    image: np.ndarray, conf: float | None, detector: Detector
) -> tuple[list[Detection], float, int]:
    """Run YOLO once. Returns detections, the threshold used and the time in ms."""
    threshold = conf if conf is not None else get_settings().vision_conf
    started = time.perf_counter()
    detections = await asyncio.to_thread(detector.detect, image, threshold)
    return detections, threshold, int((time.perf_counter() - started) * 1000)


async def _detect_upload(
    file: UploadFile, conf: float | None, detector: Detector
) -> tuple[str, int, int, list[Detection], float, int]:
    """Read and decode the upload, run YOLO once. Returns the facts the scene needs."""
    name, image = await _load_image(file)
    height, width = image.shape[:2]
    detections, threshold, elapsed_ms = await _run_detector(image, conf, detector)
    return name, width, height, detections, threshold, elapsed_ms


async def _transcribe_upload(
    audio: UploadFile, language: str | None, transcriber: Transcriber
) -> tuple[str, Transcription, str, int]:
    """Read the audio (size limit) and run Whisper. Returns name, result, transcript, ms."""
    data = await read_limited(audio, crossmodal.MAX_AUDIO_BYTES)
    if not data:
        raise BadRequestError("The audio file is empty")
    started = time.perf_counter()
    speech = await asyncio.to_thread(transcriber.transcribe, data, language)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    transcript = " ".join(segment.text for segment in speech.segments).strip()
    if not transcript:
        raise BadRequestError("No speech was detected in the audio.")
    return clean_filename(audio.filename), speech, transcript, elapsed_ms


@router.get("/status", response_model=MultimodalStatus)
async def multimodal_status(detector: Detector = Depends(get_detector)) -> dict:
    """What is available in Phase 22 right now. Never loads a model."""
    settings = get_settings()
    return {
        "vision": detector.describe(),
        "features": {
            "image_scene": True,
            "image_question_rules": True,
            "video": True,
            "audio_image": True,
            "vision_language_model": False,
        },
        "limits": {
            "max_upload_bytes": settings.vision_max_upload_bytes,
            "max_pixels": settings.vision_max_pixels,
            "max_objects": sc.MAX_OBJECTS,
            "max_question_chars": qa.MAX_QUESTION_CHARS,
            "max_video_bytes": video.MAX_VIDEO_BYTES,
            "max_video_seconds": int(video.MAX_DURATION_SECONDS),
            "max_sampled_frames": video.MAX_SAMPLED_FRAMES,
            "video_job_deadline_seconds": int(video.JOB_DEADLINE_SECONDS),
            "max_audio_bytes": crossmodal.MAX_AUDIO_BYTES,
        },
        "notes": [
            "Scene and question answering use only YOLO detections (80 everyday classes).",
            "Video analyses sampled frames only, with per-frame counts and no tracking.",
            "Audio+image: speech (Whisper) is matched to detections, English words only.",
            "The vision-language model is not built yet.",
        ],
    }


@router.post("/image/analyze", response_model=ImageAnalyzeResponse)
async def analyze_image(
    file: UploadFile = File(...),
    conf: float | None = Query(default=None, ge=0.01, le=0.99),
    current_user: User = Depends(get_current_user),
    detector: Detector = Depends(get_detector),
) -> ImageAnalyzeResponse:
    """Image -> objects, counts, positions and relations (a scene description)."""
    name, width, height, detections, threshold, elapsed_ms = await _detect_upload(
        file, conf, detector
    )
    try:
        scene = service.analyze(detections, width, height)
    except MultimodalInputError as exc:
        raise BadRequestError(str(exc)) from exc
    logger.info(
        "Scene analyze: user=%s objects=%s ms=%s", current_user.id, scene["object_count"], elapsed_ms
    )
    return ImageAnalyzeResponse(
        filename=name, conf_threshold=threshold, scene=scene, elapsed_ms=elapsed_ms
    )


@router.post("/image/ask", response_model=ImageAskResponse)
async def ask_about_image(
    file: UploadFile = File(...),
    question: str = Form(..., max_length=qa.MAX_QUESTION_CHARS),
    conf: float | None = Query(default=None, ge=0.01, le=0.99),
    current_user: User = Depends(get_current_user),
    detector: Detector = Depends(get_detector),
) -> ImageAskResponse:
    """Image + question -> answer from the detections (rules only, no language model)."""
    text = question.strip()
    if not text:
        raise BadRequestError("The question is empty")
    name, width, height, detections, threshold, elapsed_ms = await _detect_upload(
        file, conf, detector
    )
    try:
        result = service.ask(detections, width, height, text)
    except MultimodalInputError as exc:
        raise BadRequestError(str(exc)) from exc
    logger.info(
        "Scene ask: user=%s kind=%s objects=%s ms=%s",
        current_user.id,
        result["answer"]["kind"],
        result["object_count"],
        elapsed_ms,
    )
    return ImageAskResponse(
        filename=name,
        question=text,
        conf_threshold=threshold,
        answer=result["answer"],
        summary=result["summary"],
        object_count=result["object_count"],
        elapsed_ms=elapsed_ms,
    )


@router.post("/video/analyze", response_model=VideoAnalyzeResponse)
async def analyze_video(
    file: UploadFile = File(...),
    every_seconds: float = Query(default=video.DEFAULT_EVERY_SECONDS, ge=0.25, le=10.0),
    max_frames: int = Query(default=video.DEFAULT_MAX_FRAMES, ge=1, le=video.MAX_SAMPLED_FRAMES),
    conf: float | None = Query(default=None, ge=0.01, le=0.99),
    current_user: User = Depends(get_current_user),
    detector: Detector = Depends(get_detector),
) -> VideoAnalyzeResponse:
    """Video -> object timeline from sampled frames (not every frame, no tracking)."""
    data = await read_limited(file, video.MAX_VIDEO_BYTES)
    threshold = conf if conf is not None else get_settings().vision_conf
    try:
        result = await asyncio.to_thread(
            video.analyze_video_bytes,
            data,
            lambda frame: detector.detect(frame, threshold),
            every_seconds,
            max_frames,
        )
    except MultimodalInputError as exc:
        raise BadRequestError(str(exc)) from exc
    logger.info(
        "Video analyze: user=%s frames=%s labels=%s total_ms=%s truncated=%s",
        current_user.id,
        result["sampling"]["frames_analyzed"],
        len(result["labels"]),
        result["timing"]["total_ms"],
        result["truncated"],
    )
    return VideoAnalyzeResponse(
        filename=clean_filename(file.filename), conf_threshold=threshold, **result
    )


@router.post("/audio-image/ask", response_model=AudioImageAskResponse)
async def ask_image_by_voice(
    image: UploadFile = File(...),
    audio: UploadFile = File(...),
    language: str | None = Query(default=None, pattern="^[a-z]{2,3}$"),
    conf: float | None = Query(default=None, ge=0.01, le=0.99),
    current_user: User = Depends(get_current_user),
    detector: Detector = Depends(get_detector),
    transcriber: Transcriber = Depends(get_transcriber),
) -> AudioImageAskResponse:
    """Photo + spoken question -> answer (Whisper -> text -> rule-based question answering)."""
    image_name, frame = await _load_image(image)  # cheap checks first
    audio_name, speech, transcript, transcribe_ms = await _transcribe_upload(
        audio, language, transcriber
    )
    height, width = frame.shape[:2]
    detections, threshold, detect_ms = await _run_detector(frame, conf, detector)
    try:
        result = service.ask_by_voice(detections, width, height, transcript)
    except MultimodalInputError as exc:
        raise BadRequestError(str(exc)) from exc
    logger.info(
        "Voice ask: user=%s kind=%s audio_s=%.1f transcribe_ms=%s detect_ms=%s",
        current_user.id,
        result["answer"]["kind"],
        speech.duration,
        transcribe_ms,
        detect_ms,
    )
    return AudioImageAskResponse(
        image_filename=image_name,
        audio_filename=audio_name,
        language=speech.language,
        language_probability=round(speech.language_probability, 4),
        audio_seconds=round(speech.duration, 2),
        transcript=transcript,
        question=result["question"],
        conf_threshold=threshold,
        answer=result["answer"],
        summary=result["summary"],
        object_count=result["object_count"],
        timing={"transcribe_ms": transcribe_ms, "detect_ms": detect_ms},
        notes=crossmodal.language_notes(speech.language),
    )


@router.post("/audio-image/check", response_model=AudioImageCheckResponse)
async def check_voice_against_image(
    image: UploadFile = File(...),
    audio: UploadFile = File(...),
    language: str | None = Query(default=None, pattern="^[a-z]{2,3}$"),
    conf: float | None = Query(default=None, ge=0.01, le=0.99),
    current_user: User = Depends(get_current_user),
    detector: Detector = Depends(get_detector),
    transcriber: Transcriber = Depends(get_transcriber),
) -> AudioImageCheckResponse:
    """Photo + spoken description -> which spoken objects match the detections."""
    image_name, frame = await _load_image(image)
    audio_name, speech, transcript, transcribe_ms = await _transcribe_upload(
        audio, language, transcriber
    )
    height, width = frame.shape[:2]
    detections, threshold, detect_ms = await _run_detector(frame, conf, detector)
    try:
        result = service.check_description(detections, width, height, transcript)
    except MultimodalInputError as exc:
        raise BadRequestError(str(exc)) from exc
    logger.info(
        "Voice check: user=%s mentions=%s audio_s=%.1f transcribe_ms=%s detect_ms=%s",
        current_user.id,
        len(result["mentions"]),
        speech.duration,
        transcribe_ms,
        detect_ms,
    )
    return AudioImageCheckResponse(
        image_filename=image_name,
        audio_filename=audio_name,
        language=speech.language,
        language_probability=round(speech.language_probability, 4),
        audio_seconds=round(speech.duration, 2),
        transcript=transcript,
        conf_threshold=threshold,
        mentions=result["mentions"],
        comparison=result["comparison"],
        scene=result["scene"],
        timing={"transcribe_ms": transcribe_ms, "detect_ms": detect_ms},
        notes=crossmodal.language_notes(speech.language),
        limitations=list(crossmodal.LIMITATIONS),
    )