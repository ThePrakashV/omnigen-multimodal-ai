import asyncio
import logging
import time

from fastapi import APIRouter, Depends, File, Query, UploadFile

from src.api.deps import get_current_user
from src.core.exceptions import BadRequestError
from src.models.user import User
from src.schemas.speech import SegmentRead, SpeechStatus, TranscribeResponse
from src.speech.audio_io import clean_filename, read_limited
from src.speech.transcriber import Transcriber, get_transcriber

logger = logging.getLogger("omnigen.speech")

MAX_AUDIO_BYTES = 25 * 1024 * 1024

router = APIRouter(
    prefix="/speech", tags=["Speech"], dependencies=[Depends(get_current_user)]
)


@router.get("/status", response_model=SpeechStatus)
async def speech_status(transcriber: Transcriber = Depends(get_transcriber)) -> dict:
    """Shows whether the model files exist and whether the model is already loaded."""
    return transcriber.describe()


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str | None = Query(
        default=None,
        pattern="^[a-z]{2,3}$",
        description="Language code like en or ta. Leave empty for auto-detect.",
    ),
    current_user: User = Depends(get_current_user),
    transcriber: Transcriber = Depends(get_transcriber),
) -> TranscribeResponse:
    """Convert an audio file (wav, mp3, m4a, ogg, flac) to text."""
    data = await read_limited(file, MAX_AUDIO_BYTES)
    if not data:
        raise BadRequestError("File is empty")

    started = time.perf_counter()
    result = await asyncio.to_thread(transcriber.transcribe, data, language)
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    logger.info(
        "Speech transcribe: user=%s audio_seconds=%.1f segments=%s ms=%s",
        current_user.id,
        result.duration,
        len(result.segments),
        elapsed_ms,
    )
    return TranscribeResponse(
        filename=clean_filename(file.filename),
        language=result.language,
        language_probability=round(result.language_probability, 4),
        duration_seconds=round(result.duration, 2),
        text=" ".join(s.text for s in result.segments),
        segments=[
            SegmentRead(start=round(s.start, 2), end=round(s.end, 2), text=s.text)
            for s in result.segments
        ],
        elapsed_ms=elapsed_ms,
    )