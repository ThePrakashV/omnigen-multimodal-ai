import asyncio
import logging
import time

from fastapi import APIRouter, Depends, Response

from src.api.deps import get_current_user
from src.core.config import get_settings
from src.core.exceptions import BadRequestError
from src.models.user import User
from src.schemas.tts import SpeakRequest, TtsStatus, VoiceList
from src.voice.text_prep import prepare_text
from src.voice.tts_engine import TtsEngine, get_tts_engine

logger = logging.getLogger("omnigen.voice")

router = APIRouter(
    prefix="/tts", tags=["TTS"], dependencies=[Depends(get_current_user)]
)


@router.get("/status", response_model=TtsStatus)
async def tts_status(engine: TtsEngine = Depends(get_tts_engine)) -> dict:
    """Shows whether the voice files exist and which voice is loaded. Loads nothing."""
    return engine.describe()


@router.get("/voices", response_model=VoiceList)
async def tts_voices(engine: TtsEngine = Depends(get_tts_engine)) -> dict:
    """Voices found on disk (the .onnx and .onnx.json files must both exist)."""
    voices = await asyncio.to_thread(engine.list_voices)
    return {"default_voice": engine.default_voice, "voices": voices}


@router.post(
    "/speak",
    responses={200: {"content": {"audio/wav": {}}, "description": "WAV audio"}},
)
async def speak(
    payload: SpeakRequest,
    current_user: User = Depends(get_current_user),
    engine: TtsEngine = Depends(get_tts_engine),
) -> Response:
    """Convert text to speech. Markdown and code blocks are removed before speaking."""
    text = prepare_text(payload.text)
    if not text:
        raise BadRequestError("Nothing to speak after removing formatting")
    limit = get_settings().tts_max_chars
    if len(text) > limit:
        raise BadRequestError(f"Text is too long (limit {limit} characters)")

    started = time.perf_counter()
    audio = await asyncio.to_thread(
        engine.synthesize, text, payload.voice, payload.speed, payload.volume
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    # The text itself is never logged (privacy), only its length
    logger.info(
        "TTS speak: user=%s chars=%s voice=%s audio_seconds=%.1f ms=%s",
        current_user.id,
        len(text),
        audio.voice,
        audio.duration_seconds,
        elapsed_ms,
    )
    return Response(
        content=audio.wav,
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'inline; filename="speech.wav"',
            "Cache-Control": "no-store",
        },
    )