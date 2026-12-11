import asyncio
import logging
import time
from collections import Counter

from fastapi import APIRouter, Depends, File, Query, UploadFile

from src.api.deps import get_current_user
from src.core.exceptions import BadRequestError
from src.models.user import User
from src.nlp.engine import NlpEngine, get_engine
from src.schemas.audio import (
    AnalyzeAudioResponse,
    AudioStatsRead,
    IntervalRead,
    NlpSummary,
    TranscriptRead,
    UnderstandResponse,
)
from src.schemas.nlp import MAX_TEXT_CHARS, EntityRead
from src.schemas.speech import SegmentRead
from src.speech.analyzer import AudioAnalyzer, AudioStats, get_analyzer
from src.speech.audio_io import clean_filename, read_limited
from src.speech.transcriber import Transcriber, get_transcriber

logger = logging.getLogger("omnigen.speech")

MAX_AUDIO_BYTES = 25 * 1024 * 1024

router = APIRouter(
    prefix="/audio", tags=["Audio"], dependencies=[Depends(get_current_user)]
)


async def _load(file: UploadFile) -> tuple[str, bytes]:
    data = await read_limited(file, MAX_AUDIO_BYTES)
    if not data:
        raise BadRequestError("File is empty")
    return clean_filename(file.filename), data


def _stats_read(stats: AudioStats) -> AudioStatsRead:
    return AudioStatsRead(
        duration_seconds=stats.duration,
        analysis_sample_rate=stats.sample_rate,
        rms_db=stats.rms_db,
        peak_db=stats.peak_db,
        silence_ratio=stats.silence_ratio,
        speech_seconds=stats.speech_seconds,
        speech_intervals=[IntervalRead(start=s, end=e) for s, e in stats.intervals],
    )


@router.post("/analyze", response_model=AnalyzeAudioResponse)
async def analyze_audio(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    analyzer: AudioAnalyzer = Depends(get_analyzer),
) -> AnalyzeAudioResponse:
    """Measure an audio file: length, loudness, silence and where the speech is."""
    name, data = await _load(file)
    started = time.perf_counter()
    stats = await asyncio.to_thread(analyzer.analyze, data)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "Audio analyze: user=%s seconds=%.1f ms=%s", current_user.id, stats.duration, elapsed_ms
    )
    return AnalyzeAudioResponse(
        filename=name, stats=_stats_read(stats), elapsed_ms=elapsed_ms
    )


@router.post("/understand", response_model=UnderstandResponse)
async def understand_audio(
    file: UploadFile = File(...),
    language: str | None = Query(
        default=None,
        pattern="^[a-z]{2,3}$",
        description="Language code like en or ta. Leave empty for auto-detect.",
    ),
    current_user: User = Depends(get_current_user),
    analyzer: AudioAnalyzer = Depends(get_analyzer),
    transcriber: Transcriber = Depends(get_transcriber),
    engine: NlpEngine = Depends(get_engine),
) -> UnderstandResponse:
    """Audio in, insight out: measurements + transcript + names, places and dates."""
    name, data = await _load(file)
    started = time.perf_counter()

    # Transcription first: if the speech engine is busy we fail fast with 409
    transcript = await asyncio.to_thread(transcriber.transcribe, data, language)
    stats = await asyncio.to_thread(analyzer.analyze, data)

    text = " ".join(s.text for s in transcript.segments)
    if text:
        analysis = await asyncio.to_thread(engine.analyze, text[:MAX_TEXT_CHARS])
        nlp = NlpSummary(
            sentence_count=len(analysis.sentences),
            sentences=analysis.sentences,
            entities=[
                EntityRead(text=e.text, label=e.label, start=e.start, end=e.end)
                for e in analysis.entities
            ],
            entity_counts=dict(Counter(e.label for e in analysis.entities)),
        )
    else:
        nlp = NlpSummary(sentence_count=0, sentences=[], entities=[], entity_counts={})

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "Audio understand: user=%s seconds=%.1f entities=%s ms=%s",
        current_user.id,
        stats.duration,
        len(nlp.entities),
        elapsed_ms,
    )
    return UnderstandResponse(
        filename=name,
        audio=_stats_read(stats),
        transcript=TranscriptRead(
            language=transcript.language,
            language_probability=round(transcript.language_probability, 4),
            text=text,
            segments=[
                SegmentRead(start=round(s.start, 2), end=round(s.end, 2), text=s.text)
                for s in transcript.segments
            ],
        ),
        nlp=nlp,
        elapsed_ms=elapsed_ms,
    )