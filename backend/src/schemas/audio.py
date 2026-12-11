from pydantic import BaseModel

from src.schemas.nlp import EntityRead
from src.schemas.speech import SegmentRead


class IntervalRead(BaseModel):
    start: float
    end: float


class AudioStatsRead(BaseModel):
    duration_seconds: float
    analysis_sample_rate: int
    rms_db: float
    peak_db: float
    silence_ratio: float
    speech_seconds: float
    speech_intervals: list[IntervalRead]


class AnalyzeAudioResponse(BaseModel):
    filename: str
    stats: AudioStatsRead
    elapsed_ms: int


class TranscriptRead(BaseModel):
    language: str
    language_probability: float
    text: str
    segments: list[SegmentRead]


class NlpSummary(BaseModel):
    sentence_count: int
    sentences: list[str]
    entities: list[EntityRead]
    entity_counts: dict[str, int]


class UnderstandResponse(BaseModel):
    filename: str
    audio: AudioStatsRead
    transcript: TranscriptRead
    nlp: NlpSummary
    elapsed_ms: int