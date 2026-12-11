from pydantic import BaseModel


class SegmentRead(BaseModel):
    start: float
    end: float
    text: str


class TranscribeResponse(BaseModel):
    filename: str
    language: str
    language_probability: float
    duration_seconds: float
    text: str
    segments: list[SegmentRead]
    elapsed_ms: int


class SpeechStatus(BaseModel):
    model_dir: str
    model_exists: bool
    loaded: bool