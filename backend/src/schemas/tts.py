from pydantic import BaseModel, Field


class SpeakRequest(BaseModel):
    # The route also enforces TTS_MAX_CHARS after Markdown is removed
    text: str = Field(min_length=1, max_length=20000)
    voice: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_\-]{1,80}$",
        description="Voice name from GET /tts/voices. Empty = default voice.",
    )
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="1.0 = normal")
    volume: float = Field(default=1.0, ge=0.1, le=2.0, description="1.0 = normal")


class VoiceRead(BaseModel):
    name: str
    language: str
    sample_rate: int | None = None
    speakers: int | None = None


class VoiceList(BaseModel):
    default_voice: str
    voices: list[VoiceRead]


class TtsStatus(BaseModel):
    voice_dir: str
    default_voice: str
    default_voice_exists: bool
    voices_found: int
    loaded_voice: str | None = None