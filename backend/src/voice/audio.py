"""Small audio helpers for Phase 19 (pure functions, no model)."""

import io
import wave

import numpy as np

SAMPLE_RATE = 16000  # Whisper and Silero VAD both want 16 kHz mono


def _even(pcm: bytes) -> bytes:
    """16-bit audio needs an even number of bytes: drop a stray last byte."""
    return pcm[: len(pcm) - (len(pcm) % 2)]


def pcm16_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Wrap raw 16-bit mono PCM in a WAV container (the Transcriber wants a file)."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(_even(pcm))
    return buffer.getvalue()


def pcm16_to_float32(pcm: bytes) -> np.ndarray:
    """Raw 16-bit little-endian PCM -> float32 samples between -1.0 and 1.0."""
    return np.frombuffer(_even(pcm), dtype="<i2").astype(np.float32) / 32768.0


def duration_seconds(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> float:
    return len(_even(pcm)) / 2 / sample_rate