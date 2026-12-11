import io
import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.core.exceptions import BadRequestError, ServiceUnavailableError
from src.speech.transcriber import MAX_AUDIO_SECONDS

logger = logging.getLogger("omnigen.speech")

SAMPLE_RATE = 16000  # decoded to 16 kHz mono, the same rate Whisper uses
TOP_DB = 30  # anything more than 30 dB below the loudest part counts as silence
MAX_INTERVALS = 100  # keep the JSON response small for long, choppy audio


@dataclass(frozen=True)
class AudioStats:
    duration: float
    sample_rate: int
    rms_db: float
    peak_db: float
    silence_ratio: float
    speech_seconds: float
    intervals: list[tuple[float, float]]


class AudioAnalyzer(ABC):
    """Common interface, so routes and tests do not depend on librosa directly."""

    @abstractmethod
    def analyze(self, data: bytes) -> AudioStats:
        """Blocking call (CPU work). Routes run it in a worker thread."""


def _to_db(value: float) -> float:
    return round(20.0 * math.log10(max(value, 1e-10)), 2)


class LibrosaAnalyzer(AudioAnalyzer):
    @staticmethod
    def _decode(data: bytes):
        try:
            from faster_whisper.audio import decode_audio

            samples = decode_audio(io.BytesIO(data), sampling_rate=SAMPLE_RATE)
        except Exception as exc:
            logger.warning("Audio could not be decoded: %s", type(exc).__name__)
            raise BadRequestError(
                "Could not process this audio (unsupported or corrupted file)"
            ) from exc
        if samples.size == 0:
            raise BadRequestError("Audio has no samples")
        return samples

    def analyze(self, data: bytes) -> AudioStats:
        samples = self._decode(data)
        duration = samples.size / SAMPLE_RATE
        if duration > MAX_AUDIO_SECONDS:
            raise BadRequestError(f"Audio is too long (limit {MAX_AUDIO_SECONDS} seconds)")

        try:
            import librosa
            import numpy as np

            peak = float(np.max(np.abs(samples)))
            rms = float(np.sqrt(np.mean(np.square(samples))))
            if peak < 1e-6:
                raw_intervals = []  # digital silence: nothing to split
            else:
                raw_intervals = librosa.effects.split(samples, top_db=TOP_DB)
            intervals = [
                (round(float(start) / SAMPLE_RATE, 2), round(float(end) / SAMPLE_RATE, 2))
                for start, end in raw_intervals
            ]
        except Exception as exc:
            logger.exception("Audio analysis failed")
            raise ServiceUnavailableError("Audio analysis failed") from exc

        speech_seconds = min(sum(end - start for start, end in intervals), duration)
        silence_ratio = max(0.0, 1.0 - speech_seconds / duration)
        return AudioStats(
            duration=round(duration, 2),
            sample_rate=SAMPLE_RATE,
            rms_db=_to_db(rms),
            peak_db=_to_db(peak),
            silence_ratio=round(silence_ratio, 3),
            speech_seconds=round(speech_seconds, 2),
            intervals=intervals[:MAX_INTERVALS],
        )


_analyzer: AudioAnalyzer | None = None


def get_analyzer() -> AudioAnalyzer:
    """FastAPI dependency. Creates the analyzer once and reuses it."""
    global _analyzer
    if _analyzer is None:
        _analyzer = LibrosaAnalyzer()
    return _analyzer