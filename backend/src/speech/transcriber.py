import io
import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from src.core.exceptions import BadRequestError, ConflictError, ServiceUnavailableError

logger = logging.getLogger("omnigen.speech")

# Relative to the folder you start the server from (omnigen\backend).
DEFAULT_MODEL_DIR = "models/whisper-base"
COMPUTE_TYPE = "int8"  # light on CPU and RAM
BEAM_SIZE = 1  # greedy decoding: fastest on a CPU-only laptop
MAX_AUDIO_SECONDS = 300


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcription:
    language: str
    language_probability: float
    duration: float
    segments: list[Segment]


class Transcriber(ABC):
    """Common interface, so routes and tests do not depend on faster-whisper directly."""

    @abstractmethod
    def transcribe(
        self, data: bytes, language: str | None, initial_prompt: str | None = None
    ) -> Transcription:
        """Blocking call (CPU heavy). Routes run it in a worker thread.

        initial_prompt (Phase 19) is an optional hint text, for example the wake
        phrase, so unusual words like OmniGen are spelled correctly.
        """

    @abstractmethod
    def describe(self) -> dict:
        """Small status dict for GET /speech/status. Must never load the model."""


class WhisperTranscriber(Transcriber):
    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR) -> None:
        self._dir_text = model_dir
        self._dir = Path(model_dir)
        self._model = None
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()

    def _model_exists(self) -> bool:
        return self._dir.is_dir() and (self._dir / "model.bin").is_file()

    def describe(self) -> dict:
        return {
            "model_dir": self._dir_text,
            "model_exists": self._model_exists(),
            "loaded": self._model is not None,
        }

    def _load(self):
        """Load the model on first use. Weights are never downloaded at request time."""
        with self._load_lock:
            if self._model is None:
                if not self._model_exists():
                    raise ServiceUnavailableError(
                        f"Speech model not found: {self._dir_text}"
                    )
                try:
                    from faster_whisper import WhisperModel

                    logger.info("Loading speech model: %s", self._dir_text)
                    self._model = WhisperModel(
                        str(self._dir), device="cpu", compute_type=COMPUTE_TYPE
                    )
                except Exception as exc:
                    logger.exception("Speech model failed to load")
                    raise ServiceUnavailableError(
                        "Speech model could not be loaded"
                    ) from exc
        return self._model

    def transcribe(
        self, data: bytes, language: str | None, initial_prompt: str | None = None
    ) -> Transcription:
        model = self._load()

        # One transcription at a time: a CPU-only laptop cannot run two nicely
        if not self._run_lock.acquire(blocking=False):
            raise ConflictError("Speech engine is busy. Try again in a moment.")
        try:
            try:
                # Decoding the audio happens here, so a bad file fails here
                segments, info = model.transcribe(
                    io.BytesIO(data),
                    language=language,
                    beam_size=BEAM_SIZE,
                    vad_filter=True,
                    initial_prompt=initial_prompt,
                )
            except Exception as exc:
                logger.exception("Audio could not be processed")
                raise BadRequestError(
                    "Could not process this audio (unsupported file or invalid language)"
                ) from exc

            if info.duration > MAX_AUDIO_SECONDS:
                raise BadRequestError(
                    f"Audio is too long (limit {MAX_AUDIO_SECONDS} seconds)"
                )

            try:
                items = [
                    Segment(start=float(s.start), end=float(s.end), text=s.text.strip())
                    for s in segments
                    if s.text.strip()
                ]
            except Exception as exc:
                logger.exception("Transcription failed")
                raise ServiceUnavailableError("Transcription failed") from exc
        finally:
            self._run_lock.release()

        return Transcription(
            language=str(info.language),
            language_probability=float(info.language_probability),
            duration=float(info.duration),
            segments=items,
        )


_transcriber: Transcriber | None = None


def get_transcriber() -> Transcriber:
    """FastAPI dependency. Creates the (still unloaded) transcriber once and reuses it."""
    global _transcriber
    if _transcriber is None:
        _transcriber = WhisperTranscriber()
    return _transcriber