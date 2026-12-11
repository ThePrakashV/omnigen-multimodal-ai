import io
import json
import logging
import threading
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from src.core.config import get_settings
from src.core.exceptions import (
    BadRequestError,
    ConflictError,
    NotFoundError,
    OmniGenError,
    ServiceUnavailableError,
)

logger = logging.getLogger("omnigen.voice")


@dataclass(frozen=True)
class SpeechAudio:
    wav: bytes
    sample_rate: int
    duration_seconds: float
    voice: str


class TtsEngine(ABC):
    """Common interface, so routes and tests do not depend on Piper directly."""

    @property
    @abstractmethod
    def default_voice(self) -> str:
        """Name of the voice used when the request does not choose one."""

    @abstractmethod
    def describe(self) -> dict:
        """Small status dict for GET /tts/status. Must never load a voice."""

    @abstractmethod
    def list_voices(self) -> list[dict]:
        """Voices found on disk. Must never load a voice."""

    @abstractmethod
    def synthesize(
        self, text: str, voice: str | None, speed: float, volume: float
    ) -> SpeechAudio:
        """Blocking call (CPU heavy). Routes run it in a worker thread."""


def _base_length_scale(voice) -> float:
    """The voice's own speaking pace (1.0 if the voice does not say)."""
    config = getattr(voice, "config", None)
    try:
        value = float(getattr(config, "length_scale", None))
    except (TypeError, ValueError):
        return 1.0
    return value if value > 0 else 1.0


class PiperTtsEngine(TtsEngine):
    def __init__(
        self, voice_dir: str | None = None, default_voice: str | None = None
    ) -> None:
        if voice_dir is None or default_voice is None:
            settings = get_settings()
            voice_dir = voice_dir if voice_dir is not None else settings.tts_voice_dir
            default_voice = (
                default_voice if default_voice is not None else settings.tts_default_voice
            )
        self._dir_text = voice_dir
        self._dir = Path(voice_dir)
        self._default = default_voice
        self._voice = None
        self._voice_name: str | None = None
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()

    @property
    def default_voice(self) -> str:
        return self._default

    def _names(self) -> list[str]:
        """A voice counts only if both the .onnx and the .onnx.json file exist."""
        if not self._dir.is_dir():
            return []
        names = []
        for model in sorted(self._dir.glob("*.onnx")):
            if model.with_name(model.name + ".json").is_file():
                names.append(model.stem)
        return names

    def _info(self, name: str) -> dict:
        sample_rate = None
        speakers = None
        try:
            data = json.loads(
                (self._dir / f"{name}.onnx.json").read_text(encoding="utf-8")
            )
            sample_rate = int(data["audio"]["sample_rate"])
            speakers = int(data.get("num_speakers", 1))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return {
            "name": name,
            "language": name.split("-")[0],
            "sample_rate": sample_rate,
            "speakers": speakers,
        }

    def describe(self) -> dict:
        names = self._names()
        return {
            "voice_dir": self._dir_text,
            "default_voice": self._default,
            "default_voice_exists": self._default in names,
            "voices_found": len(names),
            "loaded_voice": self._voice_name,
        }

    def list_voices(self) -> list[dict]:
        return [self._info(name) for name in self._names()]

    def _load(self, name: str):
        """Load a voice on first use. Only one voice stays in memory at a time."""
        with self._load_lock:
            if self._voice is not None and self._voice_name == name:
                return self._voice
            try:
                from piper import PiperVoice

                logger.info("Loading TTS voice: %s", name)
                self._voice = PiperVoice.load(
                    self._dir / f"{name}.onnx",
                    config_path=self._dir / f"{name}.onnx.json",
                )
                self._voice_name = name
            except Exception as exc:
                self._voice = None
                self._voice_name = None
                logger.exception("TTS voice failed to load")
                raise ServiceUnavailableError("Voice could not be loaded") from exc
            return self._voice

    def synthesize(
        self, text: str, voice: str | None, speed: float, volume: float
    ) -> SpeechAudio:
        name = voice or self._default
        if name not in self._names():
            if voice is None:
                raise ServiceUnavailableError(f"Voice model not found: {name}")
            raise NotFoundError("Voice not found")

        piper_voice = self._load(name)

        # One synthesis at a time: a CPU-only laptop cannot run two nicely
        if not self._run_lock.acquire(blocking=False):
            raise ConflictError("Speech engine is busy. Try again in a moment.")
        try:
            try:
                from piper import SynthesisConfig

                config = SynthesisConfig(
                    length_scale=_base_length_scale(piper_voice) / speed,
                    volume=volume,
                )
                buffer = io.BytesIO()
                with wave.open(buffer, "wb") as wav_file:
                    piper_voice.synthesize_wav(text, wav_file, syn_config=config)
                data = buffer.getvalue()
                with wave.open(io.BytesIO(data), "rb") as reader:
                    sample_rate = reader.getframerate()
                    frames = reader.getnframes()
            except OmniGenError:
                raise
            except Exception as exc:
                logger.exception("Speech synthesis failed")
                raise ServiceUnavailableError("Speech synthesis failed") from exc
        finally:
            self._run_lock.release()

        duration = frames / sample_rate if sample_rate else 0.0
        if duration <= 0:
            raise BadRequestError("Nothing could be spoken from this text")
        return SpeechAudio(
            wav=data,
            sample_rate=sample_rate,
            duration_seconds=duration,
            voice=name,
        )


_engine: TtsEngine | None = None


def get_tts_engine() -> TtsEngine:
    """FastAPI dependency. Creates the (still unloaded) engine once and reuses it."""
    global _engine
    if _engine is None:
        _engine = PiperTtsEngine()
    return _engine