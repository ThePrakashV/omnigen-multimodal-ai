"""Voice activity detection and utterance cutting (Phase 19).

VadScorer gives a speech probability for one 32 ms frame. UtteranceSegmenter
turns a stream of frames into "speech_start", "speech_end" and "utterance"
(the audio of one spoken sentence, with a little audio from before it began).
"""

import logging
import math
import threading
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.core.exceptions import ServiceUnavailableError
from src.voice.audio import SAMPLE_RATE, pcm16_to_float32

logger = logging.getLogger("omnigen.voice")

FRAME_SAMPLES = 512  # Silero VAD at 16 kHz: 512 samples = 32 ms
FRAME_BYTES = FRAME_SAMPLES * 2  # 16-bit mono
FRAME_MS = FRAME_SAMPLES * 1000 / SAMPLE_RATE


class VadScorer(ABC):
    """Speech probability of one frame. One scorer per session (it keeps state)."""

    @abstractmethod
    def score(self, frame: np.ndarray) -> float:
        """frame: float32, exactly FRAME_SAMPLES samples. Returns 0.0 to 1.0."""

    @abstractmethod
    def reset(self) -> None:
        """Forget the audio heard so far."""


class SileroVadScorer(VadScorer):
    """Silero VAD on the CPU. The model loads on first use (about 170 ms, 10 MB)."""

    def __init__(self) -> None:
        self._model = None
        self._load_lock = threading.Lock()

    def _load(self):
        with self._load_lock:
            if self._model is None:
                try:
                    from silero_vad import load_silero_vad

                    logger.info("Loading Silero VAD")
                    self._model = load_silero_vad(onnx=False)
                except Exception as exc:
                    logger.exception("Silero VAD failed to load")
                    raise ServiceUnavailableError(
                        "Voice activity model could not be loaded"
                    ) from exc
        return self._model

    def score(self, frame: np.ndarray) -> float:
        if frame.shape != (FRAME_SAMPLES,):
            raise ValueError(f"VAD frame must have {FRAME_SAMPLES} samples")
        import torch

        model = self._load()
        with torch.no_grad():
            return float(model(torch.from_numpy(frame), SAMPLE_RATE).item())

    def reset(self) -> None:
        if self._model is not None:
            self._model.reset_states()


def _frames(milliseconds: float) -> int:
    return max(1, math.ceil(milliseconds / FRAME_MS))


@dataclass(frozen=True)
class SegmenterConfig:
    threshold: float = 0.6  # same default as Silero's VADIterator
    start_ms: int = 96  # speech must last this long before it counts
    end_silence_ms: int = 600  # this much silence ends the utterance
    pre_roll_ms: int = 256  # audio kept from before the speech began
    min_speech_ms: int = 250  # shorter sounds (clicks, coughs) are dropped
    max_utterance_s: float = 6.0  # hard limit, the utterance is cut here


class UtteranceSegmenter:
    """Feed one frame at a time with process(); it returns a list of (kind, audio)."""

    def __init__(self, vad: VadScorer, config: SegmenterConfig | None = None) -> None:
        self._vad = vad
        self._config = config or SegmenterConfig()
        cfg = self._config
        self._start_frames = _frames(cfg.start_ms)
        self._end_frames = _frames(cfg.end_silence_ms)
        self._min_frames = _frames(cfg.min_speech_ms)
        self._max_frames = max(
            1, math.ceil(cfg.max_utterance_s * SAMPLE_RATE / FRAME_SAMPLES)
        )
        self._pre_roll: deque[bytes] = deque(maxlen=_frames(cfg.pre_roll_ms))
        self._buffer: list[bytes] = []
        self._in_speech = False
        self._speech_run = 0
        self._speech_frames = 0
        self._silence_run = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def process(self, frame: bytes) -> list[tuple[str, bytes | None]]:
        if len(frame) != FRAME_BYTES:
            raise ValueError(f"frame must be {FRAME_BYTES} bytes")
        probability = self._vad.score(pcm16_to_float32(frame))
        is_speech = probability >= self._config.threshold
        out: list[tuple[str, bytes | None]] = []

        if not self._in_speech:
            self._pre_roll.append(frame)
            self._speech_run = self._speech_run + 1 if is_speech else 0
            if self._speech_run >= self._start_frames:
                self._in_speech = True
                self._buffer = list(self._pre_roll)
                self._pre_roll.clear()
                self._speech_frames = self._speech_run
                self._silence_run = 0
                out.append(("speech_start", None))
            return out

        self._buffer.append(frame)
        if is_speech:
            self._speech_frames += 1
            self._silence_run = 0
        else:
            self._silence_run += 1

        if self._silence_run >= self._end_frames or len(self._buffer) >= self._max_frames:
            out.append(("speech_end", None))
            if self._speech_frames >= self._min_frames:
                out.append(("utterance", b"".join(self._buffer)))
            self.reset()
        return out

    def reset(self) -> None:
        self._in_speech = False
        self._buffer = []
        self._pre_roll.clear()
        self._speech_run = 0
        self._speech_frames = 0
        self._silence_run = 0
        self._vad.reset()