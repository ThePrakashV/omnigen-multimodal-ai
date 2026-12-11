"""Hands-free voice session: wake phrase, then one command (Phase 19).

No network, no model inside: the VAD is passed in and the transcription is done
by the caller. feed() returns events for the browser and, when a sentence has
been heard, a TranscribeRequest. The caller transcribes it and gives the text to
on_transcript(), which returns more events. Time is counted in audio samples, so
tests do not need a clock.
"""

from dataclasses import dataclass, field

from src.voice.audio import SAMPLE_RATE
from src.voice.vad import (
    FRAME_BYTES,
    FRAME_SAMPLES,
    SegmenterConfig,
    UtteranceSegmenter,
    VadScorer,
)
from src.voice.wake import DEFAULT_THRESHOLD, parse_utterance

IDLE = "idle"  # waiting for "Hey OmniGen"
ARMED = "armed"  # wake heard, the next sentence is the command

PURPOSE_WAKE = "wake"
PURPOSE_COMMAND = "command"


@dataclass(frozen=True)
class TranscribeRequest:
    pcm: bytes  # 16 kHz mono 16-bit PCM of one sentence
    purpose: str  # PURPOSE_WAKE or PURPOSE_COMMAND


@dataclass
class FeedResult:
    events: list[dict] = field(default_factory=list)
    request: TranscribeRequest | None = None


class VoiceSession:
    def __init__(
        self,
        vad: VadScorer,
        config: SegmenterConfig | None = None,
        wake_threshold: float = DEFAULT_THRESHOLD,
        armed_timeout_s: float = 6.0,
    ) -> None:
        self._segmenter = UtteranceSegmenter(vad, config)
        self._wake_threshold = wake_threshold
        self._armed_timeout_samples = int(armed_timeout_s * SAMPLE_RATE)
        self._pending = bytearray()
        self._samples = 0
        self._armed_until = 0
        self._state = IDLE

    @property
    def state(self) -> str:
        return self._state

    def feed(self, pcm: bytes) -> FeedResult:
        """Add raw PCM of any size. Stops after the first sentence; the rest waits."""
        result = FeedResult()
        self._pending += pcm
        while result.request is None and len(self._pending) >= FRAME_BYTES:
            frame = bytes(self._pending[:FRAME_BYTES])
            del self._pending[:FRAME_BYTES]
            self._samples += FRAME_SAMPLES
            for kind, audio in self._segmenter.process(frame):
                if kind == "utterance" and audio is not None:
                    purpose = PURPOSE_WAKE if self._state == IDLE else PURPOSE_COMMAND
                    result.request = TranscribeRequest(pcm=audio, purpose=purpose)
                else:
                    result.events.append({"type": kind})

        if (
            result.request is None
            and self._state == ARMED
            and not self._segmenter.in_speech
            and self._samples >= self._armed_until
        ):
            self._state = IDLE
            result.events.append({"type": "armed_timeout"})
        return result

    def on_transcript(self, purpose: str, text: str) -> list[dict]:
        """Decide what a transcribed sentence means."""
        text = text.strip()
        if purpose == PURPOSE_COMMAND:
            self._state = IDLE
            if not text:
                return [{"type": "command_empty"}]
            return [{"type": "command", "text": text}]

        wake = parse_utterance(text, self._wake_threshold)
        if not wake.is_wake:
            self._state = IDLE
            return [{"type": "no_wake"}]  # the text is not sent back (privacy)
        events: list[dict] = [{"type": "wake", "score": round(wake.score, 2)}]
        if wake.command:
            self._state = IDLE
            events.append({"type": "command", "text": wake.command})
        else:
            self._state = ARMED
            self._armed_until = self._samples + self._armed_timeout_samples
            events.append({"type": "armed"})
        return events

    def reset(self) -> None:
        self._segmenter.reset()
        self._pending.clear()
        self._state = IDLE