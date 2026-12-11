import numpy as np

from src.voice.session import ARMED, IDLE, VoiceSession
from src.voice.vad import (
    FRAME_BYTES,
    FRAME_SAMPLES,
    SegmenterConfig,
    SileroVadScorer,
    VadScorer,
)

LOUD = np.full(FRAME_SAMPLES, 16384, dtype="<i2").tobytes()
QUIET = bytes(FRAME_BYTES)


class FakeVad(VadScorer):
    """Loud frame = speech, quiet frame = silence. No model needed."""

    def score(self, frame):
        return 1.0 if float(np.max(np.abs(frame))) > 0.1 else 0.0

    def reset(self):
        pass


def frames(count: int, loud: bool) -> bytes:
    return (LOUD if loud else QUIET) * count


def sentence() -> bytes:
    return frames(20, True) + frames(25, False)


def types(events: list[dict]) -> list[str]:
    return [event["type"] for event in events]


def test_silence_gives_no_events():
    result = VoiceSession(FakeVad()).feed(frames(50, False))
    assert result.events == []
    assert result.request is None


def test_sentence_becomes_a_wake_request():
    result = VoiceSession(FakeVad()).feed(sentence())
    assert types(result.events) == ["speech_start", "speech_end"]
    assert result.request is not None
    assert result.request.purpose == "wake"


def test_short_noise_is_dropped():
    result = VoiceSession(FakeVad()).feed(frames(3, True) + frames(25, False))
    assert types(result.events) == ["speech_start", "speech_end"]
    assert result.request is None


def test_pre_roll_is_included():
    audio = frames(10, False) + frames(20, True) + frames(25, False)
    result = VoiceSession(FakeVad()).feed(audio)
    assert result.request is not None
    assert len(result.request.pcm) > 20 * FRAME_BYTES


def test_odd_sized_chunks_give_the_same_result():
    session = VoiceSession(FakeVad())
    data = frames(5, False) + sentence()
    events: list[str] = []
    requests = []
    for start in range(0, len(data), 1000):
        result = session.feed(data[start:start + 1000])
        events += types(result.events)
        if result.request is not None:
            requests.append(result.request)
    assert len(requests) == 1
    assert requests[0].purpose == "wake"
    assert events == ["speech_start", "speech_end"]


def test_long_speech_is_cut_at_the_limit():
    config = SegmenterConfig(max_utterance_s=1.0)
    result = VoiceSession(FakeVad(), config).feed(frames(60, True))
    assert result.request is not None
    assert len(result.request.pcm) == 32 * FRAME_BYTES


def test_wake_with_command_in_one_sentence():
    session = VoiceSession(FakeVad())
    events = session.on_transcript("wake", "Hey OmniGen, what time is it?")
    assert types(events) == ["wake", "command"]
    assert events[1]["text"] == "what time is it?"
    assert session.state == IDLE


def test_wake_alone_arms_then_next_sentence_is_the_command():
    session = VoiceSession(FakeVad())
    events = session.on_transcript("wake", "Hey OmniGen.")
    assert types(events) == ["wake", "armed"]
    assert session.state == ARMED

    result = session.feed(sentence())
    assert result.request is not None
    assert result.request.purpose == "command"

    events = session.on_transcript("command", "open the notes")
    assert events == [{"type": "command", "text": "open the notes"}]
    assert session.state == IDLE


def test_other_speech_is_ignored():
    session = VoiceSession(FakeVad())
    events = session.on_transcript("wake", "Hello, how are you?")
    assert events == [{"type": "no_wake"}]
    assert session.state == IDLE


def test_armed_state_times_out():
    session = VoiceSession(FakeVad(), armed_timeout_s=1.0)
    session.on_transcript("wake", "Hey OmniGen")
    assert session.state == ARMED
    result = session.feed(frames(40, False))
    assert {"type": "armed_timeout"} in result.events
    assert session.state == IDLE


def test_empty_command_is_reported():
    session = VoiceSession(FakeVad())
    session.on_transcript("wake", "Hey OmniGen")
    assert session.on_transcript("command", "   ") == [{"type": "command_empty"}]
    assert session.state == IDLE


def test_real_silero_scores_silence_low():
    probability = SileroVadScorer().score(np.zeros(FRAME_SAMPLES, dtype=np.float32))
    assert 0.0 <= probability < 0.5