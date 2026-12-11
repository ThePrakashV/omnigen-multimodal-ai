import io
import wave

import numpy as np
import pytest

from src.voice.audio import (
    SAMPLE_RATE,
    duration_seconds,
    pcm16_to_float32,
    pcm16_to_wav,
)
from src.voice.wake import is_wake, parse_utterance


@pytest.mark.parametrize(
    "text",
    [
        "Hey OmniGen.",
        "hey omni gen",
        "Hey OmniGen, what time is it?",
        "Hey Omnijen",
    ],
)
def test_wake_phrase_is_detected(text):
    assert parse_utterance(text).is_wake is True


@pytest.mark.parametrize(
    "text",
    [
        "Hello, how are you?",
        "Hey, open the window.",
        "I like Omni Channel Marketing.",
        "",
    ],
)
def test_other_speech_is_not_wake(text):
    result = parse_utterance(text)
    assert result.is_wake is False
    assert result.command == ""


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hey OmniGen, what time is it?", "what time is it?"),
        ("Hey OmniGen.", ""),
        ("ok hey omnigen open notes", "open notes"),
    ],
)
def test_command_after_wake_phrase(text, expected):
    result = parse_utterance(text)
    assert result.is_wake is True
    assert result.command == expected


def test_threshold_is_respected():
    assert is_wake("Hey OmniGen", threshold=1.01) is False


def test_pcm16_to_wav_roundtrip():
    pcm = np.arange(100, dtype="<i2").tobytes()
    data = pcm16_to_wav(pcm)
    assert data.startswith(b"RIFF")
    with wave.open(io.BytesIO(data), "rb") as wav:
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getnframes() == 100
        assert wav.readframes(100) == pcm


def test_pcm16_to_wav_empty_audio():
    with wave.open(io.BytesIO(pcm16_to_wav(b"")), "rb") as wav:
        assert wav.getnframes() == 0


def test_pcm16_to_float32_range():
    pcm = np.array([0, 16384, -32768], dtype="<i2").tobytes()
    np.testing.assert_allclose(pcm16_to_float32(pcm), [0.0, 0.5, -1.0])


def test_odd_byte_count_is_trimmed():
    pcm = b"\x01\x00\x02"
    assert len(pcm16_to_float32(pcm)) == 1
    assert duration_seconds(pcm) == pytest.approx(1 / SAMPLE_RATE)