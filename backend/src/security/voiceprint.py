"""Voiceprint baseline (Phase 26F). Pure numpy: no model, no download, no new package.

EXPERIMENTAL. This turns a few seconds of speech into a small vector (the mean and the
spread of 20 MFCC coefficients) and compares two vectors with the cosine. That separates
very different voices but it is NOT a trained speaker-recognition model: it is easy to
fool (a recording, a similar voice, a noisy room) and its accuracy has NOT been measured on
real voices. Use the score as information, never as the only thing that protects something.

The backend can be replaced later by a real model (for example an ECAPA-TDNN) without
changing the rest: only ``embed`` and the threshold change.

Privacy: the audio is used in memory and thrown away. Only the vector is kept, and only
after the user gave consent (see store / routes).
"""

import io
import wave
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

BACKEND_NAME = "mfcc-v1"
SAMPLE_RATE = 16_000
FRAME = 400  # 25 ms
HOP = 160  # 10 ms
N_FFT = 512
N_MELS = 40
N_MFCC = 20
EMBEDDING_SIZE = 2 * N_MFCC

MIN_SECONDS = 2.0
MAX_SECONDS = 15.0
MAX_WAV_BYTES = 700_000  # 15 s of 16 kHz 16-bit mono is 480 000 bytes
MIN_RMS = 0.005  # about -46 dBFS: quieter than this is treated as silence
MIN_VOICED_FRAMES = 100  # at least one second of speech
MIN_ENROLL_SAMPLES = 3
DEFAULT_THRESHOLD = 0.95  # NOT calibrated on real voices


class VoiceprintError(ValueError):
    """A recording that cannot be used. ``code`` is a short stable word for the API."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class VerifyResult:
    score: float
    match: bool


# ---------- audio input ----------

def wav_to_pcm16(data: bytes) -> bytes:
    """Raw PCM from a WAV file. Only 16 kHz, mono, 16-bit WAV is accepted (stdlib only)."""
    if not data or len(data) > MAX_WAV_BYTES:
        raise VoiceprintError("bad_audio", "The recording is empty or too large")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
                1,
                2,
                SAMPLE_RATE,
            ):
                raise VoiceprintError(
                    "bad_audio", "The recording must be a 16 kHz, mono, 16-bit WAV file"
                )
            return wav.readframes(wav.getnframes())
    except (wave.Error, EOFError):
        raise VoiceprintError("bad_audio", "The recording is not a valid WAV file") from None


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    usable = len(pcm) - (len(pcm) % 2)
    return np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32) / 32768.0


# ---------- features ----------

def _hz_to_mel(hz: np.ndarray | float):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


@lru_cache(maxsize=1)
def _mel_filterbank() -> np.ndarray:
    points = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(SAMPLE_RATE / 2), N_MELS + 2))
    bins = np.floor((N_FFT + 1) * points / SAMPLE_RATE).astype(int)
    bank = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for index in range(1, N_MELS + 1):
        left, centre, right = bins[index - 1], bins[index], bins[index + 1]
        for bin_ in range(left, centre):
            bank[index - 1, bin_] = (bin_ - left) / max(centre - left, 1)
        for bin_ in range(centre, right):
            bank[index - 1, bin_] = (right - bin_) / max(right - centre, 1)
    return bank


@lru_cache(maxsize=1)
def _dct_matrix() -> np.ndarray:
    rows = np.arange(N_MFCC + 1)[:, None]
    cols = np.arange(N_MELS)[None, :]
    matrix = np.cos(np.pi * rows * (2 * cols + 1) / (2 * N_MELS)) * np.sqrt(2.0 / N_MELS)
    matrix[0] *= 1.0 / np.sqrt(2.0)
    return matrix.astype(np.float32)


def embed(samples: np.ndarray) -> list[float]:
    """A fixed-size vector for one recording. Raises VoiceprintError for unusable audio."""
    x = np.array(samples, dtype=np.float32)  # a copy: the caller's array is never changed
    seconds = len(x) / SAMPLE_RATE
    if seconds < MIN_SECONDS:
        raise VoiceprintError("too_short", f"Speak for at least {MIN_SECONDS:g} seconds")
    if seconds > MAX_SECONDS:
        raise VoiceprintError("too_long", f"Use at most {MAX_SECONDS:g} seconds")
    if float(np.sqrt(np.mean(x * x))) < MIN_RMS:
        raise VoiceprintError("too_quiet", "The recording is too quiet")

    x = np.append(x[0], x[1:] - 0.97 * x[:-1])  # pre-emphasis
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    energy = np.sum(frames * frames, axis=1)
    voiced = energy > 0.1 * float(energy.mean())
    if int(voiced.sum()) < MIN_VOICED_FRAMES:
        raise VoiceprintError("too_quiet", "Not enough speech in the recording")

    windowed = frames[voiced] * np.hamming(FRAME).astype(np.float32)
    power = np.abs(np.fft.rfft(windowed, n=N_FFT, axis=1)) ** 2 / N_FFT
    log_mel = np.log(power @ _mel_filterbank().T + 1e-10)
    mfcc = (log_mel @ _dct_matrix().T)[:, 1:]  # drop c0 (loudness)
    vector = np.concatenate([mfcc.mean(axis=0), mfcc.std(axis=0)])
    return [float(value) for value in vector]


# ---------- comparing ----------

def _unit(vector) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(array))
    return array / norm if norm > 0 else array


def similarity(a, b) -> float:
    """Cosine similarity, 0.0 if one vector is all zeros."""
    left, right = _unit(a), _unit(b)
    if left.shape != right.shape:
        raise VoiceprintError("bad_profile", "The voice profile does not fit this recording")
    return float(np.dot(left, right))


def build_profile(embeddings: list[list[float]]) -> list[float]:
    """Average of several enrollment vectors (each one is made unit length first)."""
    if len(embeddings) < MIN_ENROLL_SAMPLES:
        raise VoiceprintError(
            "not_enough_samples", f"At least {MIN_ENROLL_SAMPLES} recordings are needed"
        )
    sizes = {len(item) for item in embeddings}
    if len(sizes) != 1:
        raise VoiceprintError("bad_profile", "The recordings do not fit together")
    mean = np.mean([_unit(item) for item in embeddings], axis=0)
    return [float(value) for value in _unit(mean)]


def verify(profile: list[float], embedding: list[float], threshold: float = DEFAULT_THRESHOLD):
    score = similarity(profile, embedding)
    return VerifyResult(score=round(score, 4), match=score >= threshold)