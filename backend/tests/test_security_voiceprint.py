import io
import wave

import numpy as np
import pytest

from src.security import voiceprint as vp


def voice(f0, formants, seconds=3.0, seed=0, noise=0.01) -> np.ndarray:
    """A synthetic 'speaker': harmonics of f0 shaped by formants, with a little vibrato."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * vp.SAMPLE_RATE)) / vp.SAMPLE_RATE
    pitch = f0 * (1 + 0.02 * np.sin(2 * np.pi * 3 * t + rng.uniform(0, 6)))
    phase = 2 * np.pi * np.cumsum(pitch) / vp.SAMPLE_RATE
    signal = np.zeros_like(t)
    for harmonic in range(1, 40):
        freq = f0 * harmonic
        if freq > 7500:
            break
        gain = sum(np.exp(-0.5 * ((freq - fc) / 150.0) ** 2) for fc in formants) + 0.05
        signal += gain * np.sin(harmonic * phase + rng.uniform(0, 6))
    signal = signal / np.max(np.abs(signal)) * 0.3
    envelope = 0.6 + 0.4 * np.sin(2 * np.pi * 2 * t + rng.uniform(0, 6)) ** 2
    return (signal * envelope + rng.normal(0, noise, len(t))).astype(np.float32)


ALICE = (120, (700, 1200, 2600))
BOB = (210, (400, 2200, 3000))


def wav_bytes(samples: np.ndarray, rate=16_000, channels=1, width=2) -> bytes:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


def test_wav_with_the_right_format_is_accepted():
    pcm = vp.wav_to_pcm16(wav_bytes(voice(*ALICE)))
    assert len(pcm) == 3 * 16_000 * 2


def test_wav_with_the_wrong_format_or_garbage_is_refused():
    samples = voice(*ALICE)
    for bad in (
        wav_bytes(samples, rate=8_000),
        wav_bytes(samples, channels=2),
        wav_bytes(samples, width=1),
        b"not a wav file",
        b"",
        b"x" * (vp.MAX_WAV_BYTES + 1),
    ):
        with pytest.raises(vp.VoiceprintError) as caught:
            vp.wav_to_pcm16(bad)
        assert caught.value.code == "bad_audio"


def test_pcm16_to_float_is_scaled_and_ignores_a_trailing_byte():
    values = vp.pcm16_to_float(b"\x00\x40\x00\xc0\x01")
    assert list(values) == [0.5, -0.5]


def test_embedding_has_a_fixed_size_and_is_deterministic():
    samples = voice(*ALICE, seed=1)
    first, second = vp.embed(samples), vp.embed(samples)
    assert len(first) == vp.EMBEDDING_SIZE == 40
    assert first == second
    assert all(np.isfinite(first))


def test_embedding_does_not_change_the_input_array():
    samples = voice(*ALICE, seed=1)
    before = samples.copy()
    vp.embed(samples)
    assert np.array_equal(samples, before)


def test_too_short_too_long_and_silent_recordings_are_refused():
    with pytest.raises(vp.VoiceprintError) as short:
        vp.embed(voice(*ALICE, seconds=1.0))
    assert short.value.code == "too_short"
    with pytest.raises(vp.VoiceprintError) as long_:
        vp.embed(voice(*ALICE, seconds=16.0))
    assert long_.value.code == "too_long"
    with pytest.raises(vp.VoiceprintError) as quiet:
        vp.embed(np.zeros(3 * vp.SAMPLE_RATE, dtype=np.float32))
    assert quiet.value.code == "too_quiet"


def test_the_same_speaker_scores_higher_than_another_speaker():
    alice_1 = vp.embed(voice(*ALICE, seed=1))
    alice_2 = vp.embed(voice(122, ALICE[1], seed=2, seconds=4))
    bob = vp.embed(voice(*BOB, seed=3))
    same = vp.similarity(alice_1, alice_2)
    different = vp.similarity(alice_1, bob)
    assert same > 0.99
    assert different < 0.9
    assert same - different > 0.1


def test_a_similar_pitch_with_other_formants_is_still_told_apart():
    alice = vp.embed(voice(*ALICE, seed=1))
    other = vp.embed(voice(125, (500, 1500, 2500), seed=4))
    assert vp.similarity(alice, other) < vp.DEFAULT_THRESHOLD


def test_light_noise_does_not_change_the_decision():
    profile = vp.build_profile([vp.embed(voice(*ALICE, seed=s)) for s in (1, 2, 3)])
    noisy_alice = vp.embed(voice(*ALICE, seed=9, noise=0.03))
    noisy_bob = vp.embed(voice(*BOB, seed=9, noise=0.03))
    assert vp.verify(profile, noisy_alice).match is True
    assert vp.verify(profile, noisy_bob).match is False


def test_a_profile_needs_enough_matching_recordings():
    one = vp.embed(voice(*ALICE, seed=1))
    with pytest.raises(vp.VoiceprintError) as caught:
        vp.build_profile([one, one])
    assert caught.value.code == "not_enough_samples"
    with pytest.raises(vp.VoiceprintError) as mismatch:
        vp.build_profile([one, one, one[:10]])
    assert mismatch.value.code == "bad_profile"


def test_a_profile_is_a_unit_vector_and_matches_its_own_speaker():
    profile = vp.build_profile([vp.embed(voice(*ALICE, seed=s)) for s in (1, 2, 3)])
    assert abs(float(np.linalg.norm(profile)) - 1.0) < 1e-9
    result = vp.verify(profile, vp.embed(voice(*ALICE, seed=7)))
    assert result.match is True and result.score > 0.99


def test_verify_uses_the_threshold_and_rounds_the_score():
    result = vp.verify([1.0, 0.0], [1.0, 0.0], threshold=1.0)
    assert result.score == 1.0 and result.match is True
    assert vp.verify([1.0, 0.0], [0.0, 1.0]).match is False


def test_comparing_vectors_of_different_size_is_refused():
    with pytest.raises(vp.VoiceprintError) as caught:
        vp.similarity([1.0, 2.0], [1.0, 2.0, 3.0])
    assert caught.value.code == "bad_profile"


def test_a_zero_vector_scores_zero():
    assert vp.similarity([0.0, 0.0], [1.0, 0.0]) == 0.0