"""Measure the voiceprint baseline on this machine: python -m src.security.voiceprint_bench

Prints the time and the peak memory of ``embed`` for a 3 s and a 15 s recording (the
shortest and the longest that are accepted). Uses a synthetic signal, no microphone, no model.
"""

import time
import tracemalloc

import numpy as np

from src.security import voiceprint


def _signal(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * voiceprint.SAMPLE_RATE)) / voiceprint.SAMPLE_RATE
    wave = sum(np.sin(2 * np.pi * 120 * h * t) / h for h in range(1, 20))
    wave = wave / np.max(np.abs(wave)) * 0.3
    return (wave * (0.6 + 0.4 * np.sin(2 * np.pi * 2 * t) ** 2)).astype(np.float32)


def main() -> None:
    voiceprint.embed(_signal(3.0))  # warm up (builds the cached filter tables)
    for seconds in (3.0, 15.0):
        samples = _signal(seconds)
        tracemalloc.start()
        started = time.perf_counter()
        voiceprint.embed(samples)
        elapsed_ms = (time.perf_counter() - started) * 1000
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(f"{seconds:>4.0f} s recording: {elapsed_ms:7.1f} ms, peak extra memory {peak / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()