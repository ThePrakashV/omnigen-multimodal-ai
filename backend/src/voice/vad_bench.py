"""Phase 19 benchmark: Silero VAD and openWakeWord speed on this CPU.

Read only. Run from omnigen\\backend with (venv) active:
    python -m src.voice.vad_bench
"""

import statistics
import time
from pathlib import Path

import librosa
import numpy as np
import torch

SAMPLE_RATE = 16000
VAD_CHUNK = 512  # 32 ms at 16 kHz (max_frames seen in load_silero_vad)
WAKE_CHUNK = 1280  # 80 ms at 16 kHz (openWakeWord's recommended frame)
VAD_THRESHOLD = 0.5
WAKE_WORD = "hey_jarvis"
DATA_DIR = Path("data")


def rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return -1.0


def p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[int(0.95 * (len(ordered) - 1))]


def load_audio(path: Path) -> np.ndarray:
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)


def bench_vad(files: list[Path]) -> None:
    from silero_vad import load_silero_vad

    torch.set_num_threads(1)
    before = rss_mb()
    start = time.perf_counter()
    model = load_silero_vad(onnx=False)
    print(f"VAD load: {(time.perf_counter() - start) * 1000:.0f} ms, "
          f"RAM {before:.0f} -> {rss_mb():.0f} MB")

    all_ms: list[float] = []
    for path in files:
        audio = load_audio(path)
        model.reset_states()
        times: list[float] = []
        speech = 0
        total = 0
        for i in range(0, len(audio) - VAD_CHUNK + 1, VAD_CHUNK):
            chunk = torch.from_numpy(audio[i:i + VAD_CHUNK])
            t0 = time.perf_counter()
            prob = model(chunk, SAMPLE_RATE).item()
            times.append((time.perf_counter() - t0) * 1000)
            total += 1
            if prob >= VAD_THRESHOLD:
                speech += 1
        if not times:
            print(f"  {path.name}: too short")
            continue
        all_ms.extend(times)
        print(f"  {path.name}: {len(audio) / SAMPLE_RATE:.1f}s audio, "
              f"speech {100 * speech / total:.0f}% of chunks, "
              f"avg {statistics.mean(times):.2f} ms, p95 {p95(times):.2f} ms")
    if all_ms:
        budget = VAD_CHUNK / SAMPLE_RATE * 1000
        print(f"VAD overall: avg {statistics.mean(all_ms):.2f} ms per {budget:.0f} ms chunk "
              f"(uses {100 * statistics.mean(all_ms) / budget:.1f}% of real time)")


def bench_wake(files: list[Path]) -> None:
    from openwakeword.model import Model

    before = rss_mb()
    start = time.perf_counter()
    try:
        model = Model(wakeword_models=[WAKE_WORD], inference_framework="onnx")
    except Exception as exc:
        print(f"Wake model load ERROR {type(exc).__name__}: {exc}")
        return
    print(f"Wake load: {(time.perf_counter() - start) * 1000:.0f} ms, "
          f"RAM {before:.0f} -> {rss_mb():.0f} MB")

    all_ms: list[float] = []
    for path in files:
        audio = load_audio(path)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        model.reset()
        times: list[float] = []
        best = 0.0
        for i in range(0, len(pcm) - WAKE_CHUNK + 1, WAKE_CHUNK):
            t0 = time.perf_counter()
            scores = model.predict(pcm[i:i + WAKE_CHUNK])
            times.append((time.perf_counter() - t0) * 1000)
            for name, score in scores.items():
                if WAKE_WORD in name:
                    best = max(best, float(score))
        if not times:
            print(f"  {path.name}: too short")
            continue
        all_ms.extend(times)
        print(f"  {path.name}: max {WAKE_WORD} score {best:.3f}, "
              f"avg {statistics.mean(times):.2f} ms, p95 {p95(times):.2f} ms")
    if all_ms:
        budget = WAKE_CHUNK / SAMPLE_RATE * 1000
        print(f"Wake overall: avg {statistics.mean(all_ms):.2f} ms per {budget:.0f} ms chunk "
              f"(uses {100 * statistics.mean(all_ms) / budget:.1f}% of real time)")


def main() -> None:
    files = sorted(DATA_DIR.glob("*.wav"))
    print(f"files: {[f.name for f in files]}")
    if not files:
        print("RESULT: FAIL (no wav files in data)")
        return
    print("=== SILERO VAD ===")
    bench_vad(files)
    print("=== OPENWAKEWORD ===")
    bench_wake(files)
    print("RESULT: DONE")


if __name__ == "__main__":
    main()