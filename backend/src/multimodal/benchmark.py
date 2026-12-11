"""Measure video analysis speed on THIS machine (Phase 22B-2).

Run from omnigen\\backend with the virtual environment active:

    python -m src.multimodal.benchmark --video data\\sample.mp4

It reads the first N consecutive frames (the hardest case: every frame), times
decode, shrink and detection separately, and then says honestly whether this
computer keeps up with the video's own frame rate. Nothing here is estimated
from other hardware.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

from src.multimodal import video as vd
from src.multimodal.errors import MultimodalInputError

MIN_FRAMES = 3  # the first frame is a warm-up (model loading), so we need a few more


def summarize_timings(values_ms: list[float]) -> dict:
    """count, min, avg, p50, p95, max (nearest-rank percentiles), in milliseconds."""
    if not values_ms:
        raise ValueError("no timings to summarize")
    ordered = sorted(values_ms)

    def pct(p: float) -> float:
        return ordered[min(len(ordered) - 1, max(0, math.ceil(p / 100 * len(ordered)) - 1))]

    return {
        "count": len(ordered),
        "min": round(ordered[0], 1),
        "avg": round(sum(ordered) / len(ordered), 1),
        "p50": round(pct(50), 1),
        "p95": round(pct(95), 1),
        "max": round(ordered[-1], 1),
    }


def verdict(pipeline_ms_per_frame: float, video_fps: float) -> dict:
    """Does the pipeline keep up with every frame of a video at video_fps?"""
    budget = 1000.0 / video_fps
    keeps_up = pipeline_ms_per_frame <= budget
    every_nth = 1 if keeps_up else math.ceil(pipeline_ms_per_frame / budget)
    if keeps_up:
        text = (
            f"Keeps up: {pipeline_ms_per_frame:.0f} ms per frame is inside the "
            f"{budget:.0f} ms budget of a {video_fps:.0f} fps video (detection only)."
        )
    else:
        text = (
            f"Does NOT keep up with every frame: {pipeline_ms_per_frame:.0f} ms per frame "
            f"against a {budget:.0f} ms budget. Analysing every {every_nth}th frame "
            f"(about {video_fps / every_nth:.1f} frames per second of video) would fit."
        )
    return {
        "frame_budget_ms": round(budget, 1),
        "pipeline_ms_per_frame": round(pipeline_ms_per_frame, 1),
        "keeps_up_with_every_frame": keeps_up,
        "suggested_every_nth_frame": every_nth,
        "analysed_fps_at_that_rate": round(video_fps / every_nth, 2),
        "text": text,
    }


def _rss_mb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def run_benchmark(
    path: str | Path,
    detect: Callable[[np.ndarray], list],
    frames: int = 20,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """Time decode, shrink and detection on the first `frames` consecutive frames."""
    if frames < MIN_FRAMES:
        raise MultimodalInputError(f"Use at least {MIN_FRAMES} frames for a benchmark.")
    info = vd.probe_video(path)
    wanted = list(range(min(frames, info.frame_count)))
    if len(wanted) < MIN_FRAMES:
        raise MultimodalInputError("The video has too few frames for a benchmark.")

    decode_ms: list[float] = []
    shrink_ms: list[float] = []
    detect_ms: list[float] = []
    first_frame_ms = 0.0
    memory_before = _rss_mb()

    reader = vd.iter_frames(path, wanted)
    try:
        position = 0
        while True:
            t0 = clock()
            try:
                _, frame = next(reader)
            except StopIteration:
                break
            t1 = clock()
            small = vd.shrink(frame)
            t2 = clock()
            detect(small)
            t3 = clock()
            if position == 0:
                first_frame_ms = (t3 - t2) * 1000  # includes loading the model
            else:
                decode_ms.append((t1 - t0) * 1000)
                shrink_ms.append((t2 - t1) * 1000)
                detect_ms.append((t3 - t2) * 1000)
            position += 1
    finally:
        reader.close()

    if len(detect_ms) < MIN_FRAMES - 1:
        raise MultimodalInputError("Too few frames could be read for a benchmark.")
    decode_s, shrink_s, detect_s = (
        summarize_timings(decode_ms),
        summarize_timings(shrink_ms),
        summarize_timings(detect_ms),
    )
    pipeline = decode_s["avg"] + shrink_s["avg"] + detect_s["avg"]
    return {
        "video": {
            "width": info.width,
            "height": info.height,
            "fps": round(info.fps, 2),
            "frame_count": info.frame_count,
        },
        "frames_measured": len(detect_ms),
        "first_frame_detect_ms": round(first_frame_ms, 1),
        "decode_ms": decode_s,
        "shrink_ms": shrink_s,
        "detect_ms": detect_s,
        "verdict": verdict(pipeline, info.fps),
        "memory_mb_before": memory_before,
        "memory_mb_after": _rss_mb(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniGen video analysis benchmark")
    parser.add_argument("--video", required=True, help="path to an MP4/AVI/WebM file")
    parser.add_argument("--frames", type=int, default=20, help="consecutive frames to time")
    parser.add_argument("--conf", type=float, default=None, help="detection threshold")
    args = parser.parse_args()

    from src.core.config import get_settings
    from src.vision.detector import get_detector

    threshold = args.conf if args.conf is not None else get_settings().vision_conf
    detector = get_detector()
    try:
        result = run_benchmark(args.video, lambda frame: detector.detect(frame, threshold), args.frames)
    except MultimodalInputError as exc:
        raise SystemExit(f"Benchmark stopped: {exc}") from exc

    video = result["video"]
    print(f"Video: {video['width']}x{video['height']} @ {video['fps']} fps, {video['frame_count']} frames")
    print(f"Frames measured (after 1 warm-up frame): {result['frames_measured']}")
    print(f"First frame detect (includes model load): {result['first_frame_detect_ms']} ms")
    for key in ("decode_ms", "shrink_ms", "detect_ms"):
        s = result[key]
        print(f"{key:10s} avg {s['avg']}  p50 {s['p50']}  p95 {s['p95']}  max {s['max']}")
    print(result["verdict"]["text"])
    if result["memory_mb_before"] is not None:
        print(f"Process memory: {result['memory_mb_before']} MB before, {result['memory_mb_after']} MB after")
    else:
        print("Process memory: not measured (psutil is not installed)")


if __name__ == "__main__":
    main()