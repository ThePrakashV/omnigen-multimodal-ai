"""Video understanding (Phase 22B-2): sampled frames -> detections -> scene timeline.

The video is never loaded into memory as a whole: frames are read one at a time,
analysed and thrown away. Only SAMPLED frames are analysed, so this is "video
understanding by sampling", not frame-by-frame real-time processing. Counts are
per sampled frame (there is no tracking), so they are not unique people or cars.
"""
from __future__ import annotations

import logging
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from src.core.exceptions import ConflictError
from src.multimodal import scene as sc
from src.multimodal.errors import MultimodalInputError

logger = logging.getLogger("omnigen.multimodal")

MAX_VIDEO_BYTES = 20 * 1024 * 1024
MAX_DURATION_SECONDS = 30.0
MAX_SAMPLED_FRAMES = 60
DEFAULT_EVERY_SECONDS = 1.0
DEFAULT_MAX_FRAMES = 20
MAX_FRAME_PIXELS = 8_294_400  # 4K UHD
MAX_FRAME_SIDE = 960  # frames are shrunk to this before detection (saves RAM and time)
JOB_DEADLINE_SECONDS = 120.0
MAX_EVENTS = 100

LIMITATIONS = [
    "Only sampled frames are analysed: objects visible for less than the sampling gap can be missed.",
    "Counts are per sampled frame. There is no tracking, so they are not unique people or cars.",
    "Audio is ignored. Only YOLO's 80 everyday classes are detected.",
]

_job_lock = threading.Lock()  # one video job at a time on a CPU-only laptop


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps


@dataclass(frozen=True)
class FrameResult:
    index: int
    time_seconds: float
    scene: sc.Scene
    detect_ms: float


# ---------------------------------------------------------------- file checks
def sniff_container(data: bytes) -> str | None:
    """Identify the video type from the first bytes (the file name can lie)."""
    if data[4:8] == b"ftyp":
        return "mp4"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm"
    if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return "avi"
    return None


def probe_video(path: str | Path) -> VideoInfo:
    """Open the file and check its size, frame rate and length against the limits."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise MultimodalInputError("The video could not be opened.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0:
        raise MultimodalInputError("The video has an unknown frame rate.")
    if frame_count <= 0:
        raise MultimodalInputError(
            "The video does not say how many frames it has. Please use an MP4 file."
        )
    if width <= 0 or height <= 0 or width * height > MAX_FRAME_PIXELS:
        raise MultimodalInputError(
            f"Video frames must have at most {MAX_FRAME_PIXELS:,} pixels (4K)."
        )
    info = VideoInfo(width=width, height=height, fps=fps, frame_count=frame_count)
    if info.duration_seconds > MAX_DURATION_SECONDS:
        raise MultimodalInputError(
            f"The video is {info.duration_seconds:.1f} s long. The limit is "
            f"{MAX_DURATION_SECONDS:.0f} s."
        )
    return info


# ------------------------------------------------------------------- sampling
def sample_frame_indices(
    frame_count: int, fps: float, every_seconds: float, max_frames: int
) -> list[int]:
    """Which frames to analyse: one every N seconds, spread out if that is too many."""
    if not math.isfinite(every_seconds) or every_seconds <= 0:
        raise MultimodalInputError("every_seconds must be greater than 0.")
    if not 1 <= max_frames <= MAX_SAMPLED_FRAMES:
        raise MultimodalInputError(f"max_frames must be between 1 and {MAX_SAMPLED_FRAMES}.")
    if frame_count <= 0 or fps <= 0:
        raise MultimodalInputError("The video has no frames to sample.")
    step = max(1, round(every_seconds * fps))
    indices = list(range(0, frame_count, step))
    if len(indices) > max_frames:
        # too many: spread the allowed number of frames over the whole video
        indices = sorted({int(i * frame_count / max_frames) for i in range(max_frames)})
    return indices


def iter_frames(path: str | Path, indices: list[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame number, frame) for the wanted frames, reading the file once."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return
        position = 0
        wanted = iter(indices)
        target = next(wanted, None)
        while target is not None:
            if position < target:
                if not cap.grab():  # skip a frame without fully decoding it
                    return
                position += 1
                continue
            ok, frame = cap.read()
            if not ok:
                return
            yield target, frame
            position += 1
            target = next(wanted, None)
    finally:
        cap.release()


def shrink(frame: np.ndarray, max_side: int = MAX_FRAME_SIDE) -> np.ndarray:
    height, width = frame.shape[:2]
    biggest = max(height, width)
    if biggest <= max_side:
        return frame
    scale = max_side / biggest
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------- timeline
def build_timeline(frames: list[FrameResult]) -> tuple[list[dict], list[dict], bool, dict | None]:
    """Per-label summary, appear/disappear events, events_truncated flag, peak frame."""
    stats: dict[str, dict] = {}
    for fr in frames:
        for label, count in fr.scene.counts.items():
            item = stats.setdefault(
                label,
                {"label": label, "frames_present": 0, "first_seen_seconds": fr.time_seconds,
                 "last_seen_seconds": fr.time_seconds, "max_count": 0},
            )
            item["frames_present"] += 1
            item["last_seen_seconds"] = fr.time_seconds
            item["max_count"] = max(item["max_count"], count)
    labels = sorted(stats.values(), key=lambda s: (-s["frames_present"], s["label"]))
    for item in labels:
        item["share_of_frames"] = round(item["frames_present"] / len(frames), 3)

    events: list[dict] = []
    previous: set[str] = set()
    for position, fr in enumerate(frames):
        current = set(fr.scene.counts)
        starting = "present_at_start" if position == 0 else "appeared"
        for label in sorted(current - previous):
            events.append({"time_seconds": fr.time_seconds, "label": label, "event": starting})
        if position > 0:
            for label in sorted(previous - current):
                events.append({"time_seconds": fr.time_seconds, "label": label, "event": "disappeared"})
        previous = current
    events_truncated = len(events) > MAX_EVENTS
    events = events[:MAX_EVENTS]

    best = max(frames, key=lambda f: (len(f.scene.objects), -f.index))
    peak = None
    if best.scene.objects:
        peak = {
            "index": best.index,
            "time_seconds": best.time_seconds,
            "object_count": len(best.scene.objects),
            "scene": sc.to_dict(best.scene),
        }
    return labels, events, events_truncated, peak


# --------------------------------------------------------------------- analysis
def analyze_video(
    path: str | Path,
    detect: Callable[[np.ndarray], list],
    every_seconds: float = DEFAULT_EVERY_SECONDS,
    max_frames: int = DEFAULT_MAX_FRAMES,
    deadline_seconds: float = JOB_DEADLINE_SECONDS,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """Analyse sampled frames of one video file. detect(frame) returns detections."""
    if not _job_lock.acquire(blocking=False):
        raise ConflictError("Another video is being analysed. Try again in a moment.")
    try:
        return _analyze(path, detect, every_seconds, max_frames, deadline_seconds, clock)
    finally:
        _job_lock.release()


def _analyze(path, detect, every_seconds, max_frames, deadline_seconds, clock) -> dict:
    info = probe_video(path)
    indices = sample_frame_indices(info.frame_count, info.fps, every_seconds, max_frames)
    started = clock()
    decode_total = 0.0
    frames: list[FrameResult] = []
    truncated_reason: str | None = None

    reader = iter_frames(path, indices)
    try:
        while True:
            t0 = clock()
            try:
                index, frame = next(reader)
            except StopIteration:
                break
            decode_total += clock() - t0
            if clock() - started > deadline_seconds:
                truncated_reason = "time_limit"
                break
            small = shrink(frame)
            height, width = small.shape[:2]
            t1 = clock()
            detections = detect(small)
            detect_ms = (clock() - t1) * 1000
            frames.append(
                FrameResult(
                    index=index,
                    time_seconds=round(index / info.fps, 2),
                    scene=sc.build_scene(detections, width, height),
                    detect_ms=detect_ms,
                )
            )
    finally:
        reader.close()  # releases the video file even when we stop early

    total_seconds = clock() - started
    if not frames:
        raise MultimodalInputError("No frames could be read from the video.")
    if truncated_reason is None and len(frames) < len(indices):
        truncated_reason = "video_ended_early"

    labels, events, events_truncated, peak = build_timeline(frames)
    detect_values = [f.detect_ms for f in frames]
    span_seconds = (frames[-1].index + 1) / info.fps
    gap = (
        round((indices[-1] - indices[0]) / (len(indices) - 1) / info.fps, 2)
        if len(indices) > 1
        else 0.0
    )
    return {
        "video": {
            "width": info.width,
            "height": info.height,
            "fps": round(info.fps, 2),
            "frame_count": info.frame_count,
            "duration_seconds": round(info.duration_seconds, 2),
        },
        "sampling": {
            "requested_every_seconds": every_seconds,
            "effective_every_seconds": gap,
            "frames_planned": len(indices),
            "frames_analyzed": len(frames),
            "max_frame_side": MAX_FRAME_SIDE,
        },
        "frames": [
            {
                "index": f.index,
                "time_seconds": f.time_seconds,
                "object_count": len(f.scene.objects),
                "counts": dict(f.scene.counts),
                "detect_ms": round(f.detect_ms, 1),
            }
            for f in frames
        ],
        "labels": labels,
        "events": events,
        "events_truncated": events_truncated,
        "peak_frame": peak,
        "timing": {
            "decode_ms_total": round(decode_total * 1000, 1),
            "detect_ms_total": round(sum(detect_values), 1),
            "detect_ms_avg": round(sum(detect_values) / len(detect_values), 1),
            "detect_ms_max": round(max(detect_values), 1),
            "total_ms": round(total_seconds * 1000, 1),
            "seconds_per_video_second": round(total_seconds / span_seconds, 3),
        },
        "truncated": truncated_reason is not None,
        "truncated_reason": truncated_reason,
        "limitations": list(LIMITATIONS),
    }


def analyze_video_bytes(
    data: bytes,
    detect: Callable[[np.ndarray], list],
    every_seconds: float = DEFAULT_EVERY_SECONDS,
    max_frames: int = DEFAULT_MAX_FRAMES,
    deadline_seconds: float = JOB_DEADLINE_SECONDS,
) -> dict:
    """Check the upload, write it to a temp file (OpenCV needs a path), analyse, delete."""
    kind = sniff_container(data)
    if kind is None:
        raise MultimodalInputError("Unsupported video. Use MP4, MOV, WebM, MKV or AVI.")
    handle, name = tempfile.mkstemp(prefix="omnigen_video_", suffix="." + kind)
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        return analyze_video(name, detect, every_seconds, max_frames, deadline_seconds)
    finally:
        try:
            os.unlink(name)
        except OSError:
            logger.warning("Could not delete temp video file %s", name)