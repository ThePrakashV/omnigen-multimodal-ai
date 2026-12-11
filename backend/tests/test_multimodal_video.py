"""Phase 22B-2: video engine and benchmark helpers (synthetic videos, fake detector)."""
import glob
import os
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core.exceptions import ConflictError
from src.multimodal import benchmark as bm
from src.multimodal import scene as sc
from src.multimodal import video as vd
from src.multimodal.errors import MultimodalInputError


def det(label, x1=10, y1=10, x2=60, y2=90, conf=0.9):
    return SimpleNamespace(label=label, confidence=conf, x1=x1, y1=y1, x2=x2, y2=y2)


def make_video(path, frames=60, fps=10, size=(320, 240), fourcc="MJPG"):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), (i * 4) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture()
def avi(tmp_path):
    return make_video(tmp_path / "clip.avi")  # 60 frames at 10 fps = 6 seconds


class Script:
    """A detector that returns prepared detections, one list per call."""

    def __init__(self, steps):
        self.steps = steps
        self.shapes = []

    def __call__(self, frame):
        self.shapes.append(frame.shape)
        i = len(self.shapes) - 1
        return list(self.steps[min(i, len(self.steps) - 1)])


STEPS = [[det("person")], [det("person")], [det("person")], [det("car")], [det("car")],
         [det("person"), det("car", 100, 100, 200, 200)]]


def leftover_temp_files():
    return glob.glob(os.path.join(tempfile.gettempdir(), "omnigen_video_*"))


# ----------------------------------------------------------------- container
@pytest.mark.parametrize(
    "data,expected",
    [
        (b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 20, "mp4"),
        (b"\x1a\x45\xdf\xa3" + b"\x00" * 20, "webm"),
        (b"RIFF\x00\x00\x00\x00AVI LIST", "avi"),
        (b"\x89PNG\r\n\x1a\n" + b"\x00" * 20, None),
        (b"hello", None),
        (b"", None),
    ],
)
def test_sniff_container(data, expected):
    assert vd.sniff_container(data) == expected


# ------------------------------------------------------------------ sampling
def test_sample_every_second():
    assert vd.sample_frame_indices(300, 30, 1.0, 60) == list(range(0, 300, 30))


def test_sample_spreads_over_whole_video_when_too_many():
    indices = vd.sample_frame_indices(3000, 30, 0.25, 60)
    assert len(indices) == 60 and indices[0] == 0
    assert indices == sorted(set(indices)) and indices[-1] < 3000
    assert indices[-1] > 2900  # covers the end, not just the start


def test_sample_one_frame_and_short_video():
    assert vd.sample_frame_indices(300, 30, 1.0, 1) == [0]
    assert vd.sample_frame_indices(5, 30, 1.0, 10) == [0]


@pytest.mark.parametrize("every", [0, -1, float("nan"), float("inf")])
def test_sample_rejects_bad_interval(every):
    with pytest.raises(MultimodalInputError):
        vd.sample_frame_indices(300, 30, every, 10)


@pytest.mark.parametrize("max_frames", [0, vd.MAX_SAMPLED_FRAMES + 1])
def test_sample_rejects_bad_frame_limit(max_frames):
    with pytest.raises(MultimodalInputError):
        vd.sample_frame_indices(300, 30, 1.0, max_frames)


# ------------------------------------------------------------------- probing
def test_probe_reads_video_facts(avi):
    info = vd.probe_video(avi)
    assert (info.width, info.height, info.frame_count) == (320, 240, 60)
    assert info.fps == pytest.approx(10)
    assert info.duration_seconds == pytest.approx(6)


def test_probe_rejects_garbage_file(tmp_path):
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"this is not a video at all")
    with pytest.raises(MultimodalInputError):
        vd.probe_video(bad)


def test_probe_rejects_long_video(avi, monkeypatch):
    monkeypatch.setattr(vd, "MAX_DURATION_SECONDS", 2.0)
    with pytest.raises(MultimodalInputError, match="limit"):
        vd.probe_video(avi)


def test_probe_rejects_huge_frames(avi, monkeypatch):
    monkeypatch.setattr(vd, "MAX_FRAME_PIXELS", 100)
    with pytest.raises(MultimodalInputError, match="pixels"):
        vd.probe_video(avi)


# ------------------------------------------------------------------ analysis
def test_analyze_builds_timeline(avi):
    script = Script(STEPS)
    result = vd.analyze_video(avi, script, every_seconds=1.0, max_frames=20)

    assert result["sampling"]["frames_planned"] == 6
    assert result["sampling"]["frames_analyzed"] == 6
    assert result["sampling"]["effective_every_seconds"] == 1.0
    assert result["truncated"] is False and result["truncated_reason"] is None
    assert [f["time_seconds"] for f in result["frames"]] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]

    person = next(x for x in result["labels"] if x["label"] == "person")
    car = next(x for x in result["labels"] if x["label"] == "car")
    assert (person["frames_present"], person["first_seen_seconds"], person["last_seen_seconds"]) == (4, 0.0, 5.0)
    assert (car["frames_present"], car["first_seen_seconds"]) == (3, 3.0)
    assert result["labels"][0]["label"] == "person"  # most frames first

    events = [(e["time_seconds"], e["label"], e["event"]) for e in result["events"]]
    assert events == [
        (0.0, "person", "present_at_start"),
        (3.0, "car", "appeared"),
        (3.0, "person", "disappeared"),
        (5.0, "person", "appeared"),
    ]
    assert result["peak_frame"]["index"] == 50
    assert result["peak_frame"]["object_count"] == 2
    assert result["peak_frame"]["scene"]["counts"] == {"car": 1, "person": 1}


def test_analyze_reports_timing_and_limits(avi):
    result = vd.analyze_video(avi, Script(STEPS))
    timing = result["timing"]
    assert set(timing) == {
        "decode_ms_total", "detect_ms_total", "detect_ms_avg", "detect_ms_max",
        "total_ms", "seconds_per_video_second",
    }
    assert timing["total_ms"] >= timing["detect_ms_total"] >= 0
    assert len(result["limitations"]) == 3
    assert result["video"]["fps"] == 10.0 and result["video"]["frame_count"] == 60


def test_analyze_spreads_frames_when_limit_is_small(avi):
    result = vd.analyze_video(avi, Script(STEPS), every_seconds=0.25, max_frames=4)
    assert result["sampling"]["frames_analyzed"] == 4


def test_frames_are_shrunk_before_detection(tmp_path):
    big = make_video(tmp_path / "big.avi", frames=3, fps=3, size=(1280, 720))
    script = Script([[det("person", 10, 10, 100, 200)]])
    result = vd.analyze_video(big, script, every_seconds=1.0, max_frames=5)
    assert all(shape[:2] == (540, 960) for shape in script.shapes)
    assert result["video"]["width"] == 1280  # the report keeps the real video size
    assert result["peak_frame"]["scene"]["width"] == 960


def test_deadline_returns_partial_result(avi):
    def slow(frame):
        time.sleep(0.06)
        return [det("person")]

    result = vd.analyze_video(avi, slow, every_seconds=1.0, deadline_seconds=0.05)
    assert result["truncated"] is True
    assert result["truncated_reason"] == "time_limit"
    assert result["sampling"]["frames_analyzed"] == 1
    assert result["sampling"]["frames_planned"] == 6


def test_video_ending_early_is_reported(avi, monkeypatch):
    real = vd.iter_frames

    def short(path, indices):
        for pair in list(real(path, indices))[:2]:
            yield pair

    monkeypatch.setattr(vd, "iter_frames", short)
    result = vd.analyze_video(avi, Script(STEPS), every_seconds=1.0)
    assert result["truncated_reason"] == "video_ended_early"
    assert result["sampling"]["frames_analyzed"] == 2


def test_no_readable_frames_is_an_error(avi, monkeypatch):
    monkeypatch.setattr(vd, "iter_frames", lambda path, indices: (x for x in []))
    with pytest.raises(MultimodalInputError, match="No frames"):
        vd.analyze_video(avi, Script(STEPS))


def test_second_job_is_refused_while_one_runs(avi):
    assert vd._job_lock.acquire(blocking=False)
    try:
        with pytest.raises(ConflictError):
            vd.analyze_video(avi, Script(STEPS))
    finally:
        vd._job_lock.release()
    assert vd.analyze_video(avi, Script(STEPS))["sampling"]["frames_analyzed"] > 0  # lock was freed


def test_lock_is_released_after_an_error(tmp_path):
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"nope")
    with pytest.raises(MultimodalInputError):
        vd.analyze_video(bad, Script(STEPS))
    assert vd._job_lock.acquire(blocking=False)
    vd._job_lock.release()


def test_events_are_capped(monkeypatch):
    monkeypatch.setattr(vd, "MAX_EVENTS", 3)
    frames = []
    for i in range(6):
        label = "person" if i % 2 == 0 else "car"
        scene = sc.build_scene([det(label)], 320, 240)
        frames.append(vd.FrameResult(index=i, time_seconds=float(i), scene=scene, detect_ms=1.0))
    _, events, truncated, _ = vd.build_timeline(frames)
    assert len(events) == 3 and truncated is True


# --------------------------------------------------------------------- bytes
def test_analyze_bytes_cleans_up_the_temp_file(avi):
    before = set(leftover_temp_files())
    result = vd.analyze_video_bytes(avi.read_bytes(), Script(STEPS), every_seconds=2.0)
    assert result["sampling"]["frames_analyzed"] == 3
    assert set(leftover_temp_files()) == before


def test_analyze_bytes_rejects_unknown_format():
    with pytest.raises(MultimodalInputError, match="Unsupported video"):
        vd.analyze_video_bytes(b"just some text", Script(STEPS))


def test_analyze_bytes_cleans_up_after_a_corrupt_video():
    before = set(leftover_temp_files())
    corrupt = b"RIFF\x00\x00\x00\x00AVI " + b"\x00" * 64
    with pytest.raises(MultimodalInputError):
        vd.analyze_video_bytes(corrupt, Script(STEPS))
    assert set(leftover_temp_files()) == before


# ----------------------------------------------------------------- benchmark
def test_summarize_timings():
    s = bm.summarize_timings([10, 20, 30, 40, 100])
    assert s == {"count": 5, "min": 10.0, "avg": 40.0, "p50": 30.0, "p95": 100.0, "max": 100.0}
    with pytest.raises(ValueError):
        bm.summarize_timings([])


def test_verdict_keeps_up():
    v = bm.verdict(20, 30)  # 20 ms < 33.3 ms budget
    assert v["keeps_up_with_every_frame"] is True
    assert v["suggested_every_nth_frame"] == 1
    assert v["text"].startswith("Keeps up")


def test_verdict_does_not_keep_up():
    v = bm.verdict(200, 30)
    assert v["keeps_up_with_every_frame"] is False
    assert v["suggested_every_nth_frame"] == 6  # ceil(200 / 33.3)
    assert v["analysed_fps_at_that_rate"] == 5.0
    assert "Does NOT keep up" in v["text"]


def test_run_benchmark_on_a_synthetic_video(avi):
    def detect(frame):
        time.sleep(0.002)
        return []

    result = bm.run_benchmark(avi, detect, frames=8)
    assert result["frames_measured"] == 7  # first frame is the warm-up
    assert result["detect_ms"]["avg"] >= 1.0
    assert result["first_frame_detect_ms"] >= 1.0
    assert result["verdict"]["frame_budget_ms"] == 100.0  # 10 fps video
    assert set(result) >= {"decode_ms", "shrink_ms", "detect_ms", "verdict", "video"}


def test_run_benchmark_needs_a_few_frames(avi):
    with pytest.raises(MultimodalInputError):
        bm.run_benchmark(avi, lambda frame: [], frames=2)