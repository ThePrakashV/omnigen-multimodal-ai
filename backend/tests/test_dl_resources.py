"""Tests of the resource sampler (Phase 24B). No torch, no files, no network."""
import json
import time

from src.dl_studio import resources
from src.dl_studio.resources import ResourceSampler


def busy(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        sum(i * i for i in range(2000))


def test_summary_has_numbers_when_psutil_is_installed():
    with ResourceSampler(interval_seconds=0.05) as sampler:
        busy(0.4)
    summary = sampler.summary(threads=2)
    assert summary["available"] is True
    assert summary["threads"] == 2
    assert summary["samples"] >= 2
    assert summary["peak_rss_mb"] > 0
    assert summary["start_rss_mb"] > 0
    assert summary["peak_cpu_percent"] >= summary["avg_cpu_percent"] >= 0
    assert 0.3 <= summary["wall_seconds"] < 5
    json.dumps(summary)


def test_peak_memory_sees_a_big_allocation():
    with ResourceSampler(interval_seconds=0.05) as sampler:
        block = b"x" * (80 * 1024 * 1024)  # 80 MB, really written (so Windows counts it)
        time.sleep(0.3)
        assert len(block) > 0
    assert sampler.summary()["peak_rss_mb"] >= sampler.summary()["start_rss_mb"] + 40


def test_without_psutil_the_numbers_are_none_but_nothing_breaks(monkeypatch):
    monkeypatch.setattr(resources, "psutil", None)
    with ResourceSampler() as sampler:
        busy(0.05)
    summary = sampler.summary(threads=4)
    assert summary["available"] is False
    assert summary["peak_rss_mb"] is None
    assert summary["avg_cpu_percent"] is None
    assert summary["wall_seconds"] >= 0.05
    json.dumps(summary)


def test_a_very_short_run_still_has_a_sample():
    with ResourceSampler(interval_seconds=5.0) as sampler:
        pass
    assert sampler.summary()["samples"] >= 1


def test_sampler_thread_is_stopped_after_the_block():
    with ResourceSampler(interval_seconds=0.05) as sampler:
        busy(0.1)
    assert sampler._thread is not None and not sampler._thread.is_alive()