import numpy as np
import pytest

from src.mlops.onnx_export import max_abs_diff, median_ms, time_calls


def test_median_ms():
    assert median_ms([0.001, 0.003, 0.002]) == 2.0


def test_max_abs_diff():
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([1.0, 2.5, 3.0], dtype=np.float32)
    assert max_abs_diff(a, a) == 0.0
    assert max_abs_diff(a, b) == pytest.approx(0.5)


def test_max_abs_diff_rejects_different_shapes():
    with pytest.raises(ValueError):
        max_abs_diff(np.zeros((2, 3)), np.zeros((3, 2)))


def test_time_calls_runs_warmup_plus_runs():
    calls = []
    times = time_calls(lambda: calls.append(1), warmup=2, runs=3)
    assert len(calls) == 5
    assert len(times) == 3