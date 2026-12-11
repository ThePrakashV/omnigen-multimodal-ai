
"""Export yolov8n to ONNX and check it (Phase 15C).

Run from D:\\project\\omnigen\\backend with the venv active:
    python -m src.mlops.onnx_export

Steps: export the weights to ONNX, run the same random input through PyTorch and
ONNX Runtime (CPU), compare the outputs, measure the time of both.
Prints RESULT: PASS or FAIL. Ultralytics is not allowed to pip install anything.
"""

import os

# Must be set before ultralytics is imported: no automatic pip installs.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[2]
WEIGHTS = BACKEND / "models" / "yolov8n.pt"
IMGSZ = 640
WARMUP = 3
RUNS = 10
MAX_DIFF = 0.05  # starting guess for "same answer", in output units (boxes are in pixels)


def median_ms(seconds: list[float]) -> float:
    return round(statistics.median(seconds) * 1000, 1)


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def time_calls(fn: Callable[[], object], warmup: int = WARMUP, runs: int = RUNS) -> list[float]:
    for _ in range(warmup):
        fn()
    times: list[float] = []
    for _ in range(runs):
        started = time.perf_counter()
        fn()
        times.append(time.perf_counter() - started)
    return times


def size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 2)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not WEIGHTS.is_file():
        print(f"reason: weights not found: {WEIGHTS} (run: dvc checkout)")
        print("RESULT: FAIL")
        return 1

    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    try:
        model = YOLO(str(WEIGHTS))
        exported = model.export(format="onnx", imgsz=IMGSZ, simplify=False, dynamic=False)
        onnx_path = Path(str(exported))
    except Exception as exc:
        print(f"reason: export failed: {type(exc).__name__}: {str(exc)[:300]}")
        print("RESULT: FAIL")
        return 1
    print(f"onnx file: {onnx_path} ({size_mb(onnx_path)} MB), weights: {size_mb(WEIGHTS)} MB")

    rng = np.random.default_rng(0)
    data = rng.random((1, 3, IMGSZ, IMGSZ), dtype=np.float32)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    onnx_out = session.run(None, {input_name: data})[0]

    net = model.model.eval().float().cpu()
    tensor = torch.from_numpy(data)

    def torch_run():
        with torch.no_grad():
            out = net(tensor)
        return out[0] if isinstance(out, (tuple, list)) else out

    torch_out = torch_run().numpy()
    try:
        diff = max_abs_diff(torch_out, onnx_out)
    except ValueError as exc:
        print(f"reason: {exc}")
        print("RESULT: FAIL")
        return 1
    print(f"output shape: {onnx_out.shape}, max abs difference PyTorch vs ONNX: {diff:.6f}")

    torch_ms = median_ms(time_calls(torch_run))
    onnx_ms = median_ms(time_calls(lambda: session.run(None, {input_name: data})))
    print(f"median time per image ({RUNS} runs, {WARMUP} warmup, CPU): PyTorch {torch_ms} ms, ONNX Runtime {onnx_ms} ms")

    ok = diff < MAX_DIFF
    if not ok:
        print(f"reason: difference {diff:.6f} is not below {MAX_DIFF}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())