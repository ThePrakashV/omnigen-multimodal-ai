"""Pretrained models that already lie on this computer (Phase 24F). ONNX only, nothing downloaded.

The registry looks at ONE folder (the folder of VISION_MODEL_PATH, normally  backend\\models ),
not inside sub-folders, and offers two things for every .onnx file there:

  inspect    read the structure (inputs, outputs, operators, number of weights). The file is
             parsed as a protobuf and never executed. External weight files are not loaded.
  benchmark  run the model with zero tensors on the CPU and measure time, RAM and CPU.
             It measures SPEED ONLY. It says nothing about accuracy.

A .pt file is a Python pickle: loading it can run any code stored inside. OmniGen therefore
only lists such files and never opens them. Export the model to ONNX instead (Phase 15C for
YOLO, Phase 24E for the networks trained in the studio).

A model is chosen by NAME from the listing of the folder. The name is compared with the real
file names, never joined to a path, so no path can leave the folder.
"""
import logging
import math
import threading
import time
from pathlib import Path

import numpy as np

from src.core.exceptions import BadRequestError, ConflictError, NotFoundError
from src.dl_studio.resources import ResourceSampler

logger = logging.getLogger("omnigen.dl_studio")

MAX_INSPECT_BYTES = 300 * 1024 * 1024
MAX_BENCH_RUNS = 50
DEFAULT_BENCH_RUNS = 10
MAX_INPUT_ELEMENTS = 50_000_000  # the zero input of the benchmark must fit comfortably in RAM
MAX_OPERATORS_SHOWN = 12

PICKLE_REASON = (
    "PyTorch .pt files are Python pickles and can run code when they are loaded, so OmniGen "
    "never opens them. Export the model to ONNX and put the .onnx file in the same folder."
)


def _load_model_proto(path: Path):
    import onnx

    try:
        # load_external_data=False: only the small description is read, not gigabytes of weights
        return onnx.load(str(path), load_external_data=False)
    except Exception:
        raise BadRequestError("The ONNX file could not be read") from None


def _real_inputs(graph) -> list:
    """Old ONNX files list the weights as inputs too: those are not inputs the caller must give."""
    weights = {initializer.name for initializer in graph.initializer}
    return [value for value in graph.input if value.name not in weights]


def _describe(value) -> dict:
    import onnx

    kind = value.type.WhichOneof("value")
    if kind != "tensor_type":
        return {"name": value.name, "type": kind or "unknown", "shape": None}
    tensor = value.type.tensor_type
    try:
        type_name = onnx.TensorProto.DataType.Name(tensor.elem_type)
    except ValueError:
        type_name = "UNKNOWN"
    shape = None
    if tensor.HasField("shape"):
        shape = [dim.dim_value if dim.HasField("dim_value") else None for dim in tensor.shape.dim]
    return {"name": value.name, "type": type_name, "shape": shape}


def _opset(model) -> int | None:
    return max((item.version for item in model.opset_import if item.domain in ("", "ai.onnx")), default=None)


def _zero_inputs(graph) -> dict[str, np.ndarray]:
    """Zero tensors for every input. Unknown (dynamic) sizes become 1."""
    import onnx

    feeds: dict[str, np.ndarray] = {}
    for value in _real_inputs(graph):
        if value.type.WhichOneof("value") != "tensor_type":
            raise BadRequestError("This model has an input type the benchmark cannot create")
        tensor = value.type.tensor_type
        try:
            dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type))
        except Exception:
            raise BadRequestError("This model has an input type the benchmark cannot create") from None
        if dtype.kind not in "fiub":
            raise BadRequestError("This model has an input type the benchmark cannot create")
        if not tensor.HasField("shape"):
            raise BadRequestError("This model does not say how many dimensions its input has")
        shape = [dim.dim_value if dim.HasField("dim_value") and dim.dim_value > 0 else 1 for dim in tensor.shape.dim]
        if math.prod(shape) > MAX_INPUT_ELEMENTS:
            raise BadRequestError("The input of this model is too large for the benchmark")
        feeds[value.name] = np.zeros(shape, dtype=dtype)
    if not feeds:
        raise BadRequestError("This model has no inputs")
    return feeds


class PretrainedRegistry:
    def __init__(self, folder: Path, threads: int = 4) -> None:
        self._folder = Path(folder)
        self._threads = max(1, int(threads))
        self._bench_lock = threading.Lock()  # one benchmark at a time (it needs the whole CPU)

    # ---------------------------------------------------------------- listing
    def list(self) -> list[dict]:
        """The .onnx and .pt files of the folder (not its sub-folders), sorted by name."""
        if not self._folder.is_dir():
            return []
        models = []
        for path in sorted(self._folder.iterdir(), key=lambda p: p.name.lower()):
            suffix = path.suffix.lower()
            if path.name.startswith(".") or suffix not in (".onnx", ".pt") or not path.is_file():
                continue
            size = path.stat().st_size
            kind = "onnx" if suffix == ".onnx" else "pytorch_pickle"
            models.append(
                {
                    "name": path.name,
                    "kind": kind,
                    "size_bytes": size,
                    "inspectable": kind == "onnx" and size <= MAX_INSPECT_BYTES,
                }
            )
        return models

    def _resolve(self, name: str) -> tuple[Path, dict]:
        """The model of that exact name from the listing, else NotFoundError."""
        if isinstance(name, str):
            for entry in self.list():
                if entry["name"] == name:
                    return self._folder / entry["name"], entry
        raise NotFoundError("Model not found")

    # ---------------------------------------------------------------- inspect
    def inspect(self, name: str) -> dict:
        """Blocking: call it with asyncio.to_thread."""
        path, entry = self._resolve(name)
        if entry["kind"] != "onnx":
            return {
                "name": entry["name"],
                "kind": entry["kind"],
                "size_bytes": entry["size_bytes"],
                "inspected": False,
                "reason": PICKLE_REASON,
            }
        if entry["size_bytes"] > MAX_INSPECT_BYTES:
            raise BadRequestError("This model file is too large to inspect")

        model = _load_model_proto(path)
        graph = model.graph
        operators: dict[str, int] = {}
        for node in graph.node:
            operators[node.op_type] = operators.get(node.op_type, 0) + 1
        top = sorted(operators.items(), key=lambda item: (-item[1], item[0]))[:MAX_OPERATORS_SHOWN]
        return {
            "name": entry["name"],
            "kind": "onnx",
            "size_bytes": entry["size_bytes"],
            "inspected": True,
            "ir_version": model.ir_version,
            "opset": _opset(model),
            "producer": f"{model.producer_name} {model.producer_version}".strip() or None,
            "inputs": [_describe(value) for value in _real_inputs(graph)],
            "outputs": [_describe(value) for value in graph.output],
            "nodes": len(graph.node),
            "parameters": int(sum(math.prod(init.dims) for init in graph.initializer)),
            "operators": dict(top),
        }

    # -------------------------------------------------------------- benchmark
    def benchmark(self, name: str, runs: int = DEFAULT_BENCH_RUNS) -> dict:
        """Blocking: call it with asyncio.to_thread. Speed with zero tensors, batch size 1."""
        if isinstance(runs, bool) or not isinstance(runs, int) or not 1 <= runs <= MAX_BENCH_RUNS:
            raise BadRequestError(f"'runs' must be a whole number from 1 to {MAX_BENCH_RUNS}")
        path, entry = self._resolve(name)
        if entry["kind"] != "onnx":
            raise BadRequestError(PICKLE_REASON)
        if entry["size_bytes"] > MAX_INSPECT_BYTES:
            raise BadRequestError("This model file is too large to benchmark")

        feeds = _zero_inputs(_load_model_proto(path).graph)  # also refuses a huge input before any RAM is used
        if not self._bench_lock.acquire(blocking=False):
            raise ConflictError("Another benchmark is running. Try again in a moment.")
        try:
            import onnxruntime as ort

            with ResourceSampler() as sampler:
                options = ort.SessionOptions()
                options.log_severity_level = 3
                options.intra_op_num_threads = self._threads
                started = time.perf_counter()
                try:
                    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
                    outputs = session.run(None, feeds)  # warm-up: the first run is always slower
                except Exception as exc:
                    logger.warning("Benchmark could not run %s: %s", entry["name"], type(exc).__name__)
                    raise BadRequestError(f"onnxruntime could not run this model ({type(exc).__name__})") from None
                load_ms = (time.perf_counter() - started) * 1000
                times: list[float] = []
                for _ in range(runs):
                    tick = time.perf_counter()
                    outputs = session.run(None, feeds)
                    times.append((time.perf_counter() - tick) * 1000)
        finally:
            self._bench_lock.release()

        ordered = sorted(times)
        mean = sum(times) / len(times)
        return {
            "name": entry["name"],
            "runs": runs,
            "input_shapes": [list(array.shape) for array in feeds.values()],
            "output_shapes": [list(np.asarray(out).shape) for out in outputs],
            "load_and_warmup_ms": round(load_ms, 3),
            "mean_ms": round(mean, 3),
            "median_ms": round(ordered[len(ordered) // 2], 3),
            "min_ms": round(ordered[0], 3),
            "max_ms": round(ordered[-1], 3),
            "p95_ms": round(ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)], 3),
            "per_second": round(1000.0 / mean, 2) if mean > 0 else None,
            "resources": sampler.summary(threads=self._threads),
            "note": "Zero tensors and batch size 1: this measures speed only, not accuracy.",
        }


_registry: PretrainedRegistry | None = None


def get_pretrained_registry() -> PretrainedRegistry:
    """FastAPI dependency. One shared registry for the whole app."""
    global _registry
    if _registry is None:
        from src.core.config import get_settings

        settings = get_settings()
        _registry = PretrainedRegistry(
            Path(settings.vision_model_path).parent, threads=settings.dl_torch_threads
        )
    return _registry