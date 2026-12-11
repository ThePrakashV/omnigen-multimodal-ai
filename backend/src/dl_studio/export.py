"""Export of a trained network (Phase 24E): weights, ONNX and a small description file.

For one finished job three files are written under  <dl_data_dir>/exports/<user id>/<job id>/ :

  model.pt    the weights as a plain state_dict of tensors. It is loaded again only with
              torch.load(..., weights_only=True), which refuses to run any code from the file.
  model.onnx  the same network in the ONNX format (batch size is dynamic).
  meta.json   settings, data shape, class names, scores and the ONNX check. No file paths.

The ONNX file is CHECKED, not trusted: onnx.checker validates it, then onnxruntime runs it
on validation rows and the output is compared with PyTorch (max absolute difference). The
result is stored in meta.json, so "exported" always comes with "and it gives the same answers".

Honest limits:
- The network of a job lives in memory only until the job is deleted or the server restarts.
  An export on disk survives both.
- Several torch versions have a different default ONNX exporter. export_onnx() tries the
  classic exporter first, then the default one, and reports which one worked.
- At most MAX_EXPORTS_PER_USER exports per user (disk space).
"""
import contextlib
import json
import logging
import math
import re
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import torch

from src.core.exceptions import ConflictError, NotFoundError
from src.dl_studio.models import build_model
from src.dl_studio.specs import ModelSpec

logger = logging.getLogger("omnigen.dl_studio")

# kind -> (file name, media type)
FILES = {
    "weights": ("model.pt", "application/octet-stream"),
    "onnx": ("model.onnx", "application/octet-stream"),
    "meta": ("meta.json", "application/json"),
}
MAX_EXPORTS_PER_USER = 10
ONNX_OPSET = 17
ONNX_TOLERANCE = 1e-4
VERIFY_ROWS = 8  # rows used to compare PyTorch and onnxruntime (not the same count as EXAMPLE_ROWS)
EXAMPLE_ROWS = 2  # the example the exporter traces with: the batch axis must stay dynamic
_JOB_ID = re.compile(r"[0-9a-f]{32}")


class ExportError(Exception):
    """The ONNX part failed. The message is safe to show (no paths, no internals)."""


# ---------------------------------------------------------------- weights
def export_weights(model, path: Path) -> int:
    """Save the state_dict (tensors only). Returns the file size in bytes."""
    state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    torch.save(state, path)
    return path.stat().st_size


def load_weights(path: Path) -> dict:
    """Load a state_dict. weights_only=True: a file that contains anything but tensors is refused."""
    return torch.load(path, map_location="cpu", weights_only=True)


# ------------------------------------------------------------------ onnx
@contextlib.contextmanager
def _fastpath_off():
    """nn.MultiheadAttention has a fused fast path in eval mode that ONNX cannot express."""
    backend = getattr(torch.backends, "mha", None)
    previous = None
    if backend is not None and hasattr(backend, "get_fastpath_enabled"):
        previous = backend.get_fastpath_enabled()
        backend.set_fastpath_enabled(False)
    try:
        yield
    finally:
        if previous is not None:
            backend.set_fastpath_enabled(previous)


def export_onnx(model, example, path: Path) -> dict:
    """Write the ONNX file. Tries the classic exporter, then the default one."""
    model.eval()
    attempts = (
        ({"dynamo": False, "opset_version": ONNX_OPSET}, "torchscript"),
        ({"opset_version": ONNX_OPSET}, "default"),
        ({}, "default"),
    )
    last: Exception | None = None
    for options, label in attempts:
        try:
            with _fastpath_off(), torch.no_grad():
                torch.onnx.export(
                    model,
                    (example,),
                    str(path),
                    input_names=["input"],
                    output_names=["output"],
                    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                    **options,
                )
            return {"exporter": label, "torch": torch.__version__}
        except Exception as exc:  # each torch version fails in its own way: try the next way
            last = exc
            logger.warning("ONNX export attempt '%s' failed: %s: %s", label, type(exc).__name__, exc)
            path.unlink(missing_ok=True)
    raise ExportError(f"ONNX export failed ({type(last).__name__})")


def verify_onnx(model, path: Path, rows) -> dict:
    """Run the ONNX file with onnxruntime and compare with PyTorch on the same rows."""
    import onnx
    import onnxruntime as ort

    try:
        onnx_model = onnx.load(str(path))
        onnx.checker.check_model(onnx_model)
    except Exception as exc:
        raise ExportError(f"The ONNX file is not valid ({type(exc).__name__})") from None
    opset = max(
        (item.version for item in onnx_model.opset_import if item.domain in ("", "ai.onnx")),
        default=None,
    )

    try:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        got = session.run(None, {session.get_inputs()[0].name: rows.numpy()})[0]
    except Exception as exc:
        raise ExportError(f"onnxruntime could not run the ONNX file ({type(exc).__name__})") from None

    model.eval()
    with torch.no_grad():
        expected = model(rows).numpy()

    same_shape = got.shape == expected.shape
    diff = float(np.max(np.abs(got - expected))) if same_shape else float("nan")
    finite = same_shape and bool(np.isfinite(got).all()) and math.isfinite(diff)
    result = {
        "passed": bool(finite and diff <= ONNX_TOLERANCE),
        "max_abs_diff": diff if finite else None,  # None, because NaN is not valid JSON
        "tolerance": ONNX_TOLERANCE,
        "rows": int(rows.shape[0]),
        "opset": opset,
        "runtime": ort.__version__,
    }
    if same_shape and expected.ndim == 2 and expected.shape[1] > 1:
        result["same_predictions"] = float(np.mean(got.argmax(axis=1) == expected.argmax(axis=1)))
    return result


# ------------------------------------------------------------------ store
class ExportStore:
    """Files of the exports of every user. One export at a time (torch.onnx is not thread safe)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._lock = threading.Lock()

    def _user_dir(self, user_id: int) -> Path:
        return self.root / str(int(user_id))

    def _folder(self, user_id: int, job_id: str) -> Path:
        if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
            raise NotFoundError("Export not found")
        return self._user_dir(user_id) / job_id

    def _count(self, user_id: int) -> int:
        folder = self._user_dir(user_id)
        if not folder.is_dir():
            return 0
        return sum(1 for p in folder.iterdir() if p.is_dir() and not p.name.endswith(".tmp"))

    def export(self, user_id: int, job_id: str, outcome) -> dict:
        """Write the three files of a finished job. Blocking: call it with asyncio.to_thread."""
        folder = self._folder(user_id, job_id)
        temp = folder.with_name(job_id + ".tmp")
        with self._lock:
            if not folder.exists() and self._count(user_id) >= MAX_EXPORTS_PER_USER:
                raise ConflictError(
                    f"You can keep {MAX_EXPORTS_PER_USER} exports. Delete one to make room."
                )
            shutil.rmtree(temp, ignore_errors=True)  # left over from a crashed export
            temp.mkdir(parents=True)
            try:
                self._write(temp, job_id, outcome)
            except BaseException:
                shutil.rmtree(temp, ignore_errors=True)
                raise
            if folder.exists():
                shutil.rmtree(folder)
            temp.replace(folder)
        return self.info(user_id, job_id)

    @staticmethod
    def _write(target: Path, job_id: str, outcome) -> None:
        model, data, result = outcome.model, outcome.dataset, outcome.result
        model.eval()
        export_weights(model, target / FILES["weights"][0])

        try:
            made = export_onnx(model, data.x_val[:EXAMPLE_ROWS], target / FILES["onnx"][0])
            checked = verify_onnx(model, target / FILES["onnx"][0], data.x_val[:VERIFY_ROWS])
            onnx_info: dict = {"available": True, **made, "verification": checked}
        except ExportError as exc:
            (target / FILES["onnx"][0]).unlink(missing_ok=True)
            onnx_info = {"available": False, "error": str(exc)}

        dataset = result.get("dataset") or {}
        meta = {
            "job_id": job_id,
            "created_at": round(time.time(), 3),
            "spec": result.get("spec"),
            "config": result.get("config"),
            "dataset": dataset,
            "input_shape": dataset.get("input_shape"),
            "output_dim": dataset.get("output_dim"),
            "class_names": dataset.get("class_names"),
            "parameters": (result.get("model") or {}).get("parameters"),
            "metrics": result.get("metrics"),
            "weights_format": "torch state_dict, load with torch.load(weights_only=True)",
            "onnx": onnx_info,
        }
        (target / FILES["meta"][0]).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def info(self, user_id: int, job_id: str) -> dict:
        folder = self._folder(user_id, job_id)
        meta_file = folder / FILES["meta"][0]
        if not meta_file.is_file():
            raise NotFoundError("Export not found")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        meta["files"] = {
            kind: (folder / name).stat().st_size if (folder / name).is_file() else None
            for kind, (name, _media) in FILES.items()
        }
        return meta

    def file(self, user_id: int, job_id: str, kind: str) -> tuple[Path, str, str]:
        """(path, media type, download name) of one file. NotFoundError when it does not exist."""
        if kind not in FILES:
            raise NotFoundError("Export not found")
        name, media = FILES[kind]
        path = self._folder(user_id, job_id) / name
        if not path.is_file():
            raise NotFoundError("Export not found")
        return path, media, f"omnigen-{job_id[:8]}-{name}"

    def delete(self, user_id: int, job_id: str) -> None:
        folder = self._folder(user_id, job_id)
        with self._lock:
            if not folder.is_dir():
                raise NotFoundError("Export not found")
            shutil.rmtree(folder)


def load_exported_model(store: ExportStore, user_id: int, job_id: str, max_params: int):
    """Rebuild an exported network from meta.json and model.pt. Returns (model, meta)."""
    meta = store.info(user_id, job_id)
    path, _media, _name = store.file(user_id, job_id, "weights")
    spec = ModelSpec.from_dict(meta["spec"])
    model = build_model(spec, tuple(meta["input_shape"]), meta["output_dim"], max_params)
    model.load_state_dict(load_weights(path))
    model.eval()
    return model, meta


_store: ExportStore | None = None


def get_export_store() -> ExportStore:
    """FastAPI dependency. One shared store for the whole app."""
    global _store
    if _store is None:
        from src.core.config import get_settings

        _store = ExportStore(Path(get_settings().dl_data_dir) / "exports")
    return _store