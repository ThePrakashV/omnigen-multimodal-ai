"""Experiment history of the Deep Learning Studio (Phase 24C).

Every finished training run becomes one MLflow run in the SAME local store as Phase 15 and
Phase 23 (src/mlops/tracking.py: open_store), in its own experiment "omnigen-dl-studio".
So there is still one tracking setup, one SQLite file and no MLflow server.

What is stored: settings (params), final scores and the benchmark (metrics), the loss and
accuracy of EVERY epoch (metrics with a step, so the MLflow UI draws the curves) and the whole
result as result.json. The trained weights are NOT stored here (a pickle would run code when it
is loaded); exporting a model is a separate, explicit step (Phase 24E).

MLflow is imported only when first needed, so the server starts quickly. All calls are
blocking (SQLite): the job manager and the routes call them with asyncio.to_thread. One lock
serialises them, because one SQLite file is shared.
"""
import logging
import math
import re
import tempfile
import threading
import time
from pathlib import Path

from src.core.exceptions import NotFoundError

logger = logging.getLogger("omnigen.dl_studio")

RESULT_FILE = "result.json"
MAX_RUN_NAME = 100
EPOCH_PREFIX = "epoch."
_RUN_ID = re.compile(r"[0-9a-f]{32}")


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def split_dl_result(result: dict) -> tuple[dict[str, str], dict[str, float]]:
    """Params (text) and final metrics (numbers) of one training result. None values are skipped."""
    params: dict[str, str] = {"kind": "dl"}

    def put(key: str, value: object) -> None:
        if value is not None:
            params[key] = str(value)[:250]

    put("arch", result.get("arch"))
    put("task", result.get("task"))
    put("dataset", (result.get("dataset") or {}).get("name"))
    put("n_parameters", (result.get("model") or {}).get("parameters"))
    for key, value in (result.get("spec") or {}).items():
        if key not in ("arch", "task"):
            put(f"model.{key}", value)
    for key, value in (result.get("config") or {}).items():
        if key != "dataset":
            put(f"train.{key}", value)

    metrics: dict[str, float] = {}
    for key, value in (result.get("metrics") or {}).items():
        if _is_number(value):
            metrics[key] = float(value)
    for key in ("train_seconds", "best_epoch", "epochs_done"):
        if _is_number(result.get(key)):
            metrics[key] = float(result[key])
    for key, value in (result.get("resources") or {}).items():
        if key in ("wall_seconds", "peak_rss_mb", "avg_cpu_percent", "peak_cpu_percent") and _is_number(value):
            metrics[f"resources.{key}"] = float(value)
    return params, metrics


def epoch_metrics(result: dict) -> list[tuple[str, float, int]]:
    """(name, value, step) of every epoch, so MLflow can draw the loss and accuracy curves."""
    name = str(result.get("metric_name") or "metric")
    rows: list[tuple[str, float, int]] = []
    for row in result.get("history") or []:
        step = int(row["epoch"])
        for source, target in (
            ("train_loss", "train_loss"),
            ("val_loss", "val_loss"),
            ("train_metric", f"train_{name}"),
            ("val_metric", f"val_{name}"),
        ):
            if _is_number(row.get(source)):
                rows.append((f"{EPOCH_PREFIX}{target}", float(row[source]), step))
    return rows


def log_dl_run(client, experiment_id: str, *, user_id: int, result: dict) -> str:
    """One finished training result becomes one MLflow run. Returns the run id."""
    from mlflow.entities import Metric, Param

    params, metrics = split_dl_result(result)
    steps = epoch_metrics(result)
    dataset = (result.get("dataset") or {}).get("name")
    run_name = f"{result.get('arch')}-{dataset}"[:MAX_RUN_NAME]
    tags = {
        "kind": "dl",
        "user_id": str(int(user_id)),
        "arch": str(result.get("arch")),
        "task": str(result.get("task")),
        "dataset": str(dataset),
    }
    run = client.create_run(experiment_id, run_name=run_name, tags=tags)
    run_id = run.info.run_id
    try:
        now = int(time.time() * 1000)
        client.log_batch(
            run_id,
            params=[Param(key, value) for key, value in params.items()],
            metrics=[Metric(key, value, now, 0) for key, value in metrics.items()]
            + [Metric(key, value, now, step) for key, value, step in steps],
        )
        client.log_dict(run_id, result, RESULT_FILE)
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return run_id


def _run_summary(run) -> dict:
    tags = run.data.tags
    return {
        "run_id": run.info.run_id,
        "name": run.info.run_name,
        "status": run.info.status,
        "started_at_ms": run.info.start_time,
        "arch": tags.get("arch"),
        "task": tags.get("task"),
        "dataset": tags.get("dataset"),
        "params": dict(run.data.params),
        # the per-epoch curves are in the full result, so the list stays small
        "metrics": {
            key: float(value)
            for key, value in run.data.metrics.items()
            if not key.startswith(EPOCH_PREFIX)
        },
    }


def list_dl_runs(client, experiment_id: str, user_id: int, limit: int = 50) -> list[dict]:
    """The user's runs, newest first. The user id is an int, so the filter cannot be injected."""
    runs = client.search_runs(
        [experiment_id],
        filter_string=f"tags.user_id = '{int(user_id)}'",
        max_results=max(1, min(int(limit), 200)),
        order_by=["attributes.start_time DESC"],
    )
    return [_run_summary(run) for run in runs]


def _owned_run(client, experiment_id: str, user_id: int, run_id: str):
    """The run, or NotFoundError. A missing run and someone else's run look the same."""
    from mlflow.exceptions import MlflowException

    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise NotFoundError("Run not found")
    try:
        run = client.get_run(run_id)
    except MlflowException:
        raise NotFoundError("Run not found") from None
    if (
        run.info.experiment_id != str(experiment_id)
        or run.info.lifecycle_stage != "active"
        or run.data.tags.get("user_id") != str(int(user_id))
    ):
        raise NotFoundError("Run not found")
    return run


def get_dl_run(client, experiment_id: str, user_id: int, run_id: str) -> dict:
    """Summary of one run plus the full stored result (curves included)."""
    import json

    from mlflow.exceptions import MlflowException

    run = _owned_run(client, experiment_id, user_id, run_id)
    summary = _run_summary(run)
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = client.download_artifacts(run_id, RESULT_FILE, folder)
            summary["result"] = json.loads(Path(path).read_text(encoding="utf-8"))
    except (MlflowException, OSError, ValueError):
        logger.warning("DL run result file is missing or unreadable: %s", run_id)
        summary["result"] = None
    return summary


def delete_dl_run(client, experiment_id: str, user_id: int, run_id: str) -> None:
    _owned_run(client, experiment_id, user_id, run_id)
    client.delete_run(run_id)


class DlHistory:
    def __init__(self, mlruns_dir: Path, experiment_name: str) -> None:
        self._mlruns_dir = Path(mlruns_dir)
        self._experiment_name = experiment_name
        self._lock = threading.Lock()
        self._client = None
        self._experiment_id: str | None = None

    def _open(self):
        from src.mlops import tracking  # lazy: importing MLflow takes a few seconds

        if self._client is None:
            self._client, self._experiment_id = tracking.open_store(
                self._mlruns_dir, self._experiment_name
            )
        return self._client, self._experiment_id

    def log(self, *, user_id: int, result: dict) -> str:
        with self._lock:
            client, experiment_id = self._open()
            return log_dl_run(client, experiment_id, user_id=user_id, result=result)

    def list_runs(self, user_id: int, limit: int = 50) -> list[dict]:
        with self._lock:
            client, experiment_id = self._open()
            return list_dl_runs(client, experiment_id, user_id, limit)

    def get_run(self, user_id: int, run_id: str) -> dict:
        with self._lock:
            client, experiment_id = self._open()
            return get_dl_run(client, experiment_id, user_id, run_id)

    def delete_run(self, user_id: int, run_id: str) -> None:
        with self._lock:
            client, experiment_id = self._open()
            delete_dl_run(client, experiment_id, user_id, run_id)


_history: DlHistory | None = None


def get_dl_history() -> DlHistory:
    """FastAPI dependency. One shared history for the whole app."""
    global _history
    if _history is None:
        from src.core.config import get_settings
        from src.mlops.tracking import MLRUNS_DIR

        _history = DlHistory(MLRUNS_DIR, get_settings().dl_mlflow_experiment)
    return _history