"""MLflow tracking helpers (Phase 15A, extended in Phase 23D). Pure functions plus a small logger.

Phase 15A reads the JSON reports of Phase 14 (eval_reports) and logs each one as an MLflow run.
Phase 23D adds the ML Research Lab runs to the SAME local store (another experiment), so
there is still only one tracking setup. The store is a local SQLite file, so no MLflow
server is needed.
"""

import json
import logging
import math
import re
import tempfile
from pathlib import Path

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.core.exceptions import NotFoundError

logger = logging.getLogger("omnigen.mlops")

BACKEND = Path(__file__).resolve().parents[2]
REPORT_DIR = BACKEND / "eval_reports"
MLRUNS_DIR = BACKEND / "mlruns"
EXPERIMENT_NAME = "omnigen-evaluation"
ML_EXPERIMENT_NAME = "omnigen-ml-lab"  # Phase 23D: one experiment for all ML Lab runs

PARAM_KEYS = (
    "chat_model",
    "embed_model",
    "top_k",
    "suite",
    "document",
    "max_steps",
    "created",
)

_RUN_ID = re.compile(r"[0-9a-f]{32}")
_DATASET_ID = re.compile(r"[0-9a-f]{32}")
RESULT_FILE = "result.json"
MAX_RUN_NAME = 100


def report_kind(path: Path) -> str | None:
    """'rag' or 'agent' from the file name, None for any other file."""
    if path.name.startswith("rag_eval_"):
        return "rag"
    if path.name.startswith("agent_eval_"):
        return "agent"
    return None


def load_report(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("summary"), dict):
        raise ValueError("not an evaluation report (no summary)")
    return data


def split_report(report: dict, kind: str) -> tuple[dict[str, str], dict[str, float]]:
    """Params (text) and metrics (numbers) of one report."""
    params = {"kind": kind}
    for key in PARAM_KEYS:
        if key in report and report[key] is not None:
            params[key] = str(report[key])[:250]
    metrics: dict[str, float] = {}
    for key, value in report["summary"].items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            metrics[key] = float(value)
    return params, metrics


def open_store(
    mlruns_dir: Path, experiment_name: str = EXPERIMENT_NAME
) -> tuple[MlflowClient, str]:
    """Open (or create) the local store and one experiment. Returns client and experiment id.

    The default is the Phase 15 evaluation experiment, so existing callers do not change.
    """
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    uri = "sqlite:///" + (mlruns_dir / "mlflow.db").resolve().as_posix()
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is not None:
        return client, experiment.experiment_id
    artifacts = (mlruns_dir / "artifacts").resolve().as_uri()
    return client, client.create_experiment(experiment_name, artifact_location=artifacts)


def already_logged(client: MlflowClient, experiment_id: str, file_name: str) -> bool:
    runs = client.search_runs(
        [experiment_id], filter_string=f"tags.report_file = '{file_name}'", max_results=1
    )
    return len(runs) > 0


def log_one(client: MlflowClient, experiment_id: str, path: Path, kind: str) -> str:
    report = load_report(path)
    params, metrics = split_report(report, kind)
    run = client.create_run(
        experiment_id, run_name=path.stem, tags={"report_file": path.name, "kind": kind}
    )
    run_id = run.info.run_id
    try:
        for key, value in params.items():
            client.log_param(run_id, key, value)
        for key, value in metrics.items():
            client.log_metric(run_id, key, value)
        client.log_artifact(run_id, str(path))
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return run_id


def log_reports(report_dir: Path, mlruns_dir: Path) -> dict[str, list]:
    """Log every report in report_dir once. Never raises for one bad file."""
    result: dict[str, list] = {"logged": [], "skipped": [], "failed": []}
    if not report_dir.is_dir():
        return result
    files = sorted(report_dir.glob("*.json"))
    if not files:
        return result

    client, experiment_id = open_store(mlruns_dir)
    for path in files:
        kind = report_kind(path)
        if kind is None:
            result["failed"].append((path.name, "unknown report type"))
            continue
        try:
            if already_logged(client, experiment_id, path.name):
                result["skipped"].append(path.name)
                continue
            log_one(client, experiment_id, path, kind)
            result["logged"].append(path.name)
        except Exception as exc:
            logger.warning("Could not log %s: %s", path.name, type(exc).__name__)
            result["failed"].append((path.name, f"{type(exc).__name__}: {str(exc)[:120]}"))
    return result


# ---------------------------------------------------------------------------
# Phase 23D: ML Research Lab runs. Only the result of a training run is stored
# (settings, scores, chart data). The fitted model is NOT saved: a pickle file would
# run code when it is loaded, so it is never written or read.
# ---------------------------------------------------------------------------


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def split_ml_result(result: dict) -> tuple[dict[str, str], dict[str, float]]:
    """Params (text) and metrics (numbers) of one training result. None values are skipped."""
    params: dict[str, str] = {"kind": "ml"}

    def put(key: str, value: object) -> None:
        if value is not None:
            params[key] = str(value)[:250]

    put("task", result.get("task"))
    put("algorithm", result.get("algorithm"))
    put("target", result.get("target"))
    put("rows_used", result.get("rows_used"))
    split = result.get("split") or {}
    put("test_size", split.get("test_size"))
    put("random_state", split.get("random_state"))
    for key, value in (result.get("preprocessing") or {}).items():
        put(key, value)
    for key, value in (result.get("params") or {}).items():
        put(f"model.{key}", value)

    metrics: dict[str, float] = {}
    for key, value in (result.get("metrics") or {}).items():
        if _is_number(value):
            metrics[key] = float(value)
    if _is_number(result.get("train_seconds")):
        metrics["train_seconds"] = float(result["train_seconds"])
    return params, metrics


def log_ml_run(
    client: MlflowClient,
    experiment_id: str,
    *,
    user_id: int,
    dataset_id: str,
    dataset_name: str,
    result: dict,
) -> str:
    """One finished training result becomes one MLflow run. Returns the run id."""
    if not _DATASET_ID.fullmatch(dataset_id):
        raise ValueError("bad dataset id")
    params, metrics = split_ml_result(result)
    stem = dataset_name.rsplit(".", 1)[0] if dataset_name.lower().endswith(".csv") else dataset_name
    run_name = f"{result.get('task')}-{result.get('algorithm')}-{stem}"[:MAX_RUN_NAME]
    tags = {
        "kind": "ml",
        "user_id": str(int(user_id)),
        "dataset_id": dataset_id,
        "dataset_name": dataset_name[:250],
        "task": str(result.get("task")),
        "algorithm": str(result.get("algorithm")),
    }
    run = client.create_run(experiment_id, run_name=run_name, tags=tags)
    run_id = run.info.run_id
    try:
        for key, value in params.items():
            client.log_param(run_id, key, value)
        for key, value in metrics.items():
            client.log_metric(run_id, key, value)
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
        "dataset_id": tags.get("dataset_id"),
        "dataset_name": tags.get("dataset_name"),
        "task": tags.get("task"),
        "algorithm": tags.get("algorithm"),
        "params": dict(run.data.params),
        "metrics": {key: float(value) for key, value in run.data.metrics.items()},
    }


def list_ml_runs(
    client: MlflowClient, experiment_id: str, user_id: int, limit: int = 50
) -> list[dict]:
    """The user's runs, newest first. The user id is an int, so the filter cannot be injected."""
    runs = client.search_runs(
        [experiment_id],
        filter_string=f"tags.user_id = '{int(user_id)}'",
        max_results=max(1, min(int(limit), 200)),
        order_by=["attributes.start_time DESC"],
    )
    return [_run_summary(run) for run in runs]


def _owned_run(client: MlflowClient, experiment_id: str, user_id: int, run_id: str):
    """The run, or NotFoundError. A missing run and someone else's run look the same."""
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


def get_ml_run(client: MlflowClient, experiment_id: str, user_id: int, run_id: str) -> dict:
    """Summary of one run plus the full stored result (charts included)."""
    run = _owned_run(client, experiment_id, user_id, run_id)
    summary = _run_summary(run)
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = client.download_artifacts(run_id, RESULT_FILE, folder)
            summary["result"] = json.loads(Path(path).read_text(encoding="utf-8"))
    except (MlflowException, OSError, ValueError):
        logger.warning("ML run result file is missing or unreadable: %s", run_id)
        summary["result"] = None
    return summary


def delete_ml_run(client: MlflowClient, experiment_id: str, user_id: int, run_id: str) -> None:
    _owned_run(client, experiment_id, user_id, run_id)
    client.delete_run(run_id)