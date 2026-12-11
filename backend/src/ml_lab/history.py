"""Experiment history of the ML Lab (Phase 23D).

A thin wrapper over src/mlops/tracking.py (Phase 15), so there is no second tracking
setup. MLflow is imported only when it is first needed, so the server starts quickly.
Blocking calls (SQLite): the job manager and the routes call them with asyncio.to_thread.
One lock serialises the calls, because one SQLite file is shared.
"""
import threading
from pathlib import Path


class MlflowHistory:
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
        return tracking, self._client, self._experiment_id

    def log(self, *, user_id: int, dataset_id: str, dataset_name: str, result: dict) -> str:
        with self._lock:
            tracking, client, experiment_id = self._open()
            return tracking.log_ml_run(
                client,
                experiment_id,
                user_id=user_id,
                dataset_id=dataset_id,
                dataset_name=dataset_name,
                result=result,
            )

    def list_runs(self, user_id: int, limit: int = 50) -> list[dict]:
        with self._lock:
            tracking, client, experiment_id = self._open()
            return tracking.list_ml_runs(client, experiment_id, user_id, limit)

    def get_run(self, user_id: int, run_id: str) -> dict:
        with self._lock:
            tracking, client, experiment_id = self._open()
            return tracking.get_ml_run(client, experiment_id, user_id, run_id)

    def delete_run(self, user_id: int, run_id: str) -> None:
        with self._lock:
            tracking, client, experiment_id = self._open()
            tracking.delete_ml_run(client, experiment_id, user_id, run_id)


_history: MlflowHistory | None = None


def get_ml_history() -> MlflowHistory:
    """FastAPI dependency. One shared history for the whole app."""
    global _history
    if _history is None:
        from src.core.config import get_settings
        from src.mlops.tracking import MLRUNS_DIR

        _history = MlflowHistory(MLRUNS_DIR, get_settings().ml_mlflow_experiment)
    return _history