"""Phase 23D: ML Lab runs in the Phase 15 MLflow store (real temporary SQLite store, no server)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.core.exceptions import NotFoundError
from src.ml_lab import preprocessing as pp
from src.ml_lab import training as tr
from src.ml_lab.history import MlflowHistory
from src.mlops import tracking

DATASET = "a" * 32


def small_result() -> dict:
    rng = np.random.default_rng(1)
    label = np.where(np.arange(60) % 2 == 0, "yes", "no")
    frame = pd.DataFrame(
        {"x": np.where(label == "yes", 4.0, -4.0) + rng.normal(0, 1, 60), "label": label}
    )
    pre = pp.PreprocessConfig.from_dict({"task": "classification", "target": "label"})
    config = tr.TrainConfig.from_dict("classification", {"algorithm": "decision_tree"})
    return tr.train(frame, pre, config)


@pytest.fixture
def store(tmp_path):
    return tracking.open_store(tmp_path / "mlruns", tracking.ML_EXPERIMENT_NAME)


def log(client, experiment_id, user_id=1, dataset_id=DATASET, name="people.csv", result=None):
    return tracking.log_ml_run(
        client,
        experiment_id,
        user_id=user_id,
        dataset_id=dataset_id,
        dataset_name=name,
        result=result or small_result(),
    )


# ----------------------------------------------------------- Phase 15 safety
def test_default_experiment_is_still_the_evaluation_one(tmp_path):
    client, experiment_id = tracking.open_store(tmp_path / "mlruns")
    assert client.get_experiment(experiment_id).name == tracking.EXPERIMENT_NAME == "omnigen-evaluation"


def test_two_experiments_live_in_one_store(tmp_path):
    folder = tmp_path / "mlruns"
    _client, evaluation = tracking.open_store(folder)
    client, ml = tracking.open_store(folder, tracking.ML_EXPERIMENT_NAME)
    assert evaluation != ml
    assert client.get_experiment(ml).name == "omnigen-ml-lab"
    again, same = tracking.open_store(folder, tracking.ML_EXPERIMENT_NAME)
    assert same == ml  # opening twice does not create a second experiment


def test_phase_15_report_logging_still_works(tmp_path):
    reports = tmp_path / "eval_reports"
    reports.mkdir()
    (reports / "rag_eval_1.json").write_text(
        json.dumps({"summary": {"faithfulness": 0.5}, "top_k": 4}), encoding="utf-8"
    )
    result = tracking.log_reports(reports, tmp_path / "mlruns")
    assert result["logged"] == ["rag_eval_1.json"]
    assert tracking.log_reports(reports, tmp_path / "mlruns")["skipped"] == ["rag_eval_1.json"]


# ------------------------------------------------------------------ logging
def test_split_ml_result_params_and_metrics():
    params, metrics = tracking.split_ml_result(small_result())
    assert params["kind"] == "ml" and params["task"] == "classification"
    assert params["algorithm"] == "decision_tree" and params["target"] == "label"
    assert params["model.max_depth"] == "5" and params["scaling"] == "standard"
    assert params["test_size"] == "0.2" and params["random_state"] == "42"
    assert 0 <= metrics["accuracy"] <= 1 and "train_seconds" in metrics
    assert all(isinstance(value, float) for value in metrics.values())


def test_none_and_non_finite_metrics_are_skipped():
    result = {"task": "clustering", "algorithm": "kmeans", "metrics": {"silhouette": None, "a": float("nan"), "b": float("inf"), "n": 3, "flag": True}}
    _params, metrics = tracking.split_ml_result(result)
    assert metrics == {"n": 3.0}


def test_clustering_result_without_split_can_be_logged(store):
    client, experiment_id = store
    result = {"task": "clustering", "algorithm": "kmeans", "target": None, "split": None, "params": {"n_clusters": 3},
              "metrics": {"silhouette": 0.8, "noise_points": 0}, "charts": {}, "notes": []}
    run_id = log(client, experiment_id, result=result)
    summary = tracking.get_ml_run(client, experiment_id, 1, run_id)
    assert summary["metrics"]["silhouette"] == 0.8 and "target" not in summary["params"]


def test_log_and_read_back(store):
    client, experiment_id = store
    result = small_result()
    run_id = log(client, experiment_id, result=result)
    summary = tracking.get_ml_run(client, experiment_id, 1, run_id)
    assert summary["run_id"] == run_id and summary["status"] == "FINISHED"
    assert summary["dataset_id"] == DATASET and summary["dataset_name"] == "people.csv"
    assert summary["task"] == "classification" and summary["algorithm"] == "decision_tree"
    assert summary["name"] == "classification-decision_tree-people"
    assert summary["metrics"]["accuracy"] == pytest.approx(result["metrics"]["accuracy"])
    assert summary["result"] == json.loads(json.dumps(result))  # the full result round-trips


def test_bad_dataset_id_is_refused(store):
    client, experiment_id = store
    with pytest.raises(ValueError):
        log(client, experiment_id, dataset_id="../x")


def test_failed_logging_marks_the_run_failed(store, monkeypatch):
    client, experiment_id = store

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(client, "log_dict", boom)
    with pytest.raises(RuntimeError):
        log(client, experiment_id)
    runs = client.search_runs([experiment_id])
    assert len(runs) == 1 and runs[0].info.status == "FAILED"


# ------------------------------------------------------------------ history
def test_list_is_per_user_newest_first_and_limited(store):
    client, experiment_id = store
    first = log(client, experiment_id, user_id=1)
    other = log(client, experiment_id, user_id=2)
    second = log(client, experiment_id, user_id=1)
    mine = tracking.list_ml_runs(client, experiment_id, 1)
    assert [r["run_id"] for r in mine] == [second, first]
    assert [r["run_id"] for r in tracking.list_ml_runs(client, experiment_id, 2)] == [other]
    assert tracking.list_ml_runs(client, experiment_id, 3) == []
    assert len(tracking.list_ml_runs(client, experiment_id, 1, limit=1)) == 1
    assert all("result" not in r for r in mine)  # the list stays small


def test_other_user_cannot_read_or_delete(store):
    client, experiment_id = store
    run_id = log(client, experiment_id, user_id=1)
    with pytest.raises(NotFoundError):
        tracking.get_ml_run(client, experiment_id, 2, run_id)
    with pytest.raises(NotFoundError):
        tracking.delete_ml_run(client, experiment_id, 2, run_id)
    assert tracking.get_ml_run(client, experiment_id, 1, run_id)["run_id"] == run_id


@pytest.mark.parametrize("bad", ["", "abc", "../x", "G" * 32, "a" * 31, "a" * 33, "0" * 32, None, 5])
def test_bad_run_ids_are_404(store, bad):
    client, experiment_id = store
    with pytest.raises(NotFoundError):
        tracking.get_ml_run(client, experiment_id, 1, bad)


def test_a_run_of_another_experiment_is_not_visible(tmp_path):
    folder = tmp_path / "mlruns"
    client, evaluation = tracking.open_store(folder)
    _client, ml = tracking.open_store(folder, tracking.ML_EXPERIMENT_NAME)
    foreign = client.create_run(evaluation, tags={"user_id": "1"}).info.run_id  # same user id tag
    with pytest.raises(NotFoundError):
        tracking.get_ml_run(client, ml, 1, foreign)
    assert tracking.list_ml_runs(client, ml, 1) == []


def test_delete_removes_the_run(store):
    client, experiment_id = store
    run_id = log(client, experiment_id)
    tracking.delete_ml_run(client, experiment_id, 1, run_id)
    assert tracking.list_ml_runs(client, experiment_id, 1) == []
    with pytest.raises(NotFoundError):
        tracking.get_ml_run(client, experiment_id, 1, run_id)
    with pytest.raises(NotFoundError):
        tracking.delete_ml_run(client, experiment_id, 1, run_id)


def test_missing_result_file_gives_none_not_a_crash(store, monkeypatch):
    client, experiment_id = store
    run_id = log(client, experiment_id)

    def broken(*args, **kwargs):
        raise OSError("gone")

    monkeypatch.setattr(client, "download_artifacts", broken)
    assert tracking.get_ml_run(client, experiment_id, 1, run_id)["result"] is None


def test_mlflow_history_wrapper_end_to_end(tmp_path):
    history = MlflowHistory(tmp_path / "mlruns", "omnigen-ml-lab")
    run_id = history.log(user_id=5, dataset_id=DATASET, dataset_name="d.csv", result=small_result())
    assert [r["run_id"] for r in history.list_runs(5)] == [run_id]
    assert history.get_run(5, run_id)["result"]["algorithm"] == "decision_tree"
    with pytest.raises(NotFoundError):
        history.get_run(6, run_id)
    history.delete_run(5, run_id)
    assert history.list_runs(5) == []


def test_settings_for_jobs_and_experiment():
    from src.core.config import Settings

    settings = Settings(database_url="x", secret_key="k" * 32, _env_file=None)
    assert settings.ml_max_active_jobs_per_user == 2
    assert settings.ml_max_queue == 10
    assert settings.ml_max_jobs_kept_per_user == 30
    assert settings.ml_mlflow_experiment == "omnigen-ml-lab"