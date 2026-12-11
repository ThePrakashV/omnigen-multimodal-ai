"""Tests of the Deep Learning Studio history (Phase 24C): real MLflow in a temp folder."""
import json

import pytest

from src.core.exceptions import NotFoundError
from src.dl_studio import history as history_module
from src.dl_studio.history import (
    DlHistory,
    epoch_metrics,
    split_dl_result,
)


def fake_result(epochs: int = 3, **extra) -> dict:
    result = {
        "kind": "dl",
        "arch": "ann",
        "task": "classification",
        "dataset": {"name": "tabular_classification", "n_train": 480, "n_val": 120},
        "spec": {"arch": "ann", "task": "classification", "dropout": 0.1, "hidden_sizes": [32, 16], "activation": "relu"},
        "config": {"dataset": "tabular_classification", "epochs": epochs, "batch_size": 64, "learning_rate": 0.01, "optimizer": "adam", "seed": 42},
        "model": {"parameters": 1234, "structure": ["net: Sequential"]},
        "metric_name": "accuracy",
        "history": [
            {"epoch": i + 1, "train_loss": 1.0 / (i + 1), "val_loss": 1.1 / (i + 1), "train_metric": 0.5 + 0.1 * i, "val_metric": 0.4 + 0.1 * i, "seconds": 0.1}
            for i in range(epochs)
        ],
        "epochs_done": epochs,
        "best_epoch": epochs,
        "metrics": {"accuracy": 0.8, "train_accuracy": 0.85, "baseline_accuracy": 0.33},
        "notes": [],
        "resources": {"available": True, "wall_seconds": 1.5, "peak_rss_mb": 410.2, "avg_cpu_percent": 55.0, "peak_cpu_percent": 80.0, "threads": 4, "start_rss_mb": None},
        "train_seconds": 1.2,
    }
    result.update(extra)
    return result


@pytest.fixture
def history(tmp_path):
    return DlHistory(tmp_path / "mlruns", "omnigen-dl-studio-test")


# ---------- pure helpers (no MLflow) ----------


def test_split_result_params_and_metrics():
    params, metrics = split_dl_result(fake_result())
    assert params["kind"] == "dl" and params["arch"] == "ann" and params["dataset"] == "tabular_classification"
    assert params["n_parameters"] == "1234"
    assert params["model.hidden_sizes"] == "[32, 16]" and params["model.dropout"] == "0.1"
    assert params["train.epochs"] == "3" and params["train.optimizer"] == "adam"
    assert "model.arch" not in params and "train.dataset" not in params
    assert metrics["accuracy"] == 0.8 and metrics["train_seconds"] == 1.2
    assert metrics["resources.peak_rss_mb"] == 410.2 and metrics["epochs_done"] == 3.0
    assert "resources.threads" not in metrics and "resources.start_rss_mb" not in metrics


def test_split_result_skips_missing_and_non_finite_values():
    result = fake_result()
    result["metrics"] = {"accuracy": float("nan"), "ok": 1.0, "flag": True}
    result["resources"] = {"available": False, "peak_rss_mb": None}
    params, metrics = split_dl_result(result)
    assert "accuracy" not in metrics and "flag" not in metrics and metrics["ok"] == 1.0
    assert not any(key.startswith("resources.") for key in metrics)


def test_epoch_metrics_have_one_step_per_epoch():
    rows = epoch_metrics(fake_result(epochs=4))
    names = {name for name, _value, _step in rows}
    assert names == {"epoch.train_loss", "epoch.val_loss", "epoch.train_accuracy", "epoch.val_accuracy"}
    assert sorted({step for _n, _v, step in rows}) == [1, 2, 3, 4]
    assert len(rows) == 16


def test_epoch_metrics_use_the_metric_name_of_the_task():
    rows = epoch_metrics(fake_result(metric_name="rmse"))
    assert "epoch.val_rmse" in {name for name, _v, _s in rows}


def test_epoch_metrics_of_a_result_without_history_is_empty():
    assert epoch_metrics({"metric_name": "accuracy"}) == []


# ---------- real MLflow store in a temp folder ----------


def test_log_then_list_and_get(history):
    run_id = history.log(user_id=1, result=fake_result())
    assert len(run_id) == 32

    runs = history.list_runs(1)
    assert [r["run_id"] for r in runs] == [run_id]
    summary = runs[0]
    assert summary["arch"] == "ann" and summary["task"] == "classification" and summary["status"] == "FINISHED"
    assert summary["metrics"]["accuracy"] == 0.8
    assert not any(key.startswith("epoch.") for key in summary["metrics"])
    json.dumps(runs)

    full = history.get_run(1, run_id)
    assert full["result"]["history"][2]["epoch"] == 3
    assert full["result"]["metrics"]["accuracy"] == 0.8


def test_every_epoch_is_a_metric_step_in_mlflow(history):
    run_id = history.log(user_id=1, result=fake_result(epochs=3))
    client, _experiment = history._open()
    points = client.get_metric_history(run_id, "epoch.val_loss")
    assert [p.step for p in sorted(points, key=lambda p: p.step)] == [1, 2, 3]
    assert sorted(p.value for p in points) == pytest.approx([1.1 / 3, 1.1 / 2, 1.1])


def test_runs_of_other_users_are_invisible(history):
    run_id = history.log(user_id=1, result=fake_result())
    assert history.list_runs(2) == []
    with pytest.raises(NotFoundError):
        history.get_run(2, run_id)
    with pytest.raises(NotFoundError):
        history.delete_run(2, run_id)
    assert len(history.list_runs(1)) == 1


def test_list_is_newest_first_and_limited(history):
    first = history.log(user_id=1, result=fake_result())
    second = history.log(user_id=1, result=fake_result())
    assert [r["run_id"] for r in history.list_runs(1)] == [second, first]
    assert [r["run_id"] for r in history.list_runs(1, limit=1)] == [second]


def test_delete_removes_the_run(history):
    run_id = history.log(user_id=1, result=fake_result())
    history.delete_run(1, run_id)
    assert history.list_runs(1) == []
    with pytest.raises(NotFoundError):
        history.get_run(1, run_id)


@pytest.mark.parametrize("bad", ["", "abc", "../x", "g" * 32, "0" * 31, None, 5])
def test_bad_run_ids_look_like_missing_runs(history, bad):
    history.log(user_id=1, result=fake_result())
    with pytest.raises(NotFoundError):
        history.get_run(1, bad)


def test_unknown_but_well_formed_run_id_is_not_found(history):
    history.log(user_id=1, result=fake_result())
    with pytest.raises(NotFoundError):
        history.get_run(1, "0" * 32)


def test_a_failed_log_ends_the_run_as_failed(history, monkeypatch):
    history.log(user_id=1, result=fake_result())  # opens the store
    client, experiment_id = history._open()

    def boom(*_args, **_kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(client, "log_dict", boom)
    with pytest.raises(RuntimeError):
        history_module.log_dl_run(client, experiment_id, user_id=1, result=fake_result())
    statuses = {r["status"] for r in history.list_runs(1)}
    assert "FAILED" in statuses