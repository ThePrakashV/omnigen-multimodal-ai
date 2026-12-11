"""Tests of the training loop (Phase 24B). Tiny datasets, few epochs, CPU only."""
import json
import threading
import time

import pytest
import torch

from src.core.exceptions import BadRequestError
from src.dl_studio import trainer
from src.dl_studio.models import count_parameters
from src.dl_studio.specs import ModelSpec
from src.dl_studio.trainer import (
    TrainConfig,
    TrainingCancelled,
    TrainingDiverged,
    TrainLimits,
    train_model,
)

LIMITS = TrainLimits(threads=2)


def spec(arch: str, **extra) -> ModelSpec:
    return ModelSpec.from_dict({"arch": arch, **extra})


def cfg(dataset: str, **extra) -> TrainConfig:
    return TrainConfig.from_dict({"dataset": dataset, **extra}, LIMITS)


# ---------- settings ----------


def test_config_defaults():
    config = TrainConfig.from_dict({"dataset": "digits"})
    assert (config.epochs, config.batch_size, config.optimizer, config.seed) == (10, 64, "adam", 42)
    assert config.learning_rate == 0.01


def test_config_to_dict_round_trip():
    config = cfg("digits", epochs=3, batch_size=16, learning_rate=0.05, optimizer="sgd", seed=7)
    assert TrainConfig.from_dict(config.to_dict(), LIMITS) == config


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "digits",
        {},
        {"dataset": ""},
        {"dataset": 5},
        {"dataset": "digits", "unknown": 1},
        {"dataset": "digits", "epochs": 0},
        {"dataset": "digits", "epochs": 31},
        {"dataset": "digits", "epochs": True},
        {"dataset": "digits", "epochs": 2.5},
        {"dataset": "digits", "batch_size": 0},
        {"dataset": "digits", "batch_size": 257},
        {"dataset": "digits", "learning_rate": 0},
        {"dataset": "digits", "learning_rate": 2.0},
        {"dataset": "digits", "learning_rate": float("nan")},
        {"dataset": "digits", "learning_rate": True},
        {"dataset": "digits", "learning_rate": "0.1"},
        {"dataset": "digits", "optimizer": "rmsprop"},
        {"dataset": "digits", "seed": -1},
        {"dataset": "digits", "seed": 2**31},
    ],
)
def test_bad_config_is_refused(bad):
    with pytest.raises(BadRequestError):
        TrainConfig.from_dict(bad)


def test_epoch_limit_comes_from_the_limits():
    small = TrainLimits(max_epochs=5)
    TrainConfig.from_dict({"dataset": "digits", "epochs": 5}, small)
    with pytest.raises(BadRequestError):
        TrainConfig.from_dict({"dataset": "digits", "epochs": 6}, small)


def test_check_finite():
    assert trainer.check_finite(1.5) == 1.5
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(TrainingDiverged):
            trainer.check_finite(bad)


# ---------- learning ----------


def test_ann_learns_a_table():
    out = train_model(spec("ann"), cfg("tabular_classification", epochs=15, batch_size=32), limits=LIMITS)
    history = out.result["history"]
    assert len(history) == 15
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    metrics = out.result["metrics"]
    assert metrics["accuracy"] > metrics["baseline_accuracy"] + 0.2


def test_cnn_learns_digits():
    out = train_model(spec("cnn"), cfg("digits", epochs=5, batch_size=32), limits=LIMITS)
    assert out.result["metrics"]["accuracy"] > 0.5


def test_ann_can_read_digits_as_a_flat_vector():
    out = train_model(spec("ann"), cfg("digits", epochs=5, batch_size=32), limits=LIMITS)
    assert out.result["metrics"]["accuracy"] > 0.5


@pytest.mark.parametrize("arch", ["rnn", "lstm", "transformer"])
def test_sequence_networks_run_on_waves(arch):
    out = train_model(spec(arch), cfg("waves", epochs=3, batch_size=32), limits=LIMITS)
    assert len(out.result["history"]) == 3
    for row in out.result["history"]:
        assert all(
            isinstance(row[key], float) and row[key] == row[key]  # a number, not NaN
            for key in ("train_loss", "val_loss", "train_metric", "val_metric")
        )
    assert 0.0 <= out.result["metrics"]["accuracy"] <= 1.0


def test_ann_regression_beats_the_baseline():
    out = train_model(
        spec("ann", task="regression"),
        cfg("tabular_regression", epochs=25, batch_size=32),
        limits=LIMITS,
    )
    metrics = out.result["metrics"]
    assert metrics["rmse"] < metrics["baseline_rmse"]
    assert metrics["r2"] > 0.3
    assert out.result["metric_name"] == "rmse"
    assert "confusion_matrix" not in out.result


def test_lstm_regression_runs_on_sine_next():
    out = train_model(
        spec("lstm", task="regression"), cfg("sine_next", epochs=3, batch_size=32), limits=LIMITS
    )
    assert len(out.result["history"]) == 3


# ---------- cancel and progress ----------


def test_cancel_before_the_first_batch():
    stop = threading.Event()
    stop.set()
    with pytest.raises(TrainingCancelled) as caught:
        train_model(spec("ann"), cfg("tabular_classification"), limits=LIMITS, cancel=stop)
    assert caught.value.epochs_done == 0


def test_cancel_after_the_first_epoch():
    stop = threading.Event()
    seen = []

    def on_epoch(entry):
        seen.append(entry["epoch"])
        stop.set()

    with pytest.raises(TrainingCancelled) as caught:
        train_model(
            spec("ann"),
            cfg("tabular_classification", epochs=10),
            limits=LIMITS,
            cancel=stop,
            on_epoch=on_epoch,
        )
    assert seen == [1]
    assert caught.value.epochs_done == 1


def test_cancel_from_another_thread_stops_a_long_run_quickly():
    stop = threading.Event()
    timer = threading.Timer(0.3, stop.set)
    started = time.perf_counter()
    timer.start()
    try:
        with pytest.raises(TrainingCancelled) as caught:
            train_model(
                spec("cnn"), cfg("digits", epochs=30, batch_size=16), limits=LIMITS, cancel=stop
            )
    finally:
        timer.cancel()
    assert caught.value.epochs_done < 30
    assert time.perf_counter() - started < 10


def test_threads_are_restored_even_after_a_cancel():
    before = torch.get_num_threads()
    stop = threading.Event()
    stop.set()
    other = 1 if before != 1 else 2
    with pytest.raises(TrainingCancelled):
        train_model(
            spec("ann"),
            cfg("tabular_classification"),
            limits=TrainLimits(threads=other),
            cancel=stop,
        )
    assert torch.get_num_threads() == before


def test_progress_callback_is_called_once_per_epoch():
    rows = []
    train_model(
        spec("ann"), cfg("tabular_classification", epochs=4), limits=LIMITS, on_epoch=rows.append
    )
    assert [row["epoch"] for row in rows] == [1, 2, 3, 4]
    assert all(set(row) >= {"train_loss", "val_loss", "train_metric", "val_metric", "seconds"} for row in rows)


def test_a_broken_progress_callback_does_not_stop_training():
    def broken(_entry):
        raise RuntimeError("listener is gone")

    out = train_model(
        spec("ann"), cfg("tabular_classification", epochs=2), limits=LIMITS, on_epoch=broken
    )
    assert out.result["epochs_done"] == 2


# ---------- reproducibility and refusals ----------


def test_same_seed_gives_the_same_curve_and_another_seed_does_not():
    def losses(seed: int) -> list[float]:
        out = train_model(spec("ann"), cfg("tabular_classification", epochs=3, seed=seed), limits=LIMITS)
        return [row["train_loss"] for row in out.result["history"]]

    assert losses(5) == pytest.approx(losses(5), abs=1e-5)
    assert losses(5) != pytest.approx(losses(6), abs=1e-5)


def test_task_must_match_the_dataset():
    with pytest.raises(BadRequestError, match="classification"):
        train_model(spec("ann", task="regression"), cfg("tabular_classification"), limits=LIMITS)


def test_architecture_must_fit_the_dataset():
    with pytest.raises(BadRequestError):
        train_model(spec("lstm"), cfg("digits"), limits=LIMITS)


def test_unknown_dataset_is_refused():
    with pytest.raises(BadRequestError):
        train_model(spec("ann"), cfg("nope"), limits=LIMITS)


def test_network_over_the_parameter_limit_is_refused():
    tiny = TrainLimits(threads=2, max_params=1000)
    with pytest.raises(BadRequestError, match="parameters"):
        train_model(spec("ann", hidden_sizes=[256, 256]), cfg("digits"), limits=tiny)


# ---------- the result ----------


def test_result_is_complete_and_json_safe():
    out = train_model(spec("ann"), cfg("tabular_classification", epochs=3), limits=LIMITS)
    result = out.result
    json.dumps(result)
    assert result["kind"] == "dl" and result["arch"] == "ann" and result["task"] == "classification"
    assert result["epochs_done"] == 3 and 1 <= result["best_epoch"] <= 3
    assert result["metric_name"] == "accuracy"
    assert set(result["metrics"]) == {"accuracy", "train_accuracy", "baseline_accuracy"}
    assert isinstance(result["notes"], list)
    assert result["spec"]["arch"] == "ann" and result["config"]["epochs"] == 3
    assert result["model"]["parameters"] == count_parameters(out.model)
    assert result["train_seconds"] >= 0
    resources = result["resources"]
    assert resources["threads"] == 2 and resources["wall_seconds"] > 0
    if resources["available"]:
        assert resources["peak_rss_mb"] > 0


def test_confusion_matrix_adds_up_to_the_validation_rows():
    out = train_model(spec("ann"), cfg("tabular_classification", epochs=3), limits=LIMITS)
    matrix = out.result["confusion_matrix"]
    assert len(matrix) == 3 and all(len(row) == 3 for row in matrix)
    assert sum(sum(row) for row in matrix) == out.result["dataset"]["n_val"]
    assert out.result["class_names"] == ["class_0", "class_1", "class_2"]


def test_the_trained_model_and_dataset_are_returned_for_export():
    out = train_model(spec("ann"), cfg("tabular_classification", epochs=2), limits=LIMITS)
    out.model.eval()
    with torch.no_grad():
        assert out.model(out.dataset.x_val).shape == (len(out.dataset.x_val), 3)
    assert out.dataset.info() == out.result["dataset"]


# ---------- honest notes (pure function, no training) ----------


def test_notes_warn_about_baseline_and_overfitting_for_classification():
    metrics = {"accuracy": 0.5, "baseline_accuracy": 0.5, "train_accuracy": 0.95}
    notes = trainer._notes("classification", metrics, [])
    assert any("baseline" in note for note in notes)
    assert any("overfitting" in note for note in notes)


def test_notes_are_empty_for_a_healthy_classifier():
    metrics = {"accuracy": 0.9, "baseline_accuracy": 0.33, "train_accuracy": 0.92}
    assert trainer._notes("classification", metrics, []) == []


def test_notes_warn_for_regression():
    metrics = {"rmse": 1.0, "baseline_rmse": 1.0, "r2": 0.0, "train_r2": 0.9}
    notes = trainer._notes("regression", metrics, [])
    assert any("baseline" in note for note in notes)
    assert any("overfitting" in note for note in notes)


def test_notes_warn_when_validation_loss_rises_again():
    history = [{"epoch": i + 1, "val_loss": v} for i, v in enumerate([1.0, 0.5, 0.8, 1.0, 1.2])]
    metrics = {"accuracy": 0.9, "baseline_accuracy": 0.3, "train_accuracy": 0.9}
    notes = trainer._notes("classification", metrics, history)
    assert any("epoch 2" in note for note in notes)