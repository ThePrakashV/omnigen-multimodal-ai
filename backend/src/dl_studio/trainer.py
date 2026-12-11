"""The training loop of the Deep Learning Studio (Phase 24B).

train_model() is a plain blocking function meant to run in a worker thread (the job queue
of Phase 24C does that). It
  - loads a built-in dataset (datasets.py) and builds the network (models.py),
  - trains with mini-batches and reports every finished epoch to a callback,
  - looks at a cancel flag before EVERY batch, so a cancel stops the run within a moment
    (Phase 23's scikit-learn jobs could not do this),
  - measures time, RAM and CPU of the run (resources.py),
  - stops with TrainingDiverged when the loss becomes NaN or infinite.

Honest results: a baseline (most common class, or predicting the mean) and the train score
are reported next to the validation score, with notes for overfitting.
Nothing from the request is executed and no file is written here.
"""
import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from src.core.exceptions import BadRequestError
from src.dl_studio.datasets import Dataset, load_dataset
from src.dl_studio.models import DEFAULT_MAX_PARAMS, build_model, model_summary
from src.dl_studio.resources import ResourceSampler
from src.dl_studio.specs import ModelSpec

logger = logging.getLogger("omnigen.dl_studio")

OPTIMIZERS = ("adam", "adamw", "sgd")
MIN_LEARNING_RATE = 1e-5
MAX_LEARNING_RATE = 1.0
MAX_SEED = 2**31 - 1
OVERFIT_GAP_CLASSIFICATION = 0.15  # train accuracy minus validation accuracy
OVERFIT_GAP_REGRESSION = 0.2  # train R2 minus validation R2
BASELINE_MARGIN = 0.02

_ALLOWED_KEYS = {"dataset", "epochs", "batch_size", "learning_rate", "optimizer", "seed"}

# on_epoch(entry): called after every finished epoch with one history row
EpochCallback = Callable[[dict], None]


class TrainingCancelled(Exception):
    """The cancel flag was set. epochs_done = how many epochs had finished completely."""

    def __init__(self, epochs_done: int) -> None:
        super().__init__("Training was cancelled")
        self.epochs_done = epochs_done


class TrainingDiverged(Exception):
    """The loss became NaN or infinite."""


@dataclass(frozen=True)
class TrainLimits:
    max_epochs: int = 30
    max_batch_size: int = 256
    max_params: int = DEFAULT_MAX_PARAMS
    threads: int = 4


@dataclass(frozen=True)
class TrainConfig:
    dataset: str
    epochs: int = 10
    batch_size: int = 64
    learning_rate: float = 0.01
    optimizer: str = "adam"
    seed: int = 42

    @classmethod
    def from_dict(cls, data: object, limits: TrainLimits = TrainLimits()) -> "TrainConfig":
        """Strict parsing of a request body: unknown keys and wrong types are refused."""
        if not isinstance(data, dict):
            raise BadRequestError("The training settings must be an object")
        unknown = sorted(str(key) for key in set(data) - _ALLOWED_KEYS)
        if unknown:
            raise BadRequestError(f"Unknown setting(s): {', '.join(unknown)}")

        dataset = data.get("dataset")
        if not isinstance(dataset, str) or not dataset:
            raise BadRequestError("'dataset' is required")

        def whole(key: str, default: int, low: int, high: int) -> int:
            value = data.get(key, default)
            if isinstance(value, bool) or not isinstance(value, int):
                raise BadRequestError(f"'{key}' must be a whole number")
            if not low <= value <= high:
                raise BadRequestError(f"'{key}' must be between {low} and {high}")
            return value

        learning_rate = data.get("learning_rate", 0.01)
        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate)
            or not MIN_LEARNING_RATE <= learning_rate <= MAX_LEARNING_RATE
        ):
            raise BadRequestError(
                f"'learning_rate' must be a number between {MIN_LEARNING_RATE} and {MAX_LEARNING_RATE}"
            )
        optimizer = data.get("optimizer", "adam")
        if optimizer not in OPTIMIZERS:
            raise BadRequestError(f"'optimizer' must be one of: {', '.join(OPTIMIZERS)}")

        return cls(
            dataset=dataset,
            epochs=whole("epochs", 10, 1, limits.max_epochs),
            batch_size=whole("batch_size", 64, 1, limits.max_batch_size),
            learning_rate=float(learning_rate),
            optimizer=optimizer,
            seed=whole("seed", 42, 0, MAX_SEED),
        )

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "optimizer": self.optimizer,
            "seed": self.seed,
        }


@dataclass
class TrainOutcome:
    """result is JSON-safe (for the API and MLflow). model and dataset stay in memory (export)."""

    result: dict
    model: nn.Module
    dataset: Dataset


def check_finite(value: float) -> float:
    if not math.isfinite(value):
        raise TrainingDiverged(
            "The loss became NaN or infinite. Try a smaller learning rate or another optimizer."
        )
    return value


def _check_cancel(cancel: threading.Event | None, epochs_done: int) -> None:
    if cancel is not None and cancel.is_set():
        raise TrainingCancelled(epochs_done)


def _make_optimizer(name: str, parameters, learning_rate: float) -> torch.optim.Optimizer:
    if name == "adam":
        return torch.optim.Adam(parameters, lr=learning_rate)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=learning_rate)
    return torch.optim.SGD(parameters, lr=learning_rate, momentum=0.9)


def _metric_from_outputs(task: str, outputs: torch.Tensor, targets: torch.Tensor) -> float:
    """Accuracy for classification, RMSE for regression."""
    if task == "classification":
        return float((outputs.argmax(dim=1) == targets).float().mean().item())
    return float(torch.sqrt(torch.mean((outputs - targets) ** 2)).item())


def _evaluate(
    model: nn.Module,
    loss_fn: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
) -> tuple[float, torch.Tensor]:
    """Average loss and all outputs for a whole set (eval mode, no gradients)."""
    model.eval()
    total, outputs = 0.0, []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            out = model(x[start : start + batch_size])
            total += loss_fn(out, y[start : start + batch_size]).item() * len(out)
            outputs.append(out)
    return total / len(x), torch.cat(outputs)


def _r2(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    residual = torch.sum((targets - outputs) ** 2).item()
    total = torch.sum((targets - targets.mean()) ** 2).item()
    return 1.0 - residual / total if total > 1e-12 else 0.0


def _final_metrics(
    task: str, dataset: Dataset, train_out: torch.Tensor, val_out: torch.Tensor
) -> dict[str, float]:
    if task == "classification":
        majority = int(torch.bincount(dataset.y_train).argmax().item())
        return {
            "accuracy": _metric_from_outputs(task, val_out, dataset.y_val),
            "train_accuracy": _metric_from_outputs(task, train_out, dataset.y_train),
            "baseline_accuracy": float((dataset.y_val == majority).float().mean().item()),
        }
    baseline = dataset.y_train.mean()
    return {
        "rmse": _metric_from_outputs(task, val_out, dataset.y_val),
        "mae": float(torch.mean(torch.abs(val_out - dataset.y_val)).item()),
        "r2": _r2(val_out, dataset.y_val),
        "train_rmse": _metric_from_outputs(task, train_out, dataset.y_train),
        "train_r2": _r2(train_out, dataset.y_train),
        "baseline_rmse": float(torch.sqrt(torch.mean((dataset.y_val - baseline) ** 2)).item()),
    }


def _notes(task: str, metrics: dict[str, float], history: list[dict]) -> list[str]:
    notes: list[str] = []
    if task == "classification":
        if metrics["accuracy"] <= metrics["baseline_accuracy"] + BASELINE_MARGIN:
            notes.append(
                "The accuracy is not better than the baseline of always guessing the most "
                "common class. Train longer, change the learning rate or the network."
            )
        if metrics["train_accuracy"] - metrics["accuracy"] > OVERFIT_GAP_CLASSIFICATION:
            notes.append(
                "The train accuracy is much higher than the validation accuracy: the model "
                "may be overfitting. Try dropout, a smaller network or fewer epochs."
            )
    else:
        if metrics["rmse"] >= metrics["baseline_rmse"] * (1.0 - BASELINE_MARGIN):
            notes.append(
                "The error is not better than the baseline of always predicting the average. "
                "Train longer, change the learning rate or the network."
            )
        if metrics["train_r2"] - metrics["r2"] > OVERFIT_GAP_REGRESSION:
            notes.append(
                "The train R2 is much higher than the validation R2: the model may be "
                "overfitting. Try dropout, a smaller network or fewer epochs."
            )
    if len(history) >= 4:
        best = min(history, key=lambda row: row["val_loss"])
        if best["epoch"] < len(history) and history[-1]["val_loss"] > best["val_loss"] * 1.2:
            notes.append(
                f"The validation loss was lowest at epoch {best['epoch']} and rose afterwards. "
                "Fewer epochs may give a better model."
            )
    return notes


def _confusion_matrix(outputs: torch.Tensor, targets: torch.Tensor, classes: int) -> list[list[int]]:
    predicted = outputs.argmax(dim=1)
    counts = torch.bincount(targets * classes + predicted, minlength=classes * classes)
    return [[int(v) for v in row] for row in counts.reshape(classes, classes).tolist()]


def train_model(
    spec: ModelSpec,
    config: TrainConfig,
    *,
    limits: TrainLimits = TrainLimits(),
    cancel: threading.Event | None = None,
    on_epoch: EpochCallback | None = None,
    dataset: Dataset | None = None,
) -> TrainOutcome:
    """Train one network. Blocking. Raises BadRequestError (bad choice), TrainingCancelled or
    TrainingDiverged.

    dataset: a ready Dataset (the ML Lab bridge builds one from a table). Without it the
    built-in dataset named in config.dataset is loaded."""
    if dataset is None:
        dataset = load_dataset(config.dataset, spec.arch, config.seed)
    if spec.task != dataset.task:
        raise BadRequestError(
            f"The dataset '{dataset.name}' is a {dataset.task} task, but the model is set to "
            f"{spec.task}"
        )

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(limits.threads)
    try:
        with ResourceSampler() as sampler:
            torch.manual_seed(config.seed)
            model = build_model(spec, dataset.input_shape, dataset.output_dim, limits.max_params)
            loss_fn: nn.Module = nn.CrossEntropyLoss() if spec.task == "classification" else nn.MSELoss()
            optimizer = _make_optimizer(config.optimizer, model.parameters(), config.learning_rate)
            shuffler = torch.Generator().manual_seed(config.seed)
            n_train = len(dataset.x_train)
            history: list[dict] = []

            for epoch in range(1, config.epochs + 1):
                _check_cancel(cancel, epoch - 1)
                started = time.perf_counter()
                model.train()
                loss_sum, metric_sum = 0.0, 0.0
                order = torch.randperm(n_train, generator=shuffler)
                for start in range(0, n_train, config.batch_size):
                    _check_cancel(cancel, epoch - 1)  # a cancel stops us within one batch
                    rows = order[start : start + config.batch_size]
                    x, y = dataset.x_train[rows], dataset.y_train[rows]
                    optimizer.zero_grad()
                    out = model(x)
                    loss = loss_fn(out, y)
                    check_finite(loss.item())
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    loss_sum += loss.item() * len(rows)
                    metric_sum += _metric_from_outputs(spec.task, out.detach(), y) * len(rows)

                val_loss, val_out = _evaluate(
                    model, loss_fn, dataset.x_val, dataset.y_val, config.batch_size
                )
                check_finite(val_loss)
                entry = {
                    "epoch": epoch,
                    "train_loss": loss_sum / n_train,
                    "val_loss": val_loss,
                    "train_metric": metric_sum / n_train,
                    "val_metric": _metric_from_outputs(spec.task, val_out, dataset.y_val),
                    "seconds": round(time.perf_counter() - started, 4),
                }
                history.append(entry)
                if on_epoch is not None:
                    try:
                        on_epoch(dict(entry))
                    except Exception:  # a broken progress listener must never stop training
                        logger.debug("DL epoch callback failed", exc_info=True)

            # honest final scores: both sets in eval mode (dropout off)
            _, train_out = _evaluate(
                model, loss_fn, dataset.x_train, dataset.y_train, config.batch_size
            )
            _, val_out = _evaluate(model, loss_fn, dataset.x_val, dataset.y_val, config.batch_size)
            metrics = _final_metrics(spec.task, dataset, train_out, val_out)

        best = min(history, key=lambda row: row["val_loss"])
        result: dict = {
            "kind": "dl",
            "arch": spec.arch,
            "task": spec.task,
            "dataset": dataset.info(),
            "spec": spec.to_dict(),
            "config": config.to_dict(),
            "model": model_summary(model, spec, dataset.input_shape),
            "metric_name": "accuracy" if spec.task == "classification" else "rmse",
            "history": history,
            "epochs_done": len(history),
            "best_epoch": best["epoch"],
            "metrics": metrics,
            "notes": _notes(spec.task, metrics, history),
            "resources": sampler.summary(threads=limits.threads),
            "train_seconds": round(sum(row["seconds"] for row in history), 3),
        }
        if spec.task == "classification":
            result["class_names"] = dataset.class_names
            result["confusion_matrix"] = _confusion_matrix(
                val_out, dataset.y_val, dataset.output_dim
            )
        return TrainOutcome(result=result, model=model, dataset=dataset)
    finally:
        torch.set_num_threads(previous_threads)