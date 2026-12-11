"""Built-in tiny datasets of the Deep Learning Studio (Phase 24B).

Everything is generated or shipped inside scikit-learn: nothing is downloaded, no file is
read, so the studio works offline. Every dataset is small (at most about 1800 rows) because
this is a CPU-only laptop.

The split into train and validation rows happens FIRST (stratified for classification) and
the standardising mean and standard deviation come from the TRAIN rows only, so the
validation rows never leak into training.
"""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.datasets import load_digits, make_classification, make_regression
from sklearn.model_selection import train_test_split

from src.core.exceptions import BadRequestError

VAL_SIZE = 0.2
WAVE_CLASSES = ["sine", "square", "sawtooth"]

# loader(arch, seed) -> (x, y, class names or None)
Loader = Callable[[str, int], tuple[np.ndarray, np.ndarray, "list[str] | None"]]


@dataclass(frozen=True)
class DatasetDef:
    name: str
    title: str
    task: str
    archs: tuple[str, ...]
    description: str
    loader: Loader
    standardize_x: bool = False
    standardize_y: bool = False


@dataclass
class Dataset:
    name: str
    task: str
    input_shape: tuple[int, ...]
    output_dim: int
    class_names: list[str] | None
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor

    def info(self) -> dict:
        return {
            "name": self.name,
            "task": self.task,
            "input_shape": list(self.input_shape),
            "output_dim": self.output_dim,
            "class_names": self.class_names,
            "n_train": int(self.x_train.shape[0]),
            "n_val": int(self.x_val.shape[0]),
        }


def _digits(arch: str, seed: int):
    data = load_digits()
    x = (data.images / 16.0).astype(np.float32)  # 8 x 8 pixels with values 0..1
    x = x[:, None, :, :] if arch == "cnn" else x.reshape(len(x), -1)
    return x, data.target.astype(np.int64), [str(i) for i in range(10)]


def _tabular_classification(arch: str, seed: int):
    x, y = make_classification(
        n_samples=600,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=seed,
    )
    return x.astype(np.float32), y.astype(np.int64), ["class_0", "class_1", "class_2"]


def _tabular_regression(arch: str, seed: int):
    x, y = make_regression(
        n_samples=600, n_features=8, n_informative=5, noise=10.0, random_state=seed
    )
    return x.astype(np.float32), y.reshape(-1, 1).astype(np.float32), None


def _waves(arch: str, seed: int):
    """Sine, square and sawtooth waves with a random frequency, phase and a little noise."""
    rng = np.random.default_rng(seed)
    length, per_class = 24, 200
    t = np.linspace(0.0, 1.0, length)
    rows, labels = [], []
    for label in range(3):
        for _ in range(per_class):
            angle = 2 * np.pi * rng.uniform(1.5, 3.5) * t + rng.uniform(0, 2 * np.pi)
            if label == 0:
                wave = np.sin(angle)
            elif label == 1:
                wave = np.sign(np.sin(angle))
            else:
                wave = 2.0 * ((angle / (2 * np.pi)) % 1.0) - 1.0
            rows.append(wave + rng.normal(0.0, 0.1, length))
            labels.append(label)
    x = np.array(rows, dtype=np.float32)[:, :, None]  # (samples, time, 1 feature)
    return x, np.array(labels, dtype=np.int64), list(WAVE_CLASSES)


def _sine_next(arch: str, seed: int):
    """Predict the next point of a noisy sine wave from the 20 points before it."""
    rng = np.random.default_rng(seed)
    count, length = 600, 20
    t = np.arange(length + 1) / length
    freq = rng.uniform(1.0, 3.0, (count, 1))
    phase = rng.uniform(0, 2 * np.pi, (count, 1))
    wave = np.sin(2 * np.pi * freq * t + phase)
    x = (wave[:, :length] + rng.normal(0.0, 0.05, (count, length))).astype(np.float32)
    y = wave[:, length:].astype(np.float32)  # the clean next value, shape (count, 1)
    return x[:, :, None], y, None


DATASETS: dict[str, DatasetDef] = {
    d.name: d
    for d in (
        DatasetDef(
            "digits",
            "Handwritten digits (8x8)",
            "classification",
            ("cnn", "ann"),
            "1797 tiny images of the digits 0 to 9 (scikit-learn, offline).",
            _digits,
        ),
        DatasetDef(
            "tabular_classification",
            "Synthetic table, 3 classes",
            "classification",
            ("ann",),
            "600 rows, 10 numeric features, 3 classes (generated).",
            _tabular_classification,
            standardize_x=True,
        ),
        DatasetDef(
            "tabular_regression",
            "Synthetic table, numeric target",
            "regression",
            ("ann",),
            "600 rows, 8 numeric features. The target is standardised (std 1), so the RMSE "
            "is in standard deviations.",
            _tabular_regression,
            standardize_x=True,
            standardize_y=True,
        ),
        DatasetDef(
            "waves",
            "Wave shapes (sequences)",
            "classification",
            ("rnn", "lstm", "transformer"),
            "600 noisy sequences of 24 steps: sine, square or sawtooth.",
            _waves,
        ),
        DatasetDef(
            "sine_next",
            "Next value of a sine wave",
            "regression",
            ("rnn", "lstm", "transformer"),
            "600 noisy sequences of 20 steps. Predict the next point.",
            _sine_next,
        ),
    )
}


def list_datasets() -> list[dict]:
    return [
        {
            "name": d.name,
            "title": d.title,
            "task": d.task,
            "archs": list(d.archs),
            "description": d.description,
        }
        for d in DATASETS.values()
    ]


def _standardize(train: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std come from the TRAIN rows only."""
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return ((train - mean) / std).astype(np.float32), ((val - mean) / std).astype(np.float32)


def load_dataset(name: object, arch: str, seed: int = 42) -> Dataset:
    """Load, split and (where needed) standardise a built-in dataset."""
    definition = DATASETS.get(name) if isinstance(name, str) else None
    if definition is None:
        raise BadRequestError(f"Unknown dataset. Choose one of: {', '.join(DATASETS)}")
    if arch not in definition.archs:
        raise BadRequestError(
            f"The dataset '{definition.name}' works with: {', '.join(definition.archs)}"
        )

    x, y, class_names = definition.loader(arch, seed)
    classification = definition.task == "classification"
    train_idx, val_idx = train_test_split(
        np.arange(len(x)),
        test_size=VAL_SIZE,
        random_state=seed,
        stratify=y if classification else None,
    )
    x_train, x_val = x[train_idx], x[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    if definition.standardize_x:
        x_train, x_val = _standardize(x_train, x_val)
    if definition.standardize_y:
        y_train, y_val = _standardize(y_train, y_val)

    y_dtype = np.int64 if classification else np.float32
    return Dataset(
        name=definition.name,
        task=definition.task,
        input_shape=tuple(int(n) for n in x.shape[1:]),
        output_dim=len(class_names) if classification else 1,
        class_names=class_names,
        x_train=torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32)),
        y_train=torch.from_numpy(np.ascontiguousarray(y_train, dtype=y_dtype)),
        x_val=torch.from_numpy(np.ascontiguousarray(x_val, dtype=np.float32)),
        y_val=torch.from_numpy(np.ascontiguousarray(y_val, dtype=y_dtype)),
    )