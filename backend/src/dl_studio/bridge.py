"""Bridge between the ML Lab (Phase 23) and the Deep Learning Studio (Phase 24G).

A table that was uploaded to the ML Lab can be used to train the studio's ANN, and the result
can be put next to scikit-learn models on EXACTLY the same rows:

  - the table is read and cleaned by the ML Lab's own prepare() and build_pipeline(), with the
    user's preprocessing settings (missing values, one-hot, scaling, selection);
  - the split uses the same train_test_split call (test_size, random_state, stratified for
    classification), so the ANN and the scikit-learn model see the same train and test rows;
  - the preprocessing is fitted on the TRAIN rows only (no leakage);
  - compare() runs the chosen scikit-learn models with the ML Lab trainer and lines the scores
    up. The baseline of both sides must match; that is the proof of "same rows".

Nothing here is executed from a request: choices come from the ML Lab's own allowlists.
Honest limit: one split of a small table. Differences of about 0.02 are noise, and the
comparison says so.
"""
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from src.core.exceptions import BadRequestError
from src.dl_studio.datasets import Dataset
from src.dl_studio.models import MAX_FEATURES, MAX_OUTPUTS
from src.ml_lab import training as ml_training
from src.ml_lab.preprocessing import PreprocessConfig, build_pipeline, prepare

SUPPORTED_TASKS = ("classification", "regression")
MAX_COMPARE_ALGORITHMS = 3
NOISE_LEVEL = 0.02
# the numbers that both sides report, per task (the ML Lab reports more, the ANN does not)
COMPARE_KEYS = {
    "classification": ("accuracy", "train_accuracy", "baseline_accuracy"),
    "regression": ("rmse", "mae", "r2", "train_r2", "baseline_rmse"),
}
_DEFAULT_ALGORITHM = {"classification": "logistic_regression", "regression": "linear_regression"}
SPLIT_ERROR = (
    "Could not split the data (the test set is too small for the number of classes). "
    "Try a larger 'test_size' or fewer classes."
)


@dataclass
class BridgedDataset(Dataset):
    """A Dataset made from an ML Lab table. For regression the target was standardised with the
    TRAIN mean and std; they are kept here so scores can be turned back into the original unit."""

    target_mean: float = 0.0
    target_std: float = 1.0
    n_features: int = 0


class MlLabSource:
    """One table of one user plus the preprocessing and split settings. Built by build_source()."""

    def __init__(self, store, user_id: int, dataset_id: str, meta: dict, pre: PreprocessConfig,
                 test_size: float, random_state: int) -> None:
        self._store = store
        self._user_id = user_id
        self._dataset_id = dataset_id
        self._meta = meta
        self.pre = pre
        self.test_size = test_size
        self.random_state = random_state

    @property
    def name(self) -> str:
        return f"ml_lab:{self._dataset_id}"

    @property
    def task(self) -> str:
        return self.pre.task

    def describe(self) -> dict:
        return {
            "kind": "ml_lab",
            "dataset_id": self._dataset_id,
            "dataset_name": self._meta.get("name"),
            "task": self.pre.task,
            "target": self.pre.target,
            "test_size": self.test_size,
            "random_state": self.random_state,
        }

    def frame(self):
        """The raw table (blocking)."""
        _meta, frame = self._store.load_frame(self._user_id, self._dataset_id)
        return frame

    def check(self) -> None:
        """Early refusal of a wrong column or too many classes (blocking, cheap)."""
        prepared = prepare(self.frame(), self.pre)
        if self.task == "classification":
            classes = int(prepared.y.nunique())
            if not 2 <= classes <= MAX_OUTPUTS:
                raise BadRequestError(
                    f"The target has {classes} classes. The studio needs 2 to {MAX_OUTPUTS}."
                )

    def load(self) -> BridgedDataset:
        """Prepare, split and encode the table into tensors (blocking)."""
        prepared = prepare(self.frame(), self.pre)
        X, y = prepared.X, prepared.y
        classification = self.task == "classification"
        try:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=y if classification else None,
            )
        except ValueError as exc:
            raise BadRequestError(SPLIT_ERROR) from exc

        pipeline = build_pipeline(prepared)
        train_matrix = np.asarray(pipeline.fit_transform(X_train, y_train), dtype=np.float32)  # TRAIN rows only
        val_matrix = np.asarray(pipeline.transform(X_val), dtype=np.float32)
        columns = int(train_matrix.shape[1])
        if columns == 0:
            raise BadRequestError("No feature column is left after the preprocessing")
        if columns > MAX_FEATURES:
            raise BadRequestError(
                f"After encoding the table has {columns} columns, the studio allows {MAX_FEATURES}. "
                "Pick fewer feature columns or use the 'k_best' selection."
            )
        if not (np.isfinite(train_matrix).all() and np.isfinite(val_matrix).all()):
            raise BadRequestError("The prepared table still contains missing or infinite values")

        mean, std = 0.0, 1.0
        class_names = None
        if classification:
            class_names = sorted(set(y.astype(str)))  # same order as scikit-learn's classes_
            if not 2 <= len(class_names) <= MAX_OUTPUTS:
                raise BadRequestError(
                    f"The target has {len(class_names)} classes. The studio needs 2 to {MAX_OUTPUTS}."
                )
            index = {label: number for number, label in enumerate(class_names)}
            train_target = np.array([index[v] for v in y_train], dtype=np.int64)
            val_target = np.array([index[v] for v in y_val], dtype=np.int64)
            output_dim = len(class_names)
        else:
            raw = y_train.to_numpy(dtype=float)
            mean = float(raw.mean())
            std = float(raw.std())
            if not np.isfinite(std) or std < 1e-8:
                std = 1.0
            train_target = ((raw - mean) / std).astype(np.float32).reshape(-1, 1)
            val_target = ((y_val.to_numpy(dtype=float) - mean) / std).astype(np.float32).reshape(-1, 1)
            output_dim = 1

        return BridgedDataset(
            name=self.name,
            task=self.task,
            input_shape=(columns,),
            output_dim=output_dim,
            class_names=class_names,
            x_train=torch.from_numpy(np.ascontiguousarray(train_matrix)),
            y_train=torch.from_numpy(np.ascontiguousarray(train_target)),
            x_val=torch.from_numpy(np.ascontiguousarray(val_matrix)),
            y_val=torch.from_numpy(np.ascontiguousarray(val_target)),
            target_mean=mean,
            target_std=std,
            n_features=columns,
        )


def build_source(store, user_id: int, body: dict) -> MlLabSource:
    """Check a request body and return the source. Blocking (it reads the CSV once).

    body: {"dataset_id", "preprocess": {...}, "test_size": optional, "random_state": optional}.
    A table of someone else gives the same NotFoundError as a missing one.
    """
    dataset_id = body.get("dataset_id")
    meta = store.get(user_id, dataset_id)  # NotFoundError for a missing or foreign table
    pre = PreprocessConfig.from_dict(body.get("preprocess"))
    if pre.task not in SUPPORTED_TASKS:
        raise BadRequestError("The studio needs a classification or regression table (clustering has no target)")

    options = {"algorithm": _DEFAULT_ALGORITHM[pre.task]}
    for key in ("test_size", "random_state"):
        if body.get(key) is not None:
            options[key] = body[key]
    split = ml_training.TrainConfig.from_dict(pre.task, options)  # the ML Lab's own range checks

    source = MlLabSource(store, user_id, dataset_id, meta, pre, split.test_size, split.random_state)
    source.check()
    return source


# --------------------------------------------------------------- comparison
def _dl_metrics(result: dict, dataset: BridgedDataset) -> dict[str, float]:
    """The ANN scores, in the same unit the ML Lab uses (regression: original target unit)."""
    scores = result["metrics"]
    if dataset.task == "classification":
        return {key: round(float(scores[key]), 4) for key in COMPARE_KEYS["classification"]}
    scale = dataset.target_std
    return {
        "rmse": round(float(scores["rmse"]) * scale, 4),
        "mae": round(float(scores["mae"]) * scale, 4),
        "r2": round(float(scores["r2"]), 4),
        "train_r2": round(float(scores["train_r2"]), 4),
        "baseline_rmse": round(float(scores["baseline_rmse"]) * scale, 4),
    }


def _check_algorithms(task: str, algorithms: object) -> list[str]:
    if not isinstance(algorithms, (list, tuple)) or not 1 <= len(algorithms) <= MAX_COMPARE_ALGORITHMS:
        raise BadRequestError(f"Pick 1 to {MAX_COMPARE_ALGORITHMS} algorithms to compare with")
    if not all(isinstance(a, str) for a in algorithms) or len(set(algorithms)) != len(algorithms):
        raise BadRequestError("The algorithms must be different text names")
    return list(algorithms)


def compare(source: MlLabSource, dl_result: dict, dataset: BridgedDataset, algorithms: object) -> dict:
    """The trained ANN next to scikit-learn models on the same split. Blocking (a few seconds)."""
    names = _check_algorithms(source.task, algorithms)
    keys = COMPARE_KEYS[source.task]
    configs = [
        ml_training.TrainConfig.from_dict(
            source.task,
            {"algorithm": name, "test_size": source.test_size, "random_state": source.random_state},
        )
        for name in names  # unknown or wrong-task algorithms are refused here, before any training
    ]
    frame = source.frame()

    rows = [
        {
            "model": "ann",
            "kind": "deep_learning",
            "metrics": _dl_metrics(dl_result, dataset),
            "test_rows": int(len(dataset.x_val)),
            "train_seconds": dl_result.get("train_seconds"),
            "notes": dl_result.get("notes", []),
        }
    ]
    for name, config in zip(names, configs):
        outcome = ml_training.train(frame, source.pre, config)
        rows.append(
            {
                "model": name,
                "kind": "ml_lab",
                "metrics": {key: outcome["metrics"][key] for key in keys},
                "test_rows": int(outcome["split"]["test_rows"]),
                "train_seconds": outcome["train_seconds"],
                "notes": outcome["notes"],
            }
        )

    baseline_key = "baseline_accuracy" if source.task == "classification" else "baseline_rmse"
    baselines = [row["metrics"][baseline_key] or 0.0 for row in rows]  # None only for a degenerate table
    tolerance = 1e-3 * max(1.0, max(abs(b) for b in baselines))
    same_split = len({row["test_rows"] for row in rows}) == 1 and max(baselines) - min(baselines) <= tolerance

    primary, higher_is_better = ("accuracy", True) if source.task == "classification" else ("rmse", False)
    best = (max if higher_is_better else min)(rows, key=lambda row: row["metrics"][primary])
    scores = sorted(row["metrics"][primary] for row in rows)
    reference = 1.0 if higher_is_better else max(abs(scores[0]), 1e-9)  # accuracy: absolute, rmse: relative
    close = (scores[-1] - scores[0]) <= NOISE_LEVEL * reference

    notes = []
    if not same_split:
        notes.append("The baselines or the test row counts differ, so the models may not have seen the same rows.")
    if any(row["notes"] for row in rows):
        notes.append("Read the notes of each model: they warn about overfitting and weak scores.")
    notes.append(
        f"One split of a small table: differences of about {NOISE_LEVEL} are noise, not a proof "
        "that one model is better." + (" The scores here are that close." if close else "")
    )
    return {
        "task": source.task,
        "primary_metric": primary,
        "same_split": same_split,
        "split": {
            "test_size": source.test_size,
            "random_state": source.random_state,
            "test_rows": rows[0]["test_rows"],
        },
        "best_by_primary_metric": best["model"],
        "models": rows,
        "notes": notes,
    }