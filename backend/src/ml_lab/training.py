"""Model training for the ML Lab (Phase 23C).

Blocking CPU work with no files, no network and no pickle: the caller (Phase 23D, a
background job) runs it in a worker thread. Everything the user can choose is an
allowlist: the algorithm name and each hyper-parameter with its type and range.

Supervised tasks: split first, then fit the Phase 23B pipeline + model on the TRAINING
rows only, then score on the untouched test rows. Clustering has no labels, so it has no
split and says so.
"""
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.core.exceptions import BadRequestError
from src.ml_lab.preprocessing import PreprocessConfig, build_pipeline, prepare

MIN_TEST_SIZE = 0.1
MAX_TEST_SIZE = 0.5
DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42
MAX_RANDOM_STATE = 1_000_000

MAX_POINTS = 200  # regression scatter
MAX_PROJECTION_POINTS = 500  # clustering scatter
MAX_IMPORTANCES = 15
SILHOUETTE_SAMPLE = 2000
AGGLOMERATIVE_MAX_ROWS = 3000  # it needs a rows x rows distance table
SMALL_TEST_ROWS = 30
OVERFIT_GAP_CLASSIFICATION = 0.15
OVERFIT_GAP_REGRESSION = 0.2

# name: ("int" | "float", minimum, maximum, default)   or   ("choice", allowed, default)
_SPECS: dict[str, dict[str, dict[str, tuple]]] = {
    "classification": {
        "logistic_regression": {"C": ("float", 0.01, 100.0, 1.0)},
        "decision_tree": {
            "max_depth": ("int", 1, 30, 5),
            "min_samples_leaf": ("int", 1, 50, 1),
        },
        "random_forest": {
            "n_estimators": ("int", 10, 200, 100),
            "max_depth": ("int", 1, 30, 10),
            "min_samples_leaf": ("int", 1, 50, 1),
        },
        "knn": {"n_neighbors": ("int", 1, 50, 5)},
        "gaussian_nb": {},
    },
    "regression": {
        "linear_regression": {},
        "ridge": {"alpha": ("float", 0.01, 100.0, 1.0)},
        "decision_tree": {
            "max_depth": ("int", 1, 30, 5),
            "min_samples_leaf": ("int", 1, 50, 1),
        },
        "random_forest": {
            "n_estimators": ("int", 10, 200, 100),
            "max_depth": ("int", 1, 30, 10),
            "min_samples_leaf": ("int", 1, 50, 1),
        },
        "knn": {"n_neighbors": ("int", 1, 50, 5)},
    },
    "clustering": {
        "kmeans": {"n_clusters": ("int", 2, 10, 3)},
        "agglomerative": {
            "n_clusters": ("int", 2, 10, 3),
            "linkage": ("choice", ("ward", "complete", "average"), "ward"),
        },
        "dbscan": {"eps": ("float", 0.01, 100.0, 0.5), "min_samples": ("int", 2, 50, 5)},
    },
}

_ALLOWED_KEYS = {"algorithm", "params", "test_size", "random_state"}


def describe_algorithms() -> dict:
    """The allowed algorithms and settings (for the status route and the frontend)."""
    result: dict = {}
    for task, algorithms in _SPECS.items():
        result[task] = {}
        for name, params in algorithms.items():
            result[task][name] = {}
            for key, spec in params.items():
                if spec[0] == "choice":
                    result[task][name][key] = {"type": "choice", "choices": list(spec[1]), "default": spec[2]}
                else:
                    result[task][name][key] = {
                        "type": spec[0],
                        "min": spec[1],
                        "max": spec[2],
                        "default": spec[3],
                    }
    return result


# ------------------------------------------------------------------ config
def _check_param(name: str, spec: tuple, value: object):
    if spec[0] == "choice":
        if value not in spec[1]:
            raise BadRequestError(f"'{name}' must be one of: {', '.join(spec[1])}")
        return value
    kind, low, high, _default = spec
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadRequestError(f"'{name}' must be a number")
    if kind == "int":
        if isinstance(value, float):
            raise BadRequestError(f"'{name}' must be a whole number")
        number: int | float = int(value)
    else:
        number = float(value)
        if not np.isfinite(number):
            raise BadRequestError(f"'{name}' must be a finite number")
    if not low <= number <= high:
        raise BadRequestError(f"'{name}' must be from {low} to {high}")
    return number


@dataclass(frozen=True)
class TrainConfig:
    task: str
    algorithm: str
    params: dict
    test_size: float = DEFAULT_TEST_SIZE
    random_state: int = DEFAULT_RANDOM_STATE

    @classmethod
    def from_dict(cls, task: str, data: object) -> "TrainConfig":
        """Strict parsing: unknown keys, unknown algorithms and out-of-range values are refused."""
        if task not in _SPECS:
            raise BadRequestError("Unknown task")
        if not isinstance(data, dict):
            raise BadRequestError("The training settings must be an object")
        unknown = sorted(set(data) - _ALLOWED_KEYS)
        if unknown:
            raise BadRequestError(f"Unknown setting(s): {', '.join(unknown)}")

        algorithms = _SPECS[task]
        algorithm = data.get("algorithm")
        if algorithm not in algorithms:
            raise BadRequestError(
                f"'algorithm' for {task} must be one of: {', '.join(algorithms)}"
            )

        raw = data.get("params", {})
        if not isinstance(raw, dict):
            raise BadRequestError("'params' must be an object")
        specs = algorithms[algorithm]
        bad = sorted(set(raw) - set(specs))
        if bad:
            allowed = ", ".join(specs) or "none"
            raise BadRequestError(f"Unknown parameter(s) for {algorithm}: {', '.join(bad)} (allowed: {allowed})")
        params = {}
        for key, spec in specs.items():
            params[key] = _check_param(key, spec, raw[key]) if key in raw else spec[-1]

        if task == "clustering":
            if "test_size" in data:
                raise BadRequestError("Clustering has no train/test split: leave 'test_size' out")
            test_size = DEFAULT_TEST_SIZE
        else:
            test_size = data.get("test_size", DEFAULT_TEST_SIZE)
            if isinstance(test_size, bool) or not isinstance(test_size, (int, float)):
                raise BadRequestError("'test_size' must be a number")
            if not np.isfinite(test_size) or not MIN_TEST_SIZE <= test_size <= MAX_TEST_SIZE:
                raise BadRequestError(f"'test_size' must be from {MIN_TEST_SIZE} to {MAX_TEST_SIZE}")

        random_state = data.get("random_state", DEFAULT_RANDOM_STATE)
        if (
            isinstance(random_state, bool)
            or not isinstance(random_state, int)
            or not 0 <= random_state <= MAX_RANDOM_STATE
        ):
            raise BadRequestError(f"'random_state' must be a whole number from 0 to {MAX_RANDOM_STATE}")

        return cls(task, algorithm, params, float(test_size), random_state)


def _make_estimator(config: TrainConfig):
    p, seed = config.params, config.random_state
    match (config.task, config.algorithm):
        case ("classification", "logistic_regression"):
            return LogisticRegression(C=p["C"], max_iter=1000, random_state=seed)
        case ("classification", "decision_tree"):
            return DecisionTreeClassifier(
                max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"], random_state=seed
            )
        case ("classification", "random_forest"):
            return RandomForestClassifier(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                random_state=seed,
                n_jobs=1,  # one worker: this is a CPU-only laptop
            )
        case ("classification", "knn"):
            return KNeighborsClassifier(n_neighbors=p["n_neighbors"])
        case ("classification", "gaussian_nb"):
            return GaussianNB()
        case ("regression", "linear_regression"):
            return LinearRegression()
        case ("regression", "ridge"):
            return Ridge(alpha=p["alpha"], random_state=seed)
        case ("regression", "decision_tree"):
            return DecisionTreeRegressor(
                max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"], random_state=seed
            )
        case ("regression", "random_forest"):
            return RandomForestRegressor(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                random_state=seed,
                n_jobs=1,
            )
        case ("regression", "knn"):
            return KNeighborsRegressor(n_neighbors=p["n_neighbors"])
        case ("clustering", "kmeans"):
            return KMeans(n_clusters=p["n_clusters"], n_init=10, random_state=seed)
        case ("clustering", "agglomerative"):
            return AgglomerativeClustering(n_clusters=p["n_clusters"], linkage=p["linkage"])
        case ("clustering", "dbscan"):
            return DBSCAN(eps=p["eps"], min_samples=p["min_samples"])
    raise BadRequestError("Unsupported algorithm")  # cannot happen: from_dict already checked


# ----------------------------------------------------------------- helpers
def _f(value, digits: int = 4) -> float | None:
    """JSON-safe float: NaN, infinity and missing become None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, digits) if np.isfinite(number) else None


def _fit(model, *args):
    """Fit quietly; a convergence warning becomes a note for the user instead of console noise."""
    notes: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", ConvergenceWarning)
        try:
            # a feature that predicts the target perfectly divides by zero in the F score
            with np.errstate(divide="ignore", invalid="ignore"):
                model.fit(*args)
        except ValueError as exc:
            raise BadRequestError(
                f"This model could not be trained with these settings: {str(exc)[:200]}"
            ) from exc
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        notes.append("The model did not fully converge: the result may be poor. Try scaling on or a smaller C.")
    return notes


def _importances(model: Pipeline) -> dict | None:
    estimator = model.named_steps["model"]
    names = [str(n) for n in model[:-1].get_feature_names_out()]
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
        kind = "tree importance"
    elif hasattr(estimator, "coef_"):
        coef = np.abs(np.asarray(estimator.coef_, dtype=float))
        values = coef.reshape(-1, coef.shape[-1]).mean(axis=0)
        kind = "absolute coefficient"
    else:
        return None
    if values.shape[0] != len(names):
        return None
    order = np.argsort(-values)[:MAX_IMPORTANCES]
    return {
        "kind": kind,
        "items": [{"feature": names[i], "importance": _f(values[i])} for i in order],
    }


def _sample_indices(size: int, limit: int, seed: int) -> np.ndarray:
    if size <= limit:
        return np.arange(size)
    return np.sort(np.random.default_rng(seed).choice(size, size=limit, replace=False))


# -------------------------------------------------------------- supervised
def _supervised(prepared, config: TrainConfig) -> dict:
    X, y = prepared.X, prepared.y
    classification = config.task == "classification"
    notes: list[str] = []

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=config.test_size,
            random_state=config.random_state,
            stratify=y if classification else None,
        )
    except ValueError as exc:
        raise BadRequestError(
            "Could not split the data (the test set is too small for the number of classes). "
            "Try a larger 'test_size' or fewer classes."
        ) from exc

    if config.algorithm == "knn" and config.params["n_neighbors"] > len(X_train):
        raise BadRequestError(
            f"'n_neighbors' ({config.params['n_neighbors']}) is larger than the number of "
            f"training rows ({len(X_train)})"
        )

    pipeline = build_pipeline(prepared)
    model = Pipeline([*pipeline.steps, ("model", _make_estimator(config))])
    notes += _fit(model, X_train, y_train)  # fitted on the training rows ONLY

    predicted_train = model.predict(X_train)
    predicted_test = model.predict(X_test)

    if classification:
        classes = [str(c) for c in model.named_steps["model"].classes_]
        precision, recall, f1, _support = precision_recall_fscore_support(
            y_test, predicted_test, average="weighted", zero_division=0
        )
        accuracy = accuracy_score(y_test, predicted_test)
        train_accuracy = accuracy_score(y_train, predicted_train)
        majority = y_train.value_counts().idxmax()
        metrics = {
            "accuracy": _f(accuracy),
            "balanced_accuracy": _f(balanced_accuracy_score(y_test, predicted_test)),
            "precision_weighted": _f(precision),
            "recall_weighted": _f(recall),
            "f1_weighted": _f(f1),
            "train_accuracy": _f(train_accuracy),
            "baseline_accuracy": _f((y_test == majority).mean()),
        }
        matrix = confusion_matrix(y_test, predicted_test, labels=classes)
        charts = {"confusion_matrix": {"labels": classes, "matrix": matrix.astype(int).tolist()}}
        if train_accuracy - accuracy > OVERFIT_GAP_CLASSIFICATION:
            notes.append(
                "Training accuracy is much higher than test accuracy: the model may be memorising "
                "the training rows (overfitting). Try a simpler model."
            )
        if accuracy <= (y_test == majority).mean():
            notes.append("The model is not better than always guessing the most common class.")
    else:
        r2 = r2_score(y_test, predicted_test)
        train_r2 = r2_score(y_train, predicted_train)
        rmse = float(np.sqrt(mean_squared_error(y_test, predicted_test)))
        baseline = np.sqrt(np.mean((y_test - y_train.mean()) ** 2))
        metrics = {
            "r2": _f(r2),
            "mae": _f(mean_absolute_error(y_test, predicted_test)),
            "rmse": _f(rmse),
            "train_r2": _f(train_r2),
            "baseline_rmse": _f(baseline),
        }
        actual = y_test.to_numpy(dtype=float)
        predicted = np.asarray(predicted_test, dtype=float)
        pick = _sample_indices(len(actual), MAX_POINTS, config.random_state)
        counts, edges = np.histogram(actual - predicted, bins=10)
        charts = {
            "predicted_vs_actual": [
                {"actual": _f(actual[i]), "predicted": _f(predicted[i])} for i in pick
            ],
            "residual_histogram": {
                "edges": [_f(e) for e in edges],
                "counts": [int(c) for c in counts],
            },
        }
        if train_r2 - r2 > OVERFIT_GAP_REGRESSION:
            notes.append(
                "Training R2 is much higher than test R2: the model may be overfitting. "
                "Try a simpler model."
            )
        if rmse >= baseline:
            notes.append("The model is not better than always predicting the average.")

    importance = _importances(model)
    if importance is not None:
        charts["importances"] = importance
        if importance["kind"] == "absolute coefficient" and prepared.config.scaling == "none":
            notes.append("Coefficients are only comparable between features when scaling is on.")
    if len(X_test) < SMALL_TEST_ROWS:
        notes.append(f"The test set has only {len(X_test)} row(s): the scores are unreliable.")

    return {
        "split": {
            "test_size": config.test_size,
            "random_state": config.random_state,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "stratified": classification,
        },
        "metrics": metrics,
        "charts": charts,
        "notes": notes,
    }


# -------------------------------------------------------------- clustering
def _clustering(prepared, config: TrainConfig) -> dict:
    notes = ["Clustering has no labels, so there is no train/test split: all rows are used."]
    transformer = build_pipeline(prepared)
    matrix = transformer.fit_transform(prepared.X)
    rows = int(matrix.shape[0])

    n_clusters = config.params.get("n_clusters")
    if n_clusters is not None and n_clusters > rows // 2:
        raise BadRequestError(f"'n_clusters' ({n_clusters}) is too large for {rows} rows")
    if config.algorithm == "agglomerative" and rows > AGGLOMERATIVE_MAX_ROWS:
        raise BadRequestError(
            f"Agglomerative clustering is limited to {AGGLOMERATIVE_MAX_ROWS} rows "
            f"(this data has {rows}). Use kmeans or dbscan."
        )

    estimator = _make_estimator(config)
    notes += _fit_predict_notes(estimator, matrix)
    labels = np.asarray(estimator.labels_)

    clustered = labels != -1
    found = sorted(int(label) for label in set(labels[clustered].tolist()))
    noise = int((~clustered).sum())
    sizes = {str(label): int((labels == label).sum()) for label in found}

    silhouette = davies = calinski = None
    if len(found) >= 2 and int(clustered.sum()) > len(found):
        points, groups = matrix[clustered], labels[clustered]
        try:
            silhouette = silhouette_score(
                points,
                groups,
                sample_size=min(len(groups), SILHOUETTE_SAMPLE),
                random_state=config.random_state,
            )
            davies = davies_bouldin_score(points, groups)
            calinski = calinski_harabasz_score(points, groups)
        except ValueError:
            notes.append("The quality scores could not be computed for this result.")
    else:
        notes.append("Fewer than 2 clusters were found, so the quality scores are not available.")
    if config.algorithm == "dbscan":
        if not found:
            notes.append("Every point is noise: increase 'eps' or lower 'min_samples'.")
        elif noise > rows * 0.5:
            notes.append("More than half of the points are noise: try a larger 'eps'.")

    components = min(2, matrix.shape[1])
    projection = PCA(n_components=components, random_state=config.random_state)
    coords = projection.fit_transform(matrix)
    pick = _sample_indices(rows, MAX_PROJECTION_POINTS, config.random_state)
    points_out = [
        {
            "x": _f(coords[i, 0]),
            "y": _f(coords[i, 1]) if components == 2 else 0.0,
            "cluster": int(labels[i]),
        }
        for i in pick
    ]
    if rows < SMALL_TEST_ROWS:
        notes.append(f"Only {rows} row(s): the clusters are unreliable.")

    return {
        "split": None,
        "metrics": {
            "n_clusters": len(found),
            "noise_points": noise,
            "silhouette": _f(silhouette),
            "davies_bouldin": _f(davies),
            "calinski_harabasz": _f(calinski),
        },
        "charts": {
            "cluster_sizes": sizes,
            "projection": points_out,
            "explained_variance": [_f(v) for v in projection.explained_variance_ratio_],
        },
        "notes": notes,
    }


def _fit_predict_notes(estimator, matrix) -> list[str]:
    notes: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", ConvergenceWarning)
        try:
            estimator.fit(matrix)
        except ValueError as exc:
            raise BadRequestError(
                f"This model could not be trained with these settings: {str(exc)[:200]}"
            ) from exc
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        notes.append("The algorithm reported a convergence warning: the result may be unstable.")
    return notes


# ------------------------------------------------------------------- entry
def train(frame: pd.DataFrame, pre: PreprocessConfig, config: TrainConfig) -> dict:
    """Prepare, split, fit, score. Raises BadRequestError for bad settings or bad data."""
    if pre.task != config.task:
        raise BadRequestError("The training task does not match the preprocessing task")
    started = time.perf_counter()
    prepared = prepare(frame, pre)
    outcome = _clustering(prepared, config) if config.task == "clustering" else _supervised(prepared, config)
    return {
        "task": config.task,
        "algorithm": config.algorithm,
        "params": dict(config.params),
        "target": pre.target,
        "rows_in": prepared.rows_in,
        "rows_used": prepared.rows_used,
        "features": {"numeric": prepared.numeric, "categorical": prepared.categorical},
        "preprocessing": {
            "numeric_missing": pre.numeric_missing,
            "categorical_missing": pre.categorical_missing,
            "scaling": pre.scaling,
            "selection": pre.selection,
        },
        **{key: outcome[key] for key in ("split", "metrics", "charts")},
        "notes": prepared.notes + outcome["notes"],
        "train_seconds": round(time.perf_counter() - started, 3),
    }