"""Preprocessing for the ML Lab (Phase 23B).

Two steps, both free of files, network and models:

1. prepare(): the stateless cleaning that needs no fitting (pick columns, drop useless
   columns, drop rows, check the target). Bad choices give a BadRequestError (HTTP 400).
2. build_pipeline(): an UNFITTED scikit-learn pipeline (impute, encode, select, scale).
   Phase 23C fits it on the training rows only, so the test rows never leak into the
   mean, the scaler or the feature scores.

Every option is an allowlist value. Nothing from the request is ever executed.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from src.core.exceptions import BadRequestError

TASKS = ("classification", "regression", "clustering")
NUMERIC_MISSING = ("median", "mean", "constant", "drop_rows")
CATEGORICAL_MISSING = ("most_frequent", "constant", "drop_rows")
SCALINGS = ("standard", "minmax", "none")
SELECTIONS = ("none", "variance", "k_best")

MAX_CATEGORIES = 20  # one-hot columns per categorical column
MAX_CLASSES = 20
MIN_ROWS = 10
MAX_PREVIEW_NAMES = 100
MAX_PREVIEW_SCORES = 20
PERFECT_SCORE = 1e12  # an F score this large means (almost) zero error
NUMERIC_FILL = 0.0
CATEGORICAL_FILL = "missing"
_ID_LIKE_MIN_ROWS = 20
_ID_LIKE_RATIO = 0.9

_ALLOWED_KEYS = {
    "task",
    "target",
    "features",
    "numeric_missing",
    "categorical_missing",
    "scaling",
    "selection",
    "k",
    "variance_threshold",
    "drop_id_like",
}


@dataclass(frozen=True)
class PreprocessConfig:
    task: str
    target: str | None = None
    features: tuple[str, ...] | None = None
    numeric_missing: str = "median"
    categorical_missing: str = "most_frequent"
    scaling: str = "standard"
    selection: str = "none"
    k: int = 10
    variance_threshold: float = 0.0
    drop_id_like: bool = True

    @classmethod
    def from_dict(cls, data: object) -> "PreprocessConfig":
        """Strict parsing of a request body: unknown keys and wrong types are refused."""
        if not isinstance(data, dict):
            raise BadRequestError("The preprocessing settings must be an object")
        unknown = sorted(set(data) - _ALLOWED_KEYS)
        if unknown:
            raise BadRequestError(f"Unknown setting(s): {', '.join(unknown)}")

        def choice(key: str, allowed: tuple[str, ...], default: str | None = None) -> str:
            value = data.get(key, default)
            if value not in allowed:
                raise BadRequestError(f"'{key}' must be one of: {', '.join(allowed)}")
            return value

        task = choice("task", TASKS)
        target = data.get("target")
        if target is not None and (not isinstance(target, str) or not target.strip()):
            raise BadRequestError("'target' must be a column name")
        target = target.strip() if isinstance(target, str) else None

        features = data.get("features")
        if features is not None:
            if not isinstance(features, list) or not all(isinstance(f, str) for f in features):
                raise BadRequestError("'features' must be a list of column names")
            features = tuple(dict.fromkeys(f.strip() for f in features))  # no duplicates

        k = data.get("k", 10)
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 50:
            raise BadRequestError("'k' must be a whole number from 1 to 50")

        threshold = data.get("variance_threshold", 0.0)
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise BadRequestError("'variance_threshold' must be a number")
        if not np.isfinite(threshold) or not 0 <= threshold <= 1000:
            raise BadRequestError("'variance_threshold' must be from 0 to 1000")

        drop_id_like = data.get("drop_id_like", True)
        if not isinstance(drop_id_like, bool):
            raise BadRequestError("'drop_id_like' must be true or false")

        config = cls(
            task=task,
            target=target,
            features=features,
            numeric_missing=choice("numeric_missing", NUMERIC_MISSING, "median"),
            categorical_missing=choice("categorical_missing", CATEGORICAL_MISSING, "most_frequent"),
            scaling=choice("scaling", SCALINGS, "standard"),
            selection=choice("selection", SELECTIONS, "none"),
            k=k,
            variance_threshold=float(threshold),
            drop_id_like=drop_id_like,
        )
        config.check()
        return config

    def check(self) -> None:
        if self.task == "clustering":
            if self.target is not None:
                raise BadRequestError("Clustering has no target column: leave 'target' empty")
            if self.selection == "k_best":
                raise BadRequestError("'k_best' needs a target, so it cannot be used for clustering")
        elif not self.target:
            raise BadRequestError(f"'target' is required for {self.task}")


@dataclass
class Prepared:
    config: PreprocessConfig
    X: pd.DataFrame
    y: pd.Series | None
    numeric: list[str]
    categorical: list[str]
    rows_in: int
    notes: list[str] = field(default_factory=list)

    @property
    def rows_used(self) -> int:
        return int(self.X.shape[0])


# ----------------------------------------------------------------- helpers
def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _to_text(series: pd.Series) -> pd.Series:
    """Values as text, a missing value stays missing (np.nan)."""
    return series.astype(object).map(lambda v: np.nan if pd.isna(v) else str(v))


def _names(columns: list[str]) -> str:
    shown = ", ".join(f"'{c}'" for c in columns[:5])
    return shown + (f" and {len(columns) - 5} more" if len(columns) > 5 else "")


# ----------------------------------------------------------------- prepare
def prepare(frame: pd.DataFrame, config: PreprocessConfig) -> Prepared:
    config.check()
    rows_in = int(frame.shape[0])
    notes: list[str] = []
    columns = list(frame.columns)

    if config.target is not None and config.target not in columns:
        raise BadRequestError(f"Target column '{config.target}' does not exist")
    if config.features is not None:
        unknown = [c for c in config.features if c not in columns]
        if unknown:
            raise BadRequestError(f"Unknown column(s): {_names(unknown)}")
        if config.target in config.features:
            raise BadRequestError("The target column cannot also be a feature")
        features = list(config.features)
    else:
        features = [c for c in columns if c != config.target]
    if not features:
        raise BadRequestError("Pick at least one feature column")

    X = frame[features].copy()
    y = frame[config.target].copy() if config.target else None

    # ---- target
    if y is not None:
        if config.task == "regression":
            if not _is_numeric(y):
                raise BadRequestError(f"Target '{config.target}' must be numeric for regression")
            y = y.replace([np.inf, -np.inf], np.nan)
        keep = y.notna()
        dropped = int((~keep).sum())
        if dropped:
            notes.append(f"Dropped {dropped} row(s) with a missing target")
            X, y = X[keep], y[keep]
        if config.task == "classification":
            y = _to_text(y)
        else:
            y = y.astype(float)

    # ---- feature columns
    numeric: list[str] = []
    categorical: list[str] = []
    for name in features:
        series = X[name]
        if pd.api.types.is_bool_dtype(series):
            X[name] = series.astype(int)
            numeric.append(name)
        elif _is_numeric(series):
            infinite = int(np.isinf(series.to_numpy(dtype="float64", na_value=np.nan)).sum())
            if infinite:
                X[name] = series.replace([np.inf, -np.inf], np.nan)
                notes.append(f"Column '{name}': {infinite} infinite value(s) treated as missing")
            numeric.append(name)
        else:
            X[name] = _to_text(series)
            categorical.append(name)

    rows = int(X.shape[0])
    removed: list[str] = []
    for name in list(numeric) + list(categorical):
        series = X[name]
        unique = int(series.nunique(dropna=True))
        reason = None
        if unique == 0:
            reason = "every value is missing"
        elif unique == 1 and rows > 1:
            reason = "it has only one distinct value"
        elif (
            config.drop_id_like
            and name in categorical
            and rows >= _ID_LIKE_MIN_ROWS
            and unique >= rows * _ID_LIKE_RATIO
        ):
            reason = "it looks like an ID (almost every value is different)"
        if reason:
            removed.append(name)
            notes.append(f"Column '{name}' was dropped: {reason}")
    if removed:
        X = X.drop(columns=removed)
        numeric = [c for c in numeric if c not in removed]
        categorical = [c for c in categorical if c not in removed]
    if not numeric and not categorical:
        raise BadRequestError("No usable feature columns are left after cleaning")

    too_many = [c for c in categorical if X[c].nunique(dropna=True) > MAX_CATEGORIES]
    if too_many:
        raise BadRequestError(
            f"Column(s) {_names(too_many)} have more than {MAX_CATEGORIES} different values. "
            "Remove them from the features or turn on 'drop_id_like' if they are IDs."
        )

    # ---- drop rows (only when the user chose it)
    drop_mask = pd.Series(False, index=X.index)
    if config.numeric_missing == "drop_rows" and numeric:
        drop_mask |= X[numeric].isna().any(axis=1)
    if config.categorical_missing == "drop_rows" and categorical:
        drop_mask |= X[categorical].isna().any(axis=1)
    dropped = int(drop_mask.sum())
    if dropped:
        notes.append(f"Dropped {dropped} row(s) with missing feature values")
        X = X[~drop_mask]
        y = y[~drop_mask] if y is not None else None

    # ---- final checks
    if X.shape[0] < MIN_ROWS:
        raise BadRequestError(
            f"Only {X.shape[0]} usable row(s) left (at least {MIN_ROWS} are needed)"
        )
    if y is not None and config.task == "classification":
        counts = y.value_counts()
        if len(counts) < 2:
            raise BadRequestError("The target has only one class: classification needs at least two")
        if len(counts) > MAX_CLASSES:
            raise BadRequestError(
                f"The target has {len(counts)} different values (limit {MAX_CLASSES} classes). "
                "Is this a regression problem?"
            )
        if int(counts.min()) < 2:
            raise BadRequestError("Every class needs at least 2 rows (one class has only 1 row)")

    return Prepared(config, X.reset_index(drop=True), None if y is None else y.reset_index(drop=True),
                    numeric, categorical, rows_in, notes)


# ---------------------------------------------------------------- pipeline
def build_pipeline(prepared: Prepared) -> Pipeline:
    """Unfitted pipeline: impute + encode, then select, then scale."""
    config = prepared.config
    if config.selection == "k_best" and config.k > len(prepared.numeric) + len(prepared.categorical):
        raise BadRequestError(
            f"'k' ({config.k}) is larger than the number of feature columns "
            f"({len(prepared.numeric) + len(prepared.categorical)})"
        )

    numeric_strategy = config.numeric_missing if config.numeric_missing != "drop_rows" else "median"
    categorical_strategy = (
        config.categorical_missing if config.categorical_missing != "drop_rows" else "most_frequent"
    )

    transformers = []
    if prepared.numeric:
        transformers.append(
            (
                "numeric",
                SimpleImputer(strategy=numeric_strategy, fill_value=NUMERIC_FILL),
                prepared.numeric,
            )
        )
    if prepared.categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy=categorical_strategy, fill_value=CATEGORICAL_FILL),
                        ),
                        (
                            "encode",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=float),
                        ),
                    ]
                ),
                prepared.categorical,
            )
        )

    steps: list[tuple[str, object]] = [
        ("prepare", ColumnTransformer(transformers, verbose_feature_names_out=False)),
    ]
    if config.selection == "variance":
        steps.append(("select", VarianceThreshold(threshold=config.variance_threshold)))
    elif config.selection == "k_best":
        score = f_classif if config.task == "classification" else f_regression
        steps.append(("select", SelectKBest(score_func=score, k=config.k)))
    if config.scaling == "standard":
        steps.append(("scale", StandardScaler()))
    elif config.scaling == "minmax":
        steps.append(("scale", MinMaxScaler()))
    return Pipeline(steps)


# ----------------------------------------------------------------- preview
def _clean_float(value: float) -> float | None:
    """JSON-safe score. Missing, infinite and absurdly large scores become None."""
    number = float(value)
    if not np.isfinite(number) or abs(number) >= PERFECT_SCORE:
        return None
    return round(number, 4)


def preview(frame: pd.DataFrame, config: PreprocessConfig) -> dict:
    """What the settings would do. It fits on ALL rows, so it is only a preview:
    the real training in Phase 23C fits on the training rows only."""
    prepared = prepare(frame, config)
    pipeline = build_pipeline(prepared)
    try:
        # a feature that predicts the target perfectly divides by zero inside scikit-learn:
        # that is a valid result (reported below), not something to print as a warning
        with np.errstate(divide="ignore", invalid="ignore"):
            matrix = pipeline.fit_transform(prepared.X, prepared.y)
    except ValueError as exc:
        raise BadRequestError(f"These settings do not work with this data: {str(exc)[:200]}") from exc
    if matrix.shape[1] == 0:
        raise BadRequestError("No feature is left after selection: relax the selection settings")

    all_names = list(pipeline.named_steps["prepare"].get_feature_names_out())
    kept = [str(n) for n in pipeline.get_feature_names_out()]
    result = {
        "task": config.task,
        "target": config.target,
        "rows_in": prepared.rows_in,
        "rows_used": prepared.rows_used,
        "numeric_features": prepared.numeric,
        "categorical_features": prepared.categorical,
        "features_after_encoding": len(all_names),
        "features_kept": len(kept),
        "kept_names": kept[:MAX_PREVIEW_NAMES],
        "notes": prepared.notes,
        "scores": None,
        "preview_only": True,
    }
    if config.selection == "k_best":
        scores = pipeline.named_steps["select"].scores_
        # NaN ranks last, +infinity (a perfect predictor) ranks first
        ranked = sorted(
            zip(all_names, scores), key=lambda pair: -(-np.inf if np.isnan(pair[1]) else pair[1])
        )
        result["scores"] = [
            {"feature": str(name), "score": _clean_float(score)}
            for name, score in ranked[:MAX_PREVIEW_SCORES]
        ]
        perfect = [str(n) for n, score in ranked if not np.isnan(score) and score >= PERFECT_SCORE]
        if perfect:
            result["notes"] = prepared.notes + [
                f"Feature '{perfect[0]}' predicts the target perfectly. This often means the "
                "target is hidden inside it (data leakage): check it before you trust any accuracy."
            ]
    return result