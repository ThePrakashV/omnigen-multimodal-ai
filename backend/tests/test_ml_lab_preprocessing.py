"""Phase 23B: preprocessing (pure functions plus scikit-learn, no files, no network)."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src.core.exceptions import BadRequestError
from src.ml_lab import preprocessing as pp

ROWS = 60


def make_frame(rows: int = ROWS) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    income = rng.normal(50, 10, rows).round(2)
    frame = pd.DataFrame(
        {
            "age": rng.integers(20, 60, rows).astype(float),
            "income": income,
            "city": np.where(np.arange(rows) % 3 == 0, "Chennai", np.where(np.arange(rows) % 3 == 1, "Madurai", "Salem")),
            "member": (np.arange(rows) % 2 == 0),
            "user_id": [f"user{i}" for i in range(rows)],
            "const": 1,
            "label": np.where(np.arange(rows) % 2 == 0, "yes", "no"),
            "price": (income * 3 + 5 + rng.normal(0, 3, rows)).round(2),
        }
    )
    frame.loc[[i for i in (1, 5, 9) if i < rows], "age"] = np.nan
    frame.loc[[i for i in (2, 4) if i < rows], "city"] = np.nan
    return frame


def cfg(**kwargs) -> pp.PreprocessConfig:
    base = {"task": "classification", "target": "label"}
    base.update(kwargs)
    return pp.PreprocessConfig.from_dict(base)


# ------------------------------------------------------------------ config
def test_default_config():
    config = cfg()
    assert config.numeric_missing == "median"
    assert config.categorical_missing == "most_frequent"
    assert config.scaling == "standard"
    assert config.selection == "none"
    assert config.drop_id_like is True
    assert config.features is None


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        "x",
        {"task": "magic", "target": "label"},
        {"target": "label"},
        {"task": "classification"},
        {"task": "classification", "target": "  "},
        {"task": "classification", "target": 5},
        {"task": "classification", "target": "label", "unknown": 1},
        {"task": "classification", "target": "label", "scaling": "log"},
        {"task": "classification", "target": "label", "numeric_missing": "median; DROP TABLE"},
        {"task": "classification", "target": "label", "categorical_missing": "mean"},
        {"task": "classification", "target": "label", "selection": "pca"},
        {"task": "classification", "target": "label", "k": 0},
        {"task": "classification", "target": "label", "k": 51},
        {"task": "classification", "target": "label", "k": True},
        {"task": "classification", "target": "label", "k": 2.5},
        {"task": "classification", "target": "label", "variance_threshold": -1},
        {"task": "classification", "target": "label", "variance_threshold": 1001},
        {"task": "classification", "target": "label", "variance_threshold": float("nan")},
        {"task": "classification", "target": "label", "variance_threshold": "1"},
        {"task": "classification", "target": "label", "drop_id_like": "yes"},
        {"task": "classification", "target": "label", "features": "age"},
        {"task": "classification", "target": "label", "features": ["age", 3]},
        {"task": "clustering", "target": "label"},
        {"task": "clustering", "selection": "k_best"},
    ],
)
def test_bad_config_is_rejected(body):
    with pytest.raises(BadRequestError):
        pp.PreprocessConfig.from_dict(body)


def test_clustering_needs_no_target():
    config = pp.PreprocessConfig.from_dict({"task": "clustering"})
    assert config.target is None


def test_features_are_deduplicated_and_trimmed():
    config = cfg(features=["age", " age ", "income"])
    assert config.features == ("age", "income")


# ----------------------------------------------------------------- prepare
def test_default_features_exclude_target():
    prepared = pp.prepare(make_frame(), cfg())
    assert "label" not in prepared.X.columns
    assert prepared.y is not None and list(prepared.y.unique()) == ["yes", "no"]


def test_prepare_does_not_change_the_input_frame():
    frame = make_frame()
    before = frame.copy(deep=True)
    pp.prepare(frame, cfg())
    pd.testing.assert_frame_equal(frame, before)


def test_unknown_target_and_features():
    with pytest.raises(BadRequestError, match="does not exist"):
        pp.prepare(make_frame(), cfg(target="nope"))
    with pytest.raises(BadRequestError, match="Unknown column"):
        pp.prepare(make_frame(), cfg(features=["age", "nope"]))


def test_target_cannot_be_a_feature():
    with pytest.raises(BadRequestError, match="cannot also be a feature"):
        pp.prepare(make_frame(), cfg(features=["age", "label"]))


def test_no_feature_columns():
    frame = make_frame()[["label"]]
    with pytest.raises(BadRequestError, match="at least one feature"):
        pp.prepare(frame, cfg())


def test_rows_with_missing_target_are_dropped():
    frame = make_frame()
    frame.loc[[0, 1], "label"] = np.nan
    prepared = pp.prepare(frame, cfg())
    assert prepared.rows_used == ROWS - 2
    assert any("missing target" in n for n in prepared.notes)


def test_regression_target_must_be_numeric():
    with pytest.raises(BadRequestError, match="must be numeric"):
        pp.prepare(make_frame(), cfg(task="regression", target="label"))


def test_regression_infinite_target_is_dropped():
    frame = make_frame()
    frame.loc[3, "price"] = np.inf
    prepared = pp.prepare(frame, cfg(task="regression", target="price"))
    assert prepared.rows_used == ROWS - 1
    assert prepared.y.dtype == float


def test_classification_target_becomes_text():
    frame = make_frame()
    frame["grade"] = np.where(np.arange(ROWS) % 2 == 0, 1, 0)
    prepared = pp.prepare(frame, cfg(target="grade"))
    assert set(prepared.y.unique()) == {"0", "1"}


def test_one_class_is_rejected():
    frame = make_frame()
    frame["label"] = "yes"
    with pytest.raises(BadRequestError, match="only one class"):
        pp.prepare(frame, cfg())


def test_too_many_classes_is_rejected():
    frame = make_frame()
    frame["label"] = [f"c{i % 25}" for i in range(ROWS)]
    with pytest.raises(BadRequestError, match="limit 20 classes"):
        pp.prepare(frame, cfg())


def test_class_with_one_row_is_rejected():
    frame = make_frame()
    frame.loc[0, "label"] = "rare"
    with pytest.raises(BadRequestError, match="at least 2 rows"):
        pp.prepare(frame, cfg())


def test_infinite_feature_values_become_missing_with_note():
    frame = make_frame()
    frame.loc[7, "income"] = np.inf
    prepared = pp.prepare(frame, cfg())
    assert not np.isinf(prepared.X["income"].to_numpy(dtype=float)).any()
    assert any("infinite" in n for n in prepared.notes)


def test_useless_columns_are_dropped_with_notes():
    frame = make_frame()
    frame["empty"] = np.nan
    prepared = pp.prepare(frame, cfg())
    text = " | ".join(prepared.notes)
    assert "'const' was dropped" in text and "only one distinct value" in text
    assert "'empty' was dropped" in text and "every value is missing" in text
    assert "'user_id' was dropped" in text and "looks like an ID" in text
    for name in ("const", "empty", "user_id"):
        assert name not in prepared.X.columns


def test_id_column_kept_only_when_allowed_but_then_too_many_categories():
    with pytest.raises(BadRequestError, match="more than 20 different values"):
        pp.prepare(make_frame(), cfg(drop_id_like=False))


def test_too_many_categories_is_rejected():
    frame = make_frame()
    frame["zip"] = [f"z{i % 30}" for i in range(ROWS)]  # 30 values, not ID-like (50%)
    with pytest.raises(BadRequestError, match="'zip'"):
        pp.prepare(frame, cfg())


def test_column_kinds():
    prepared = pp.prepare(make_frame(), cfg())
    assert prepared.numeric == ["age", "income", "member", "price"]  # price is a feature here
    assert prepared.categorical == ["city"]
    assert prepared.X["member"].dtype.kind in "iu"  # bool became 0 / 1


def test_drop_rows_options():
    prepared = pp.prepare(make_frame(), cfg(numeric_missing="drop_rows"))
    assert prepared.rows_used == ROWS - 3
    assert prepared.X["age"].notna().all()
    prepared = pp.prepare(make_frame(), cfg(categorical_missing="drop_rows"))
    assert prepared.rows_used == ROWS - 2
    prepared = pp.prepare(make_frame(), cfg(numeric_missing="drop_rows", categorical_missing="drop_rows"))
    assert prepared.rows_used == ROWS - 5


def test_too_few_rows_left():
    with pytest.raises(BadRequestError, match="at least 10"):
        pp.prepare(make_frame(8), cfg())


def test_no_usable_columns():
    frame = pd.DataFrame({"a": [1] * 20, "b": ["x"] * 20, "label": ["p", "q"] * 10})
    with pytest.raises(BadRequestError, match="No usable feature"):
        pp.prepare(frame, cfg())


def test_clustering_prepare_has_no_target():
    prepared = pp.prepare(make_frame(), pp.PreprocessConfig.from_dict({"task": "clustering", "features": ["age", "income"]}))
    assert prepared.y is None
    assert list(prepared.X.columns) == ["age", "income"]


# ---------------------------------------------------------------- pipeline
def run(config, frame=None):
    prepared = pp.prepare(frame if frame is not None else make_frame(), config)
    pipeline = pp.build_pipeline(prepared)
    return prepared, pipeline, pipeline.fit_transform(prepared.X, prepared.y)


def test_pipeline_is_not_fitted_when_built():
    prepared = pp.prepare(make_frame(), cfg())
    pipeline = pp.build_pipeline(prepared)
    with pytest.raises(NotFittedError):
        pipeline.transform(prepared.X)


def test_pipeline_output_has_no_missing_values_and_one_hot_columns():
    prepared, pipeline, matrix = run(cfg())
    assert not np.isnan(matrix).any()
    names = list(pipeline.get_feature_names_out())
    assert names[:4] == ["age", "income", "member", "price"]
    assert sorted(n for n in names if n.startswith("city_")) == ["city_Chennai", "city_Madurai", "city_Salem"]
    assert matrix.shape == (ROWS, 7)  # 4 numeric + 3 cities


def test_standard_and_minmax_scaling():
    _p, _pipe, standard = run(cfg(scaling="standard"))
    assert np.allclose(standard.mean(axis=0), 0, atol=1e-9)
    _p, _pipe, minmax = run(cfg(scaling="minmax"))
    assert minmax.min() >= 0 and minmax.max() <= 1
    _p, _pipe, raw = run(cfg(scaling="none"))
    assert raw[:, 1].max() > 5  # income stays in its own units


def test_imputation_values():
    frame = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 10.0, np.nan] + [2.0] * 15,
            "c": ["x", "x", "y", np.nan] + ["x"] * 16,
            "label": ["p", "q"] * 10,
        }
    )
    for strategy, expected in (("median", 2.0), ("mean", frame["a"].mean()), ("constant", 0.0)):
        _p, _pipe, matrix = run(cfg(numeric_missing=strategy, scaling="none"), frame)
        assert matrix[4, 0] == pytest.approx(expected)
    _p, pipeline, matrix = run(cfg(scaling="none"), frame)
    names = list(pipeline.get_feature_names_out())
    assert matrix[3, names.index("c_x")] == 1.0  # most_frequent filled the gap
    _p, pipeline, matrix = run(cfg(categorical_missing="constant", scaling="none"), frame)
    names = list(pipeline.get_feature_names_out())
    assert "c_missing" in names and matrix[3, names.index("c_missing")] == 1.0


def test_variance_selection_removes_low_variance_columns():
    frame = make_frame()
    frame["tiny"] = np.where(np.arange(ROWS) == 0, 1.0, 0.0) * 0.01 + 5  # variance ~ 0.0000
    prepared = pp.prepare(frame, cfg(selection="variance", variance_threshold=0.01, scaling="none"))
    pipeline = pp.build_pipeline(prepared)
    pipeline.fit(prepared.X, prepared.y)
    names = list(pipeline.get_feature_names_out())
    assert "tiny" not in names and "income" in names


def test_k_best_keeps_k_features_and_the_signal():
    frame = make_frame()
    prepared, pipeline, matrix = run(cfg(task="regression", target="price", selection="k_best", k=2), frame)
    assert matrix.shape[1] == 2
    assert "income" in list(pipeline.get_feature_names_out())  # price is about 3 * income + noise


def test_k_larger_than_feature_columns_is_rejected():
    prepared = pp.prepare(make_frame(), cfg(selection="k_best", k=6))  # only 5 feature columns
    with pytest.raises(BadRequestError, match="larger than the number of feature columns"):
        pp.build_pipeline(prepared)


def test_unknown_category_at_prediction_time_does_not_crash():
    prepared = pp.prepare(make_frame(), cfg())
    pipeline = pp.build_pipeline(prepared)
    pipeline.fit(prepared.X.iloc[:40], prepared.y.iloc[:40])
    new = prepared.X.iloc[40:45].copy()
    new["city"] = "Atlantis"
    assert pipeline.transform(new).shape[0] == 5


def test_fitting_on_train_rows_only_uses_train_statistics():
    """The scaler must learn from the training rows, never from the test rows."""
    frame = make_frame()
    prepared = pp.prepare(frame, cfg(features=["income"]))
    pipeline = pp.build_pipeline(prepared)
    train = prepared.X.iloc[:40]
    pipeline.fit(train, prepared.y.iloc[:40])
    scaler_mean = pipeline.named_steps["scale"].mean_[0]
    assert scaler_mean == pytest.approx(train["income"].mean())
    assert scaler_mean != pytest.approx(prepared.X["income"].mean())


def test_clustering_pipeline_without_target():
    config = pp.PreprocessConfig.from_dict({"task": "clustering", "selection": "variance"})
    prepared = pp.prepare(make_frame(), config)
    matrix = pp.build_pipeline(prepared).fit_transform(prepared.X)
    assert matrix.shape[0] == ROWS


# ----------------------------------------------------------------- preview
def test_preview_result():
    result = pp.preview(make_frame(), cfg(task="regression", target="price", selection="k_best", k=3))
    assert result["preview_only"] is True
    assert result["rows_in"] == ROWS and result["rows_used"] == ROWS
    assert result["features_after_encoding"] == 8  # 3 numeric + 3 cities + 2 labels
    assert result["features_kept"] == 3
    assert result["scores"][0]["feature"] == "income"
    assert [s["score"] for s in result["scores"]] == sorted((s["score"] for s in result["scores"]), reverse=True)
    json.dumps(result)  # must be JSON safe


def test_preview_without_selection_has_no_scores():
    result = pp.preview(make_frame(), cfg())
    assert result["scores"] is None
    assert result["features_kept"] == result["features_after_encoding"]


def test_preview_when_every_feature_is_removed():
    frame = make_frame()
    with pytest.raises(BadRequestError):
        pp.preview(frame, cfg(features=["member"], selection="variance", variance_threshold=1000))


def test_preview_clustering():
    result = pp.preview(make_frame(), pp.PreprocessConfig.from_dict({"task": "clustering", "scaling": "minmax"}))
    assert result["target"] is None and result["rows_used"] == ROWS


def test_perfect_predictor_is_reported_as_possible_leakage():
    n = 40
    frame = pd.DataFrame(
        {
            "x": np.arange(n, dtype=float),
            "noise": np.random.default_rng(1).normal(size=n),
            "y": np.arange(n, dtype=float) * 2,
            "lab": ["p", "q"] * 20,
        }
    )
    reg = pp.preview(frame, pp.PreprocessConfig.from_dict(
        {"task": "regression", "target": "y", "features": ["x", "noise"], "selection": "k_best", "k": 1}))
    assert reg["scores"][0]["feature"] == "x" and reg["scores"][0]["score"] is None
    assert any("predicts the target perfectly" in n for n in reg["notes"])
    json.dumps(reg)

    frame["same"] = np.where(frame["lab"] == "p", 1.0, 2.0)
    cls = pp.preview(frame, pp.PreprocessConfig.from_dict(
        {"task": "classification", "target": "lab", "features": ["same", "noise"], "selection": "k_best", "k": 1}))
    assert cls["scores"][0]["feature"] == "same"
    assert any("data leakage" in n for n in cls["notes"])