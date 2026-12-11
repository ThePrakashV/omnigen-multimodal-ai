"""Phase 23C: model training (small synthetic data, real scikit-learn, no files, no network)."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.core.exceptions import BadRequestError
from src.ml_lab import preprocessing as pp
from src.ml_lab import training as tr


# ------------------------------------------------------------------ data
def cls_frame(rows: int = 120) -> pd.DataFrame:
    """Two clearly separated groups, so a sane model scores high."""
    rng = np.random.default_rng(1)
    label = np.where(np.arange(rows) % 2 == 0, "high", "low")
    centre = np.where(label == "high", 5.0, -5.0)
    return pd.DataFrame(
        {
            "x1": centre + rng.normal(0, 1, rows),
            "x2": centre + rng.normal(0, 1, rows),
            "noise": rng.normal(0, 1, rows),
            "city": rng.choice(["A", "B", "C"], rows),
            "label": label,
        }
    )


def reg_frame(rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    x1 = rng.uniform(0, 10, rows)
    x2 = rng.uniform(0, 10, rows)
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "group": rng.choice(["A", "B"], rows),
            "price": 3 * x1 - 2 * x2 + 10 + rng.normal(0, 0.5, rows),
        }
    )


def blobs(rows: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    centres = np.array([[0, 0], [10, 10], [-10, 10]])
    which = np.arange(rows) % 3
    points = centres[which] + rng.normal(0, 0.6, (rows, 2))
    return pd.DataFrame({"a": points[:, 0], "b": points[:, 1]})


def pre(task="classification", target="label", **kwargs) -> pp.PreprocessConfig:
    body = {"task": task, "target": target, **kwargs}
    if task == "clustering":
        body.pop("target")
    return pp.PreprocessConfig.from_dict(body)


def conf(task: str, algorithm: str, **kwargs) -> tr.TrainConfig:
    return tr.TrainConfig.from_dict(task, {"algorithm": algorithm, **kwargs})


# ------------------------------------------------------------------ config
def test_defaults_are_filled():
    config = conf("classification", "random_forest")
    assert config.params == {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 1}
    assert config.test_size == 0.2 and config.random_state == 42


def test_partial_params_keep_other_defaults():
    config = conf("classification", "decision_tree", params={"max_depth": 3})
    assert config.params == {"max_depth": 3, "min_samples_leaf": 1}


@pytest.mark.parametrize(
    "task,body",
    [
        ("classification", None),
        ("classification", {}),
        ("classification", {"algorithm": "svm"}),
        ("classification", {"algorithm": "kmeans"}),
        ("regression", {"algorithm": "logistic_regression"}),
        ("clustering", {"algorithm": "random_forest"}),
        ("classification", {"algorithm": "knn", "extra": 1}),
        ("classification", {"algorithm": "knn", "params": []}),
        ("classification", {"algorithm": "knn", "params": {"n_neighbors": 0}}),
        ("classification", {"algorithm": "knn", "params": {"n_neighbors": 51}}),
        ("classification", {"algorithm": "knn", "params": {"n_neighbors": 2.5}}),
        ("classification", {"algorithm": "knn", "params": {"n_neighbors": True}}),
        ("classification", {"algorithm": "knn", "params": {"n_neighbors": "5"}}),
        ("classification", {"algorithm": "knn", "params": {"metric": "euclidean"}}),
        ("classification", {"algorithm": "gaussian_nb", "params": {"var_smoothing": 1}}),
        ("classification", {"algorithm": "logistic_regression", "params": {"C": float("nan")}}),
        ("classification", {"algorithm": "logistic_regression", "params": {"C": 0}}),
        ("classification", {"algorithm": "logistic_regression", "params": {"C": 1000}}),
        ("classification", {"algorithm": "knn", "test_size": 0.05}),
        ("classification", {"algorithm": "knn", "test_size": 0.9}),
        ("classification", {"algorithm": "knn", "test_size": True}),
        ("classification", {"algorithm": "knn", "test_size": float("nan")}),
        ("classification", {"algorithm": "knn", "random_state": -1}),
        ("classification", {"algorithm": "knn", "random_state": 1.5}),
        ("classification", {"algorithm": "knn", "random_state": 10**9}),
        ("clustering", {"algorithm": "kmeans", "test_size": 0.2}),
        ("clustering", {"algorithm": "agglomerative", "params": {"linkage": "single"}}),
        ("clustering", {"algorithm": "kmeans", "params": {"n_clusters": 11}}),
        ("clustering", {"algorithm": "dbscan", "params": {"eps": 0}}),
    ],
)
def test_bad_training_settings_are_rejected(task, body):
    with pytest.raises(BadRequestError):
        tr.TrainConfig.from_dict(task, body)


def test_unknown_task_is_rejected():
    with pytest.raises(BadRequestError):
        tr.TrainConfig.from_dict("magic", {"algorithm": "knn"})


def test_describe_algorithms_lists_everything():
    info = tr.describe_algorithms()
    assert set(info) == {"classification", "regression", "clustering"}
    assert info["classification"]["knn"]["n_neighbors"] == {"type": "int", "min": 1, "max": 50, "default": 5}
    assert info["clustering"]["agglomerative"]["linkage"]["choices"] == ["ward", "complete", "average"]
    json.dumps(info)


def test_task_mismatch_is_rejected():
    with pytest.raises(BadRequestError, match="does not match"):
        tr.train(cls_frame(), pre(), conf("regression", "ridge"))


# ---------------------------------------------------------- classification
@pytest.mark.parametrize("algorithm", ["logistic_regression", "decision_tree", "random_forest", "knn", "gaussian_nb"])
def test_every_classifier_learns_separable_data(algorithm):
    result = tr.train(cls_frame(), pre(), conf("classification", algorithm))
    metrics = result["metrics"]
    assert metrics["accuracy"] >= 0.9
    assert metrics["baseline_accuracy"] == pytest.approx(0.5, abs=0.1)
    assert result["split"]["train_rows"] + result["split"]["test_rows"] == 120
    assert result["split"]["stratified"] is True
    json.dumps(result)  # JSON safe, no numpy types


def test_confusion_matrix_adds_up_to_the_test_rows():
    result = tr.train(cls_frame(), pre(), conf("classification", "random_forest", params={"n_estimators": 20}))
    matrix = result["charts"]["confusion_matrix"]
    assert matrix["labels"] == ["high", "low"]
    assert sum(sum(row) for row in matrix["matrix"]) == result["split"]["test_rows"] == 24


def test_stratified_split_keeps_both_classes_in_the_test_set():
    result = tr.train(cls_frame(), pre(), conf("classification", "knn", test_size=0.1))
    matrix = result["charts"]["confusion_matrix"]["matrix"]
    assert all(sum(row) > 0 for row in matrix)


def test_same_random_state_gives_identical_results_and_other_state_changes_the_split():
    a = tr.train(cls_frame(), pre(), conf("classification", "random_forest", random_state=7))
    b = tr.train(cls_frame(), pre(), conf("classification", "random_forest", random_state=7))
    assert a["metrics"] == b["metrics"] and a["charts"] == b["charts"]
    frame = cls_frame()
    prepared = pp.prepare(frame, pre())
    first = train_test_split(prepared.X, prepared.y, test_size=0.2, random_state=1, stratify=prepared.y)[1].index
    second = train_test_split(prepared.X, prepared.y, test_size=0.2, random_state=2, stratify=prepared.y)[1].index
    assert list(first) != list(second)


def test_pipeline_is_fitted_on_training_rows_only(monkeypatch):
    """No leakage: the scaler's mean must be the mean of the TRAINING rows."""
    captured = []
    real = tr.build_pipeline

    def spy(prepared):
        pipeline = real(prepared)
        captured.append(pipeline)
        return pipeline

    monkeypatch.setattr(tr, "build_pipeline", spy)
    frame = cls_frame()
    tr.train(frame, pre(features=["x1"]), conf("classification", "knn", test_size=0.25, random_state=5))
    prepared = pp.prepare(frame, pre(features=["x1"]))
    X_train, _X_test, _y_train, _y_test = train_test_split(
        prepared.X, prepared.y, test_size=0.25, random_state=5, stratify=prepared.y
    )
    # the engine puts the same step objects into the final pipeline, so the spy's scaler is the fitted one
    scaler = captured[0].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(X_train["x1"].mean())
    assert scaler.mean_[0] != pytest.approx(prepared.X["x1"].mean())


def test_overfitting_is_reported():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame(
        {"a": rng.normal(size=100), "b": rng.normal(size=100), "label": rng.choice(["p", "q"], 100)}
    )
    result = tr.train(frame, pre(), conf("classification", "decision_tree", params={"max_depth": 30}))
    assert result["metrics"]["train_accuracy"] == 1.0
    assert any("overfitting" in n for n in result["notes"])


def test_model_not_better_than_baseline_is_reported():
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        {"a": rng.normal(size=100), "label": rng.choice(["p", "q"], 100, p=[0.8, 0.2])}
    )
    result = tr.train(frame, pre(), conf("classification", "gaussian_nb"))
    assert result["metrics"]["accuracy"] <= result["metrics"]["baseline_accuracy"]
    assert any("not better than always guessing" in n for n in result["notes"])


def test_small_test_set_is_reported():
    result = tr.train(cls_frame(40), pre(), conf("classification", "knn", test_size=0.1))
    assert any("scores are unreliable" in n for n in result["notes"])


def test_knn_with_more_neighbours_than_training_rows():
    frame = cls_frame(24)
    with pytest.raises(BadRequestError, match="n_neighbors"):
        tr.train(frame, pre(), conf("classification", "knn", params={"n_neighbors": 50}, test_size=0.5))


def test_test_set_too_small_for_the_classes():
    rng = np.random.default_rng(6)
    frame = pd.DataFrame({"a": rng.normal(size=30), "label": [f"c{i % 15}" for i in range(30)]})
    with pytest.raises(BadRequestError, match="Could not split"):
        tr.train(frame, pre(), conf("classification", "decision_tree", test_size=0.1))


def test_importances_for_tree_and_linear_but_not_knn():
    tree = tr.train(cls_frame(), pre(), conf("classification", "random_forest", params={"n_estimators": 20}))
    assert tree["charts"]["importances"]["kind"] == "tree importance"
    top = tree["charts"]["importances"]["items"][0]["feature"]
    assert top in ("x1", "x2")
    linear = tr.train(cls_frame(), pre(), conf("classification", "logistic_regression"))
    assert linear["charts"]["importances"]["kind"] == "absolute coefficient"
    knn = tr.train(cls_frame(), pre(), conf("classification", "knn"))
    assert "importances" not in knn["charts"]


def test_coefficients_warning_when_scaling_is_off():
    result = tr.train(cls_frame(), pre(scaling="none"), conf("classification", "logistic_regression"))
    assert any("only comparable" in n for n in result["notes"])


def test_k_best_inside_training_works():
    result = tr.train(
        cls_frame(), pre(selection="k_best", k=2), conf("classification", "logistic_regression")
    )
    assert result["metrics"]["accuracy"] >= 0.9
    assert len(result["charts"]["importances"]["items"]) == 2


def test_missing_values_are_handled_inside_training():
    frame = cls_frame()
    frame.loc[[0, 3, 8], "x1"] = np.nan
    frame.loc[[2, 5], "city"] = np.nan
    result = tr.train(frame, pre(), conf("classification", "random_forest", params={"n_estimators": 10}))
    assert result["metrics"]["accuracy"] >= 0.9


def test_preprocessing_errors_pass_through():
    with pytest.raises(BadRequestError, match="does not exist"):
        tr.train(cls_frame(), pre(target="nope"), conf("classification", "knn"))


def test_result_describes_what_was_done():
    result = tr.train(cls_frame(), pre(scaling="minmax"), conf("classification", "knn"))
    assert result["task"] == "classification" and result["algorithm"] == "knn"
    assert result["target"] == "label" and result["params"] == {"n_neighbors": 5}
    assert result["preprocessing"]["scaling"] == "minmax"
    assert result["features"]["categorical"] == ["city"]
    assert result["train_seconds"] >= 0


# -------------------------------------------------------------- regression
@pytest.mark.parametrize("algorithm", ["linear_regression", "ridge", "decision_tree", "random_forest", "knn"])
def test_every_regressor_learns_linear_data(algorithm):
    result = tr.train(reg_frame(), pre("regression", "price"), conf("regression", algorithm))
    metrics = result["metrics"]
    assert metrics["r2"] >= 0.8
    assert metrics["rmse"] < metrics["baseline_rmse"]
    assert result["split"]["stratified"] is False
    json.dumps(result)


def test_linear_regression_is_almost_exact_here():
    result = tr.train(reg_frame(), pre("regression", "price"), conf("regression", "linear_regression"))
    assert result["metrics"]["r2"] > 0.99
    assert result["metrics"]["mae"] < 1.0


def test_regression_charts():
    result = tr.train(reg_frame(500), pre("regression", "price"), conf("regression", "ridge", test_size=0.5))
    points = result["charts"]["predicted_vs_actual"]
    assert len(points) == tr.MAX_POINTS
    assert set(points[0]) == {"actual", "predicted"}
    histogram = result["charts"]["residual_histogram"]
    assert len(histogram["counts"]) == 10 and len(histogram["edges"]) == 11
    assert sum(histogram["counts"]) == result["split"]["test_rows"]


def test_regression_pure_noise_is_reported():
    rng = np.random.default_rng(8)
    frame = pd.DataFrame({"a": rng.normal(size=100), "y": rng.normal(size=100)})
    result = tr.train(frame, pre("regression", "y"), conf("regression", "random_forest", params={"n_estimators": 20}))
    metrics = result["metrics"]
    assert metrics["r2"] < 0.3
    worse_than_average = metrics["rmse"] >= metrics["baseline_rmse"]
    assert worse_than_average == any("not better than always predicting" in n for n in result["notes"])


def test_regression_overfitting_is_reported():
    rng = np.random.default_rng(9)
    frame = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100), "y": rng.normal(size=100)})
    result = tr.train(frame, pre("regression", "y"), conf("regression", "decision_tree", params={"max_depth": 30}))
    assert result["metrics"]["train_r2"] > 0.99
    assert any("overfitting" in n for n in result["notes"])


# -------------------------------------------------------------- clustering
def test_kmeans_finds_three_blobs():
    result = tr.train(blobs(), pre("clustering"), conf("clustering", "kmeans", params={"n_clusters": 3}))
    metrics = result["metrics"]
    assert metrics["n_clusters"] == 3 and metrics["noise_points"] == 0
    assert metrics["silhouette"] > 0.7
    assert sorted(result["charts"]["cluster_sizes"].values()) == [30, 30, 30]
    assert result["split"] is None
    assert any("no train/test split" in n for n in result["notes"])
    json.dumps(result)


def test_agglomerative_finds_three_blobs():
    result = tr.train(blobs(), pre("clustering"), conf("clustering", "agglomerative", params={"n_clusters": 3}))
    assert result["metrics"]["n_clusters"] == 3 and result["metrics"]["silhouette"] > 0.7


def test_dbscan_finds_blobs_and_noise():
    frame = blobs()
    frame.loc[len(frame)] = [100.0, -100.0]  # one far-away point
    result = tr.train(
        frame, pre("clustering", scaling="none"), conf("clustering", "dbscan", params={"eps": 2.0, "min_samples": 5})
    )
    assert result["metrics"]["n_clusters"] == 3
    assert result["metrics"]["noise_points"] == 1


def test_dbscan_all_noise_is_reported_without_scores():
    result = tr.train(
        blobs(), pre("clustering", scaling="none"), conf("clustering", "dbscan", params={"eps": 0.01, "min_samples": 50})
    )
    assert result["metrics"]["n_clusters"] == 0 and result["metrics"]["silhouette"] is None
    assert any("Every point is noise" in n for n in result["notes"])
    json.dumps(result)


def test_projection_is_capped_and_labelled():
    frame = pd.concat([blobs(900)], ignore_index=True)
    result = tr.train(frame, pre("clustering"), conf("clustering", "kmeans"))
    points = result["charts"]["projection"]
    assert len(points) == tr.MAX_PROJECTION_POINTS
    assert set(points[0]) == {"x", "y", "cluster"}
    assert len(result["charts"]["explained_variance"]) == 2


def test_projection_with_a_single_feature():
    frame = pd.DataFrame({"a": np.r_[np.zeros(15), np.ones(15) * 10] + np.random.default_rng(0).normal(0, 0.1, 30)})
    result = tr.train(frame, pre("clustering"), conf("clustering", "kmeans", params={"n_clusters": 2}))
    assert all(p["y"] == 0.0 for p in result["charts"]["projection"])


def test_clustering_limits():
    with pytest.raises(BadRequestError, match="too large"):
        tr.train(blobs(12), pre("clustering"), conf("clustering", "kmeans", params={"n_clusters": 10}))
    big = pd.DataFrame({"a": np.arange(tr.AGGLOMERATIVE_MAX_ROWS + 1, dtype=float), "b": 1.0 * np.arange(tr.AGGLOMERATIVE_MAX_ROWS + 1) % 7})
    with pytest.raises(BadRequestError, match="limited to 3000 rows"):
        tr.train(big, pre("clustering"), conf("clustering", "agglomerative"))


def test_clustering_is_deterministic_with_random_state():
    a = tr.train(blobs(), pre("clustering"), conf("clustering", "kmeans", random_state=3))
    b = tr.train(blobs(), pre("clustering"), conf("clustering", "kmeans", random_state=3))
    assert a["metrics"] == b["metrics"] and a["charts"] == b["charts"]