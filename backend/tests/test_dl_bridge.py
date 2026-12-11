"""Phase 24G: the ML Lab bridge. Real Phase 23 code (store, preprocessing, trainer) with small tables.

Tests whose name contains 'real_trainer' also train the ANN (they need torch)."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.core.exceptions import BadRequestError, NotFoundError
from src.dl_studio import bridge as bridge_module
from src.dl_studio.bridge import BridgedDataset, build_source, compare
from src.ml_lab import training as ml_training
from src.ml_lab.datasets import DatasetStore
from src.ml_lab.preprocessing import PreprocessConfig, prepare
from src.ml_lab.validation import Limits

PRE_CLASS = {"task": "classification", "target": "label"}
PRE_REG = {"task": "regression", "target": "price"}


def classification_csv(rows: int = 300, seed: int = 0, labels=("no", "yes")) -> bytes:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, rows).astype(float)
    income = rng.normal(50, 15, rows)
    city = rng.choice(["chennai", "delhi", "pune"], rows)
    score = age + 0.5 * income + rng.normal(0, 5, rows)
    label = np.where(score > np.median(score), labels[1], labels[0])
    frame = pd.DataFrame({"age": age, "income": income, "city": city, "label": label})
    frame.loc[rng.choice(rows, 15, replace=False), "age"] = np.nan  # some missing values
    return frame.to_csv(index=False).encode()


def regression_csv(rows: int = 300, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    area = rng.uniform(30, 200, rows)
    rooms = rng.integers(1, 6, rows).astype(float)
    city = rng.choice(["chennai", "delhi", "pune"], rows)
    price = 3 * area + 20 * rooms + rng.normal(0, 10, rows) + 500
    return pd.DataFrame({"area": area, "rooms": rooms, "city": city, "price": price}).to_csv(index=False).encode()


@pytest.fixture
def store(tmp_path):
    return DatasetStore(tmp_path / "ml", Limits(max_bytes=5_000_000, max_rows=10_000, max_columns=50), 20)


def save(store, data: bytes, user_id: int = 1) -> str:
    return store.save(user_id, "table.csv", data)["id"]


def body(dataset_id: str, pre=PRE_CLASS, **extra) -> dict:
    return {"dataset_id": dataset_id, "preprocess": dict(pre), **extra}


def split_of(store, dataset_id, pre_dict, test_size=0.2, random_state=42):
    """The split the ML Lab trainer makes (the same call as in Phase 23)."""
    _meta, frame = store.load_frame(1, dataset_id)
    pre = PreprocessConfig.from_dict(pre_dict)
    prepared = prepare(frame, pre)
    stratify = prepared.y if pre.task == "classification" else None
    return train_test_split(prepared.X, prepared.y, test_size=test_size, random_state=random_state, stratify=stratify)


# ------------------------------------------------------------------ source
def test_source_describes_the_table(store):
    dataset_id = save(store, classification_csv())
    source = build_source(store, 1, body(dataset_id))
    assert source.name == f"ml_lab:{dataset_id}" and source.task == "classification"
    described = source.describe()
    json.dumps(described)
    assert described == {
        "kind": "ml_lab", "dataset_id": dataset_id, "dataset_name": "table.csv", "task": "classification",
        "target": "label", "test_size": 0.2, "random_state": 42,
    }


def test_split_settings_are_read_and_checked_by_the_ml_lab(store):
    dataset_id = save(store, classification_csv())
    source = build_source(store, 1, body(dataset_id, test_size=0.3, random_state=7))
    assert (source.test_size, source.random_state) == (0.3, 7)
    for bad in ({"test_size": 0.9}, {"test_size": 0.01}, {"random_state": -1}, {"random_state": 10**9}):
        with pytest.raises(BadRequestError):
            build_source(store, 1, body(dataset_id, **bad))


def test_another_users_table_is_not_found(store):
    dataset_id = save(store, classification_csv(), user_id=1)
    with pytest.raises(NotFoundError):
        build_source(store, 2, body(dataset_id))


@pytest.mark.parametrize("bad_id", ["", "abc", "../x", "0" * 32, None, 5])
def test_bad_dataset_ids_are_not_found(store, bad_id):
    save(store, classification_csv())
    with pytest.raises(NotFoundError):
        build_source(store, 1, {"dataset_id": bad_id, "preprocess": PRE_CLASS})


@pytest.mark.parametrize(
    "pre",
    [
        None,
        "classification",
        {},
        {"task": "classification"},  # no target
        {"task": "classification", "target": "nope"},
        {"task": "classification", "target": "label", "scaling": "magic"},
        {"task": "classification", "target": "label", "unknown": 1},
        {"task": "classification", "target": "label", "features": ["label"]},
        {"task": "classification", "target": "label", "features": ["nope"]},
        {"task": "clustering"},
    ],
)
def test_bad_preprocessing_is_refused_before_queueing(store, pre):
    dataset_id = save(store, classification_csv())
    with pytest.raises(BadRequestError):
        build_source(store, 1, {"dataset_id": dataset_id, "preprocess": pre})


def test_a_regression_target_must_be_numeric(store):
    dataset_id = save(store, classification_csv())
    with pytest.raises(BadRequestError):
        build_source(store, 1, body(dataset_id, {"task": "regression", "target": "city"}))


def test_too_many_classes_are_refused(store):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"x": rng.normal(size=300), "label": [f"c{i % 25}" for i in range(300)]})
    dataset_id = save(store, frame.to_csv(index=False).encode())
    with pytest.raises(BadRequestError, match="classes"):
        build_source(store, 1, body(dataset_id))


# -------------------------------------------------------------------- load
def test_classification_table_becomes_tensors(store):
    dataset_id = save(store, classification_csv())
    ds = build_source(store, 1, body(dataset_id)).load()
    assert isinstance(ds, BridgedDataset) and ds.task == "classification"
    assert ds.input_shape == (5,)  # age, income and 3 cities (one-hot)
    assert ds.output_dim == 2 and ds.class_names == ["no", "yes"]
    x_train, x_val = np.asarray(ds.x_train), np.asarray(ds.x_val)
    assert x_train.dtype == np.float32 and x_train.shape == (240, 5) and x_val.shape == (60, 5)
    assert np.isfinite(x_train).all() and np.isfinite(x_val).all()  # the missing ages were filled
    assert np.asarray(ds.y_train).dtype == np.int64 and set(np.unique(ds.y_train)) == {0, 1}
    assert ds.name == f"ml_lab:{dataset_id}" and ds.info()["n_train"] == 240
    json.dumps(ds.info())


def test_the_split_is_exactly_the_ml_lab_split(store):
    dataset_id = save(store, classification_csv())
    source = build_source(store, 1, body(dataset_id))
    ds = source.load()
    *_rest, y_test = split_of(store, dataset_id, PRE_CLASS)
    mapped = np.array([ds.class_names.index(v) for v in y_test])
    assert np.array_equal(np.asarray(ds.y_val), mapped)  # the very same test rows, in the same order

    _meta, frame = store.load_frame(1, dataset_id)
    config = ml_training.TrainConfig.from_dict("classification", {"algorithm": "logistic_regression"})
    result = ml_training.train(frame, source.pre, config)
    assert result["split"]["test_rows"] == len(ds.x_val) and result["split"]["train_rows"] == len(ds.x_train)
    y_train, y_val = np.asarray(ds.y_train), np.asarray(ds.y_val)
    baseline = float((y_val == np.bincount(y_train).argmax()).mean())
    assert round(baseline, 4) == result["metrics"]["baseline_accuracy"]


def test_other_split_settings_change_the_split(store):
    dataset_id = save(store, classification_csv())
    ds = build_source(store, 1, body(dataset_id, test_size=0.5, random_state=3)).load()
    assert len(ds.x_val) == 150 and len(ds.x_train) == 150
    *_rest, y_test = split_of(store, dataset_id, PRE_CLASS, test_size=0.5, random_state=3)
    assert np.array_equal(np.asarray(ds.y_val), np.array([ds.class_names.index(v) for v in y_test]))


def test_the_split_keeps_the_class_proportions(store):
    dataset_id = save(store, classification_csv())
    ds = build_source(store, 1, body(dataset_id)).load()
    share_train = float(np.mean(np.asarray(ds.y_train) == 1))
    share_val = float(np.mean(np.asarray(ds.y_val) == 1))
    assert abs(share_train - share_val) < 0.05


def test_scaling_is_fitted_on_the_train_rows_only(store):
    dataset_id = save(store, classification_csv())
    ds = build_source(store, 1, body(dataset_id)).load()
    x_train, x_val = np.asarray(ds.x_train), np.asarray(ds.x_val)
    assert np.allclose(x_train.mean(axis=0), 0, atol=1e-4)  # standard scaling on the train rows
    assert not np.allclose(x_val.mean(axis=0), 0, atol=1e-3)  # the validation rows were only transformed


def test_selection_changes_the_number_of_columns(store):
    dataset_id = save(store, classification_csv())
    pre = {**PRE_CLASS, "selection": "k_best", "k": 2}
    assert build_source(store, 1, body(dataset_id, pre)).load().input_shape == (2,)


def test_regression_target_is_standardised_with_the_train_statistics(store):
    dataset_id = save(store, regression_csv())
    ds = build_source(store, 1, body(dataset_id, PRE_REG)).load()
    assert ds.task == "regression" and ds.output_dim == 1 and ds.class_names is None
    y_train, y_val = np.asarray(ds.y_train), np.asarray(ds.y_val)
    assert y_train.dtype == np.float32 and y_train.shape == (240, 1)
    assert abs(float(y_train.mean())) < 1e-4 and abs(float(y_train.std()) - 1.0) < 1e-3
    *_rest, y_test = split_of(store, dataset_id, PRE_REG)
    assert np.allclose(y_val[:, 0] * ds.target_std + ds.target_mean, y_test.to_numpy(), atol=1e-2)  # back to dollars
    assert ds.target_std > 50  # the real unit is large, so the conversion matters


def test_too_many_columns_after_encoding_are_refused(store):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({f"c{i}": [f"v{(j + i) % 19}" for j in range(300)] for i in range(14)})  # 14 x 19 = 266 columns
    frame["label"] = np.where(rng.normal(size=300) > 0, "a", "b")
    dataset_id = save(store, frame.to_csv(index=False).encode())
    source = build_source(store, 1, body(dataset_id))
    with pytest.raises(BadRequestError, match="allows 256"):
        source.load()


def test_a_test_set_smaller_than_the_number_of_classes_is_a_clear_error(store):
    frame = pd.DataFrame({"x": np.arange(15.0), "label": [f"c{i % 5}" for i in range(15)]})  # 5 classes, 3 rows each
    dataset_id = save(store, frame.to_csv(index=False).encode())
    source = build_source(store, 1, body(dataset_id, test_size=0.1))  # only 2 test rows for 5 classes
    with pytest.raises(BadRequestError, match="Could not split"):
        source.load()


def test_a_class_with_one_row_is_refused_by_the_ml_lab_already(store):
    frame = pd.DataFrame({"x": np.arange(12.0), "label": ["a"] * 6 + ["b"] * 5 + ["rare"]})
    dataset_id = save(store, frame.to_csv(index=False).encode())
    with pytest.raises(BadRequestError, match="at least 2 rows"):
        build_source(store, 1, body(dataset_id))


# ----------------------------------------------------------------- compare
def fake_dl_result(ds: BridgedDataset, accuracy: float = 0.8, baseline_shift: float = 0.0) -> dict:
    y_train, y_val = np.asarray(ds.y_train), np.asarray(ds.y_val)
    baseline = float((y_val == np.bincount(y_train).argmax()).mean())
    return {
        "metrics": {"accuracy": accuracy, "train_accuracy": accuracy + 0.05, "baseline_accuracy": baseline + baseline_shift},
        "train_seconds": 1.5,
        "notes": [],
    }


def test_compare_lines_up_the_ann_and_ml_lab_models(store):
    dataset_id = save(store, classification_csv())
    source = build_source(store, 1, body(dataset_id))
    ds = source.load()
    result = compare(source, fake_dl_result(ds), ds, ["logistic_regression", "decision_tree"])
    json.dumps(result)
    assert result["task"] == "classification" and result["primary_metric"] == "accuracy"
    assert [m["model"] for m in result["models"]] == ["ann", "logistic_regression", "decision_tree"]
    assert [m["kind"] for m in result["models"]] == ["deep_learning", "ml_lab", "ml_lab"]
    assert result["same_split"] is True
    assert result["split"] == {"test_size": 0.2, "random_state": 42, "test_rows": 60}
    for model in result["models"]:
        assert set(model["metrics"]) == {"accuracy", "train_accuracy", "baseline_accuracy"} and model["test_rows"] == 60
    assert result["best_by_primary_metric"] in {m["model"] for m in result["models"]}
    assert any("noise" in note for note in result["notes"])


def test_compare_notices_when_the_rows_do_not_match(store):
    dataset_id = save(store, classification_csv())
    source = build_source(store, 1, body(dataset_id))
    ds = source.load()
    result = compare(source, fake_dl_result(ds, baseline_shift=0.1), ds, ["logistic_regression"])
    assert result["same_split"] is False
    assert any("may not have seen the same rows" in note for note in result["notes"])


def test_compare_regression_uses_the_original_unit(store):
    dataset_id = save(store, regression_csv())
    source = build_source(store, 1, body(dataset_id, PRE_REG))
    ds = source.load()
    y_val = np.asarray(ds.y_val)
    standard_baseline = float(np.sqrt(np.mean(y_val ** 2)))  # the mean of the standardised train target is 0
    dl = {"metrics": {"rmse": 0.2, "mae": 0.15, "r2": 0.96, "train_r2": 0.97, "baseline_rmse": standard_baseline},
          "train_seconds": 2.0, "notes": []}
    result = compare(source, dl, ds, ["linear_regression", "ridge"])
    assert result["primary_metric"] == "rmse" and result["same_split"] is True
    ann = result["models"][0]["metrics"]
    assert ann["rmse"] == round(0.2 * ds.target_std, 4) and ann["mae"] == round(0.15 * ds.target_std, 4)
    assert ann["r2"] == 0.96  # R2 has no unit
    assert set(ann) == {"rmse", "mae", "r2", "train_r2", "baseline_rmse"}
    assert result["best_by_primary_metric"] in {"ann", "linear_regression", "ridge"}
    assert result["models"][1]["metrics"]["r2"] > 0.9  # the data is nearly linear


@pytest.mark.parametrize(
    "algorithms",
    [[], ["a", "b", "c", "d"], ["knn", "knn"], ["gpt"], ["linear_regression"], [1], "knn", None, ["knn", None]],
)
def test_compare_refuses_bad_algorithm_lists(store, algorithms):
    dataset_id = save(store, classification_csv())
    source = build_source(store, 1, body(dataset_id))
    ds = source.load()
    with pytest.raises(BadRequestError):
        compare(source, fake_dl_result(ds), ds, algorithms)


# ---------------------------------------------------- real ANN (needs torch)
def test_real_trainer_ann_on_an_ml_lab_table_then_compare(store):
    from src.dl_studio.specs import ModelSpec
    from src.dl_studio.trainer import TrainConfig, TrainLimits, train_model

    dataset_id = save(store, classification_csv(rows=400))
    source = build_source(store, 1, body(dataset_id))
    limits = TrainLimits(threads=2)
    config = TrainConfig.from_dict({"dataset": source.name, "epochs": 12, "batch_size": 32}, limits)
    outcome = train_model(ModelSpec.from_dict({"arch": "ann"}), config, limits=limits, dataset=source.load())
    result = outcome.result
    assert result["dataset"]["name"] == source.name and result["dataset"]["class_names"] == ["no", "yes"]
    assert result["metrics"]["accuracy"] > result["metrics"]["baseline_accuracy"] + 0.1

    table = compare(source, result, outcome.dataset, ["logistic_regression", "random_forest"])
    assert table["same_split"] is True and len(table["models"]) == 3


def test_real_trainer_regression_on_an_ml_lab_table(store):
    from src.dl_studio.specs import ModelSpec
    from src.dl_studio.trainer import TrainConfig, TrainLimits, train_model

    dataset_id = save(store, regression_csv(rows=400))
    source = build_source(store, 1, body(dataset_id, PRE_REG))
    limits = TrainLimits(threads=2)
    config = TrainConfig.from_dict({"dataset": source.name, "epochs": 25, "batch_size": 32}, limits)
    outcome = train_model(ModelSpec.from_dict({"arch": "ann", "task": "regression"}), config, limits=limits, dataset=source.load())
    assert outcome.result["metrics"]["r2"] > 0.5
    table = compare(source, outcome.result, outcome.dataset, ["linear_regression"])
    assert table["same_split"] is True
    ann, linear = table["models"]
    assert ann["metrics"]["baseline_rmse"] == pytest.approx(linear["metrics"]["baseline_rmse"], abs=0.01 * linear["metrics"]["baseline_rmse"])