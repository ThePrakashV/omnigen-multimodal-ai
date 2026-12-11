"""Tests of the built-in datasets (Phase 24B). Offline, tiny, no files, no network."""
import json

import pytest
import torch

from src.core.exceptions import BadRequestError
from src.dl_studio.datasets import DATASETS, list_datasets, load_dataset

CASES = [(d.name, arch) for d in DATASETS.values() for arch in d.archs]


def test_list_datasets_covers_the_registry():
    listed = list_datasets()
    assert {item["name"] for item in listed} == set(DATASETS)
    json.dumps(listed)


@pytest.mark.parametrize("name, arch", CASES)
def test_every_dataset_loads_with_matching_shapes(name, arch):
    ds = load_dataset(name, arch, 42)
    definition = DATASETS[name]
    assert ds.task == definition.task
    for tensor in (ds.x_train, ds.x_val):
        assert tensor.dtype == torch.float32
        assert tuple(tensor.shape[1:]) == ds.input_shape
        assert torch.isfinite(tensor).all()
    assert len(ds.x_train) == len(ds.y_train)
    assert len(ds.x_val) == len(ds.y_val)
    total = len(ds.x_train) + len(ds.x_val)
    assert abs(len(ds.x_val) / total - 0.2) < 0.01
    if ds.task == "classification":
        assert ds.y_train.dtype == torch.int64 and ds.y_train.ndim == 1
        assert ds.output_dim == len(ds.class_names)
        assert set(ds.y_train.unique().tolist()) == set(range(ds.output_dim))
        assert set(ds.y_val.unique().tolist()) == set(range(ds.output_dim))
    else:
        assert ds.y_train.dtype == torch.float32 and tuple(ds.y_train.shape[1:]) == (1,)
        assert ds.output_dim == 1
        assert torch.isfinite(ds.y_train).all()


def test_digits_shapes_for_cnn_and_ann():
    cnn = load_dataset("digits", "cnn")
    ann = load_dataset("digits", "ann")
    assert cnn.input_shape == (1, 8, 8)
    assert ann.input_shape == (64,)
    assert 0.0 <= float(cnn.x_train.min()) and float(cnn.x_train.max()) <= 1.0


def test_split_keeps_class_proportions():
    ds = load_dataset("digits", "ann", 3)
    for label in range(10):
        share_train = (ds.y_train == label).float().mean().item()
        share_val = (ds.y_val == label).float().mean().item()
        assert abs(share_train - share_val) < 0.03


def test_same_seed_same_data_different_seed_different_data():
    a = load_dataset("tabular_classification", "ann", 1)
    b = load_dataset("tabular_classification", "ann", 1)
    c = load_dataset("tabular_classification", "ann", 2)
    assert torch.equal(a.x_train, b.x_train) and torch.equal(a.y_val, b.y_val)
    assert not torch.equal(a.x_train, c.x_train)


def test_standardising_uses_the_train_rows_only():
    ds = load_dataset("tabular_classification", "ann", 1)
    assert torch.allclose(ds.x_train.mean(dim=0), torch.zeros(10), atol=1e-5)
    assert torch.allclose(ds.x_train.std(dim=0, unbiased=False), torch.ones(10), atol=1e-4)
    # the validation rows are shifted by the TRAIN mean, so their own mean is not exactly 0
    assert not torch.allclose(ds.x_val.mean(dim=0), torch.zeros(10), atol=1e-6)


def test_regression_target_is_standardised():
    ds = load_dataset("tabular_regression", "ann", 1)
    assert abs(float(ds.y_train.mean())) < 1e-5
    assert abs(float(ds.y_train.std(unbiased=False)) - 1.0) < 1e-4


@pytest.mark.parametrize(
    "name, arch",
    [("nope", "ann"), ("digits", "lstm"), ("waves", "cnn"), (None, "ann"), (5, "ann"), ({}, "ann")],
)
def test_bad_dataset_or_architecture_is_refused(name, arch):
    with pytest.raises(BadRequestError):
        load_dataset(name, arch)


def test_info_is_json_safe():
    info = load_dataset("waves", "lstm").info()
    json.dumps(info)
    assert info["n_train"] + info["n_val"] == 600
    assert info["class_names"] == ["sine", "square", "sawtooth"]