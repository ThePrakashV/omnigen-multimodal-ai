"""Tests of the model settings parser (Phase 24A). No torch, no files, no network."""
import pytest

from src.core.exceptions import BadRequestError
from src.dl_studio.specs import MAX_DROPOUT, MAX_WIDTH, ModelSpec


def test_defaults_for_every_architecture():
    for arch in ("ann", "cnn", "rnn", "lstm", "transformer"):
        spec = ModelSpec.from_dict({"arch": arch})
        assert spec.arch == arch
        assert spec.task == "classification"
        assert spec.dropout == 0.0


def test_ann_values_are_read():
    spec = ModelSpec.from_dict(
        {"arch": "ann", "hidden_sizes": [64, 32], "activation": "tanh", "dropout": 0.2}
    )
    assert spec.hidden_sizes == (64, 32)
    assert spec.activation == "tanh"
    assert spec.dropout == 0.2


def test_regression_task_is_accepted():
    assert ModelSpec.from_dict({"arch": "ann", "task": "regression"}).task == "regression"


def test_transformer_values_are_read():
    spec = ModelSpec.from_dict(
        {"arch": "transformer", "d_model": 32, "n_heads": 4, "num_layers": 2, "ff_dim": 64}
    )
    assert (spec.d_model, spec.n_heads, spec.num_layers, spec.ff_dim) == (32, 4, 2, 64)


def test_to_dict_has_only_relevant_keys():
    ann = ModelSpec.from_dict({"arch": "ann"}).to_dict()
    assert "hidden_sizes" in ann and "channels" not in ann and "d_model" not in ann
    lstm = ModelSpec.from_dict({"arch": "lstm"}).to_dict()
    assert lstm["hidden_size"] == 32 and "hidden_sizes" not in lstm


def test_to_dict_is_json_safe():
    import json

    for arch in ("ann", "cnn", "rnn", "lstm", "transformer"):
        json.dumps(ModelSpec.from_dict({"arch": arch}).to_dict())


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "ann",
        [],
        {},
        {"arch": "gpt"},
        {"arch": None},
        {"arch": "ann", "task": "clustering"},
        {"arch": "ann", "unknown": 1},
        {"arch": "ann", "channels": [4]},  # a cnn key on an ann
        {"arch": "cnn", "hidden_sizes": [4]},
        {"arch": "ann", "hidden_sizes": []},
        {"arch": "ann", "hidden_sizes": [1, 2, 3, 4, 5]},
        {"arch": "ann", "hidden_sizes": [0]},
        {"arch": "ann", "hidden_sizes": [MAX_WIDTH + 1]},
        {"arch": "ann", "hidden_sizes": [True]},
        {"arch": "ann", "hidden_sizes": [2.5]},
        {"arch": "ann", "hidden_sizes": "32"},
        {"arch": "ann", "activation": "swish"},
        {"arch": "ann", "dropout": -0.1},
        {"arch": "ann", "dropout": MAX_DROPOUT + 0.01},
        {"arch": "ann", "dropout": True},
        {"arch": "ann", "dropout": float("nan")},
        {"arch": "ann", "dropout": "0.1"},
        {"arch": "cnn", "channels": [8, 8, 8, 8]},
        {"arch": "lstm", "hidden_size": 0},
        {"arch": "lstm", "hidden_size": 129},
        {"arch": "lstm", "hidden_size": True},
        {"arch": "rnn", "num_layers": 3},
        {"arch": "transformer", "n_heads": 3},
        {"arch": "transformer", "n_heads": 16},
        {"arch": "transformer", "d_model": 30, "n_heads": 4},
        {"arch": "transformer", "d_model": 7},
        {"arch": "transformer", "d_model": 129},
        {"arch": "transformer", "num_layers": 3},
        {"arch": "transformer", "ff_dim": 7},
    ],
)
def test_bad_settings_are_refused(bad):
    with pytest.raises(BadRequestError):
        ModelSpec.from_dict(bad)


def test_spec_is_frozen():
    spec = ModelSpec.from_dict({"arch": "ann"})
    with pytest.raises(Exception):
        spec.arch = "cnn"  # type: ignore[misc]