"""Tests of the network builders (Phase 24A). Tiny tensors only, CPU only, no files, no network."""
import pytest
import torch

from src.core.exceptions import BadRequestError
from src.dl_studio.models import (
    TinyTransformer,
    build_model,
    count_parameters,
    model_summary,
)
from src.dl_studio.specs import ModelSpec

BATCH = 4
SHAPES = {
    "ann": (10,),
    "cnn": (1, 8, 8),
    "rnn": (12, 3),
    "lstm": (12, 3),
    "transformer": (12, 3),
}


def spec_for(arch: str, **extra) -> ModelSpec:
    return ModelSpec.from_dict({"arch": arch, **extra})


@pytest.fixture(autouse=True)
def fixed_seed():
    torch.manual_seed(0)


@pytest.mark.parametrize("arch", list(SHAPES))
def test_classifier_output_shape(arch):
    model = build_model(spec_for(arch), SHAPES[arch], 3)
    out = model(torch.randn(BATCH, *SHAPES[arch]))
    assert out.shape == (BATCH, 3)


@pytest.mark.parametrize("arch", list(SHAPES))
def test_regression_output_shape(arch):
    model = build_model(spec_for(arch, task="regression"), SHAPES[arch], 1)
    out = model(torch.randn(BATCH, *SHAPES[arch]))
    assert out.shape == (BATCH, 1)


@pytest.mark.parametrize("arch", list(SHAPES))
def test_gradients_reach_every_parameter(arch):
    model = build_model(spec_for(arch), SHAPES[arch], 3)
    x = torch.randn(BATCH, *SHAPES[arch])
    loss = torch.nn.functional.cross_entropy(model(x), torch.tensor([0, 1, 2, 0]))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_ann_follows_the_settings():
    model = build_model(spec_for("ann", hidden_sizes=[16, 8], activation="tanh"), (10,), 2)
    linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [(10, 16), (16, 8), (8, 2)]
    assert any(isinstance(m, torch.nn.Tanh) for m in model.modules())


def test_cnn_handles_a_tiny_image_with_three_blocks():
    model = build_model(spec_for("cnn", channels=[4, 8, 8]), (1, 4, 4), 3)
    assert model(torch.randn(2, 1, 4, 4)).shape == (2, 3)


def test_cnn_handles_a_one_pixel_image():
    model = build_model(spec_for("cnn", channels=[4, 4]), (1, 1, 1), 2)
    assert model(torch.randn(2, 1, 1, 1)).shape == (2, 2)


def test_lstm_has_more_parameters_than_rnn_of_same_size():
    rnn = build_model(spec_for("rnn", hidden_size=16), (12, 3), 2)
    lstm = build_model(spec_for("lstm", hidden_size=16), (12, 3), 2)
    assert count_parameters(lstm) > count_parameters(rnn)


def test_two_layer_lstm_works():
    model = build_model(spec_for("lstm", num_layers=2, dropout=0.1), (12, 3), 2)
    assert model(torch.randn(BATCH, 12, 3)).shape == (BATCH, 2)


def test_transformer_attention_maps():
    model = build_model(spec_for("transformer", num_layers=2, n_heads=2), (12, 3), 2)
    assert isinstance(model, TinyTransformer)
    maps = model.attention_maps(torch.randn(BATCH, 12, 3))
    assert len(maps) == 2
    for attention in maps:
        assert attention.shape == (BATCH, 12, 12)
        # every row of an attention map is a probability distribution
        assert torch.allclose(attention.sum(dim=-1), torch.ones(BATCH, 12), atol=1e-4)


def test_attention_maps_restore_the_training_mode_and_capture_flag():
    model = build_model(spec_for("transformer"), (12, 3), 2)
    model.train()
    model.attention_maps(torch.randn(2, 12, 3))
    assert model.training is True
    assert all(block.capture is False for block in model.blocks)


def test_same_seed_gives_same_weights():
    torch.manual_seed(7)
    first = build_model(spec_for("ann"), (10,), 2)
    torch.manual_seed(7)
    second = build_model(spec_for("ann"), (10,), 2)
    for a, b in zip(first.parameters(), second.parameters()):
        assert torch.equal(a, b)


def test_too_big_network_is_refused():
    with pytest.raises(BadRequestError, match="parameters"):
        build_model(spec_for("ann", hidden_sizes=[256, 256, 256, 256]), (256,), 2, max_params=1000)


@pytest.mark.parametrize(
    "arch, shape",
    [
        ("ann", (10, 2)),
        ("ann", (0,)),
        ("ann", (257,)),
        ("cnn", (8, 8)),
        ("cnn", (5, 8, 8)),
        ("cnn", (1, 65, 8)),
        ("rnn", (12,)),
        ("lstm", (129, 3)),
        ("transformer", (12, 257)),
        ("ann", "10"),
        ("ann", (True,)),
        ("ann", (2.5,)),
    ],
)
def test_wrong_input_shape_is_refused(arch, shape):
    with pytest.raises(BadRequestError):
        build_model(spec_for(arch), shape, 2)


@pytest.mark.parametrize(
    "task, output_dim",
    [("classification", 1), ("classification", 21), ("regression", 2), ("classification", True)],
)
def test_wrong_output_size_is_refused(task, output_dim):
    with pytest.raises(BadRequestError):
        build_model(spec_for("ann", task=task), (10,), output_dim)


def test_summary_is_json_safe_and_correct():
    import json

    spec = spec_for("ann")
    model = build_model(spec, (10,), 2)
    summary = model_summary(model, spec, (10,))
    json.dumps(summary)
    assert summary["arch"] == "ann"
    assert summary["input_shape"] == [10]
    assert summary["parameters"] == count_parameters(model)
    assert summary["structure"] == ["net: Sequential"]