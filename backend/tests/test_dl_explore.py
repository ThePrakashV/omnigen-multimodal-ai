"""Phase 24E: attention maps of a transformer (real torch, tiny, no training needed)."""
import json

import pytest
import torch

from src.core.exceptions import BadRequestError
from src.dl_studio.datasets import load_dataset
from src.dl_studio.explore import MAX_SAMPLES, attention_report
from src.dl_studio.models import build_model
from src.dl_studio.specs import ModelSpec
from src.dl_studio.trainer import TrainOutcome


def outcome(arch: str = "transformer", dataset: str = "waves", task: str = "classification", **extra) -> TrainOutcome:
    torch.manual_seed(0)
    data = load_dataset(dataset, arch, 42)
    spec = ModelSpec.from_dict({"arch": arch, "task": task, **extra})
    model = build_model(spec, data.input_shape, data.output_dim)
    return TrainOutcome(result={}, model=model, dataset=data)


def test_report_shapes_for_a_classifier():
    out = outcome(num_layers=2, n_heads=2)
    report = attention_report(out, samples=3)
    json.dumps(report)
    assert report["blocks"] == 2 and report["sequence_length"] == 24 and report["heads"] == "averaged"
    assert report["task"] == "classification" and len(report["samples"]) == 3
    assert len(report["attention"]) == 2 and len(report["attention"][0]) == 3
    for block in report["attention"]:
        for table in block:
            assert len(table) == 24 and all(len(row) == 24 for row in table)
            for row in table:  # every row is a probability distribution (rounded to 4 decimals)
                assert abs(sum(row) - 1.0) < 0.01 and min(row) >= 0.0


def test_samples_describe_the_input_and_the_answer():
    out = outcome()
    report = attention_report(out, samples=2)
    names = out.dataset.class_names
    for sample in report["samples"]:
        assert len(sample["values"]) == 24 and len(sample["values"][0]) == 1
        assert sample["target"] in names and sample["prediction"] in names
    assert report["samples"][0]["target"] == names[int(out.dataset.y_val[0])]


def test_report_for_a_regression_transformer():
    out = outcome(dataset="sine_next", task="regression")
    report = attention_report(out, samples=1)
    assert report["task"] == "regression" and report["sequence_length"] == 20
    assert isinstance(report["samples"][0]["target"], float)
    assert isinstance(report["samples"][0]["prediction"], float)


def test_other_networks_have_no_attention_maps():
    for arch, dataset in (("ann", "tabular_classification"), ("lstm", "waves"), ("cnn", "digits")):
        with pytest.raises(BadRequestError, match="transformer"):
            attention_report(outcome(arch, dataset), 2)


@pytest.mark.parametrize("samples", [0, MAX_SAMPLES + 1, -1, True, 2.5, "2", None])
def test_sample_count_is_checked(samples):
    with pytest.raises(BadRequestError):
        attention_report(outcome(), samples)


def test_the_network_is_left_as_it_was():
    out = outcome()
    out.model.train()
    attention_report(out, 2)
    assert out.model.training is True
    assert all(block.capture is False for block in out.model.blocks)
    out.model.eval()
    attention_report(out, 2)
    assert out.model.training is False


def test_the_most_samples_are_allowed():
    report = attention_report(outcome(), MAX_SAMPLES)
    assert len(report["samples"]) == MAX_SAMPLES