"""Phase 24E: REAL weights and ONNX export, checked with onnxruntime. Needs torch, onnx, onnxruntime."""
import json

import numpy as np
import onnxruntime as ort
import pytest
import torch

from src.core.exceptions import BadRequestError
from src.dl_studio import export as export_module
from src.dl_studio.datasets import load_dataset
from src.dl_studio.export import (
    ONNX_TOLERANCE,
    ExportError,
    ExportStore,
    export_onnx,
    export_weights,
    load_exported_model,
    load_weights,
    verify_onnx,
)
from src.dl_studio.models import build_model, count_parameters
from src.dl_studio.specs import ModelSpec
from src.dl_studio.trainer import TrainConfig, TrainLimits, TrainOutcome, train_model

JOB = "d" * 32
CASES = [
    ("ann", "tabular_classification", "classification"),
    ("cnn", "digits", "classification"),
    ("rnn", "waves", "classification"),
    ("lstm", "waves", "classification"),
    ("transformer", "waves", "classification"),
    ("lstm", "sine_next", "regression"),
]
IDS = [f"{arch}-{dataset}" for arch, dataset, _task in CASES]


def make_outcome(arch: str, dataset: str, task: str, seed: int = 0) -> TrainOutcome:
    torch.manual_seed(seed)
    data = load_dataset(dataset, arch, 42)
    spec = ModelSpec.from_dict({"arch": arch, "task": task})
    model = build_model(spec, data.input_shape, data.output_dim)
    model.eval()
    result = {
        "spec": spec.to_dict(),
        "config": {"dataset": dataset},
        "dataset": data.info(),
        "model": {"parameters": count_parameters(model)},
        "metrics": {},
    }
    return TrainOutcome(result=result, model=model, dataset=data)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """Every case is exported ONCE (the ONNX export takes a moment) and shared by the tests."""
    store = ExportStore(tmp_path_factory.mktemp("exports"))
    done = {}
    for arch, dataset, task in CASES:
        outcome = make_outcome(arch, dataset, task)
        done[(arch, dataset)] = (outcome, store.export(1, JOB[:-1] + str(len(done)), outcome))
    return store, done


# ----------------------------------------------------------------- weights
def test_weights_round_trip(tmp_path):
    outcome = make_outcome("ann", "tabular_classification", "classification")
    size = export_weights(outcome.model, tmp_path / "w.pt")
    assert size == (tmp_path / "w.pt").stat().st_size > 0
    loaded = load_weights(tmp_path / "w.pt")
    assert set(loaded) == set(outcome.model.state_dict())
    for key, tensor in outcome.model.state_dict().items():
        assert torch.equal(loaded[key], tensor)


class Evil:
    pass


def test_loading_weights_refuses_anything_but_tensors(tmp_path):
    torch.save({"x": Evil()}, tmp_path / "bad.pt")
    with pytest.raises(Exception):
        load_weights(tmp_path / "bad.pt")


# -------------------------------------------------------------------- onnx
@pytest.mark.parametrize("arch,dataset,task", CASES, ids=IDS)
def test_onnx_matches_pytorch(exported, arch, dataset, task):
    _store, done = exported
    _outcome, info = done[(arch, dataset)]
    onnx = info["onnx"]
    assert onnx["available"] is True, onnx
    check = onnx["verification"]
    assert check["passed"] is True and check["max_abs_diff"] <= ONNX_TOLERANCE
    assert check["rows"] == export_module.VERIFY_ROWS and check["opset"] is not None
    assert onnx["exporter"] in ("torchscript", "default")
    if task == "classification":
        assert check["same_predictions"] >= 0.99
    else:
        assert "same_predictions" not in check
    assert info["files"]["onnx"] > 0 and info["files"]["weights"] > 0


@pytest.mark.parametrize("arch,dataset,task", CASES, ids=IDS)
def test_onnx_batch_size_is_dynamic(exported, arch, dataset, task):
    """The file was traced with 2 rows, and must still work with 1, 3 and 17 rows."""
    store, done = exported
    outcome, info = done[(arch, dataset)]
    path, _media, _name = store.file(1, info["job_id"], "onnx")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    for rows in (1, 3, 17):
        x = outcome.dataset.x_val[:rows]
        with torch.no_grad():
            expected = outcome.model(x).numpy()
        got = session.run(None, {name: x.numpy()})[0]
        assert got.shape == expected.shape
        assert np.max(np.abs(got - expected)) <= ONNX_TOLERANCE


def test_a_wrong_onnx_file_is_caught(exported):
    """The check must be able to FAIL: another network's weights must not pass."""
    store, done = exported
    outcome, info = done[("ann", "tabular_classification")]
    other = make_outcome("ann", "tabular_classification", "classification", seed=99)
    path, _media, _name = store.file(1, info["job_id"], "onnx")
    check = verify_onnx(other.model, path, outcome.dataset.x_val[:8])
    assert check["passed"] is False and check["max_abs_diff"] > ONNX_TOLERANCE


def test_a_corrupt_onnx_file_is_refused(tmp_path):
    outcome = make_outcome("ann", "tabular_classification", "classification")
    (tmp_path / "bad.onnx").write_bytes(b"this is not an onnx file")
    with pytest.raises(ExportError, match="not valid"):
        verify_onnx(outcome.model, tmp_path / "bad.onnx", outcome.dataset.x_val[:4])


def test_export_failure_is_reported_without_internals(tmp_path, monkeypatch):
    outcome = make_outcome("ann", "tabular_classification", "classification")
    calls = []

    def broken(*_args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("secret D:\\internal\\path")

    monkeypatch.setattr(torch.onnx, "export", broken)
    with pytest.raises(ExportError) as caught:
        export_onnx(outcome.model, outcome.dataset.x_val[:2], tmp_path / "m.onnx")
    assert str(caught.value) == "ONNX export failed (RuntimeError)" and "secret" not in str(caught.value)
    assert len(calls) == 3  # classic exporter, default exporter with opset, plain default
    assert not (tmp_path / "m.onnx").exists()


def test_export_uses_the_next_exporter_when_the_first_fails(tmp_path, monkeypatch):
    outcome = make_outcome("ann", "tabular_classification", "classification")
    calls = []

    def flaky(_model, _args, path, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise TypeError("unexpected keyword argument 'dynamo'")
        open(path, "wb").write(b"fake-onnx")

    monkeypatch.setattr(torch.onnx, "export", flaky)
    made = export_onnx(outcome.model, outcome.dataset.x_val[:2], tmp_path / "m.onnx")
    assert made["exporter"] == "default" and len(calls) == 2
    assert calls[0]["dynamo"] is False and "dynamo" not in calls[1]
    assert calls[0]["dynamic_axes"] == {"input": {0: "batch"}, "output": {0: "batch"}}


def test_the_attention_fast_path_is_restored_after_an_export(tmp_path):
    backend = getattr(torch.backends, "mha", None)
    if backend is None or not hasattr(backend, "get_fastpath_enabled"):
        pytest.skip("this torch has no switch for the attention fast path")
    before = backend.get_fastpath_enabled()
    outcome = make_outcome("transformer", "waves", "classification")
    export_onnx(outcome.model, outcome.dataset.x_val[:2], tmp_path / "t.onnx")
    assert backend.get_fastpath_enabled() == before


# ------------------------------------------------------------------- store
def test_an_exported_model_can_be_rebuilt_and_predicts_the_same(exported):
    store, done = exported
    outcome, info = done[("cnn", "digits")]
    model, meta = load_exported_model(store, 1, info["job_id"], 500_000)
    x = outcome.dataset.x_val[:16]
    with torch.no_grad():
        assert torch.allclose(model(x), outcome.model(x), atol=1e-6)
    assert meta["spec"]["arch"] == "cnn" and meta["input_shape"] == [1, 8, 8] and meta["output_dim"] == 10


def test_meta_file_is_valid_json_without_paths(exported, tmp_path_factory):
    store, done = exported
    _outcome, info = done[("lstm", "waves")]
    path, _media, _name = store.file(1, info["job_id"], "meta")
    text = path.read_text(encoding="utf-8")
    meta = json.loads(text)
    assert meta["class_names"] == ["sine", "square", "sawtooth"] and meta["onnx"]["available"] is True
    assert str(store.root) not in text


def test_a_really_trained_model_is_exported_with_its_scores(tmp_path):
    """The whole path: train for real, then export the real result."""
    spec = ModelSpec.from_dict({"arch": "ann"})
    config = TrainConfig.from_dict({"dataset": "tabular_classification", "epochs": 2}, TrainLimits(threads=2))
    outcome = train_model(spec, config, limits=TrainLimits(threads=2))
    store = ExportStore(tmp_path / "exports")
    info = store.export(7, "e" * 32, outcome)
    assert info["metrics"]["accuracy"] == outcome.result["metrics"]["accuracy"]
    assert info["parameters"] == outcome.result["model"]["parameters"]
    assert info["config"]["epochs"] == 2 and info["onnx"]["verification"]["passed"] is True
    model, _meta = load_exported_model(store, 7, "e" * 32, 500_000)
    with torch.no_grad():
        assert torch.allclose(model(outcome.dataset.x_val), outcome.model(outcome.dataset.x_val), atol=1e-6)


def test_rebuilding_respects_the_parameter_limit(exported):
    store, done = exported
    _outcome, info = done[("ann", "tabular_classification")]
    with pytest.raises(BadRequestError, match="parameters"):
        load_exported_model(store, 1, info["job_id"], 10)