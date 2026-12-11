"""Phase 24F: local pretrained models. Real onnx and onnxruntime, tiny generated models, no downloads."""
import json
import threading

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from src.core.exceptions import BadRequestError, ConflictError, NotFoundError
from src.dl_studio import pretrained as pretrained_module
from src.dl_studio.pretrained import PICKLE_REASON, PretrainedRegistry


def save_linear(path, features: int = 3, outputs: int = 2) -> None:
    """y = relu(x @ W) with a dynamic batch size."""
    weights = numpy_helper.from_array(np.ones((features, outputs), dtype=np.float32), name="W")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "W"], ["h"]), helper.make_node("Relu", ["h"], ["y"])],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", features])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", outputs])],
        initializer=[weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    model.producer_name = "omnigen-tests"
    onnx.save(model, str(path))


def save_identity(path, elem_type, shape) -> None:
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "ident",
        [helper.make_tensor_value_info("x", elem_type, shape)],
        [helper.make_tensor_value_info("y", elem_type, shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))


@pytest.fixture
def folder(tmp_path):
    save_linear(tmp_path / "tiny.onnx")
    (tmp_path / "weights.pt").write_bytes(b"\x80\x04not really a pickle")
    (tmp_path / "notes.txt").write_text("hello")
    (tmp_path / ".hidden.onnx").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    save_linear(tmp_path / "sub" / "inner.onnx")
    return tmp_path


@pytest.fixture
def registry(folder):
    return PretrainedRegistry(folder, threads=2)


# ------------------------------------------------------------------ listing
def test_list_shows_onnx_and_pt_files_of_the_folder_only(registry):
    models = registry.list()
    assert [m["name"] for m in models] == ["tiny.onnx", "weights.pt"]
    assert models[0]["kind"] == "onnx" and models[0]["inspectable"] is True and models[0]["size_bytes"] > 0
    assert models[1]["kind"] == "pytorch_pickle" and models[1]["inspectable"] is False
    json.dumps(models)


def test_extension_case_does_not_matter(tmp_path):
    save_linear(tmp_path / "UPPER.ONNX")
    assert [m["name"] for m in PretrainedRegistry(tmp_path).list()] == ["UPPER.ONNX"]


def test_a_missing_folder_is_an_empty_list(tmp_path):
    assert PretrainedRegistry(tmp_path / "nope").list() == []


def test_a_big_model_is_listed_but_not_inspectable(folder, monkeypatch):
    monkeypatch.setattr(pretrained_module, "MAX_INSPECT_BYTES", 10)
    assert PretrainedRegistry(folder).list()[0]["inspectable"] is False


# ------------------------------------------------------------------ inspect
def test_inspect_describes_the_model(registry):
    info = registry.inspect("tiny.onnx")
    json.dumps(info)
    assert info["inspected"] is True and info["kind"] == "onnx" and info["opset"] == 17
    assert info["inputs"] == [{"name": "x", "type": "FLOAT", "shape": [None, 3]}]
    assert info["outputs"] == [{"name": "y", "type": "FLOAT", "shape": [None, 2]}]
    assert info["nodes"] == 2 and info["parameters"] == 6
    assert info["operators"] == {"MatMul": 1, "Relu": 1}
    assert info["producer"] == "omnigen-tests" and info["ir_version"] == 9


def test_weights_are_not_reported_as_inputs(tmp_path):
    """Old ONNX files list every weight in graph.input too."""
    weights = numpy_helper.from_array(np.ones((3, 2), dtype=np.float32), name="W")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "W"], ["y"])],
        "old",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3]), helper.make_tensor_value_info("W", TensorProto.FLOAT, [3, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        initializer=[weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(tmp_path / "old.onnx"))
    info = PretrainedRegistry(tmp_path).inspect("old.onnx")
    assert [i["name"] for i in info["inputs"]] == ["x"]


def test_a_pickle_file_is_never_opened(registry):
    info = registry.inspect("weights.pt")
    assert info["inspected"] is False and info["reason"] == PICKLE_REASON and info["kind"] == "pytorch_pickle"
    assert "pickle" in info["reason"] and "never opens" in info["reason"]


@pytest.mark.parametrize(
    "name",
    ["", "missing.onnx", "../tiny.onnx", "..\\tiny.onnx", "sub/inner.onnx", "sub\\inner.onnx", "tiny.onnx ", "TINY.onnx", "notes.txt", ".hidden.onnx", "/etc/passwd", None, 5],
)
def test_only_names_from_the_listing_are_accepted(registry, name):
    with pytest.raises(NotFoundError):
        registry.inspect(name)
    with pytest.raises(NotFoundError):
        registry.benchmark(name)


def test_a_corrupt_onnx_file_is_a_clean_400(tmp_path):
    (tmp_path / "bad.onnx").write_bytes(b"this is not onnx")
    with pytest.raises(BadRequestError, match="could not be read"):
        PretrainedRegistry(tmp_path).inspect("bad.onnx")
    with pytest.raises(BadRequestError, match="could not be read"):
        PretrainedRegistry(tmp_path).benchmark("bad.onnx")


def test_a_too_large_file_is_refused(registry, monkeypatch):
    monkeypatch.setattr(pretrained_module, "MAX_INSPECT_BYTES", 10)
    with pytest.raises(BadRequestError, match="too large"):
        registry.inspect("tiny.onnx")
    with pytest.raises(BadRequestError, match="too large"):
        registry.benchmark("tiny.onnx")


# ---------------------------------------------------------------- benchmark
def test_benchmark_measures_speed_ram_and_cpu(registry):
    result = registry.benchmark("tiny.onnx", runs=5)
    json.dumps(result)
    assert result["runs"] == 5 and result["name"] == "tiny.onnx"
    assert result["input_shapes"] == [[1, 3]] and result["output_shapes"] == [[1, 2]]  # dynamic batch -> 1
    assert 0 < result["min_ms"] <= result["median_ms"] <= result["p95_ms"] <= result["max_ms"]
    assert result["min_ms"] <= result["mean_ms"] <= result["max_ms"]
    assert result["per_second"] > 0 and result["load_and_warmup_ms"] > 0
    resources = result["resources"]
    assert resources["threads"] == 2 and resources["wall_seconds"] > 0
    if resources["available"]:
        assert resources["peak_rss_mb"] > 0
    assert "speed only" in result["note"]


@pytest.mark.parametrize("runs", [0, 51, -1, True, 2.5, "5", None])
def test_run_count_is_checked(registry, runs):
    with pytest.raises(BadRequestError):
        registry.benchmark("tiny.onnx", runs)


def test_benchmark_of_a_pickle_is_refused(registry):
    with pytest.raises(BadRequestError, match="never opens"):
        registry.benchmark("weights.pt")


def test_only_one_benchmark_runs_at_a_time(registry):
    registry._bench_lock.acquire()
    try:
        with pytest.raises(ConflictError, match="Another benchmark"):
            registry.benchmark("tiny.onnx", runs=1)
    finally:
        registry._bench_lock.release()
    assert registry.benchmark("tiny.onnx", runs=1)["runs"] == 1  # and the lock is free again


def test_a_huge_input_is_refused_before_any_memory_is_used(tmp_path):
    save_identity(tmp_path / "huge.onnx", TensorProto.FLOAT, [1, 100000, 1000])
    with pytest.raises(BadRequestError, match="too large"):
        PretrainedRegistry(tmp_path).benchmark("huge.onnx")


def test_integer_inputs_get_integer_zeros(tmp_path):
    save_identity(tmp_path / "ids.onnx", TensorProto.INT64, ["batch", 4])
    result = PretrainedRegistry(tmp_path).benchmark("ids.onnx", runs=2)
    assert result["input_shapes"] == [[1, 4]] and result["output_shapes"] == [[1, 4]]


def test_a_string_input_cannot_be_benchmarked(tmp_path):
    save_identity(tmp_path / "text.onnx", TensorProto.STRING, [1])
    with pytest.raises(BadRequestError, match="cannot create"):
        PretrainedRegistry(tmp_path).benchmark("text.onnx")


def test_a_model_that_onnxruntime_cannot_run_is_a_clean_400(tmp_path):
    graph = helper.make_graph(
        [helper.make_node("NoSuchOperatorXyz", ["x"], ["y"], domain="unknown.domain")],
        "weird",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("unknown.domain", 1)])
    model.ir_version = 9
    onnx.save(model, str(tmp_path / "weird.onnx"))
    registry = PretrainedRegistry(tmp_path)
    with pytest.raises(BadRequestError, match="could not run"):
        registry.benchmark("weird.onnx", runs=1)
    assert registry._bench_lock.acquire(blocking=False)  # the lock was released
    registry._bench_lock.release()


def test_threads_are_at_least_one():
    assert PretrainedRegistry(".", threads=0)._threads == 1


def test_shared_registry_uses_the_settings(monkeypatch):
    from pathlib import Path

    from src.core.config import get_settings

    monkeypatch.setattr(pretrained_module, "_registry", None)
    shared = pretrained_module.get_pretrained_registry()
    assert shared is pretrained_module.get_pretrained_registry()
    settings = get_settings()
    assert shared._folder == Path(settings.vision_model_path).parent
    assert shared._threads == settings.dl_torch_threads
    monkeypatch.setattr(pretrained_module, "_registry", None)