"""Phase 24E: the export store (files, limits, isolation). The torch and ONNX steps are faked here;
tests/test_dl_export.py runs the real ones."""
import json
from types import SimpleNamespace

import pytest

from src.core.exceptions import ConflictError, NotFoundError
from src.dl_studio import export as export_module
from src.dl_studio.export import ExportError, ExportStore

JOB = "a" * 32
JOB2 = "b" * 32
JOB3 = "c" * 32


class FakeModel:
    def eval(self):
        return self


def outcome():
    result = {
        "spec": {"arch": "ann", "task": "classification", "dropout": 0.0, "hidden_sizes": [8], "activation": "relu"},
        "config": {"dataset": "tabular_classification", "epochs": 2, "batch_size": 32, "learning_rate": 0.01, "optimizer": "adam", "seed": 1},
        "dataset": {"name": "tabular_classification", "task": "classification", "input_shape": [10], "output_dim": 3, "class_names": ["a", "b", "c"], "n_train": 480, "n_val": 120},
        "model": {"parameters": 123},
        "metrics": {"accuracy": 0.9},
    }
    return SimpleNamespace(model=FakeModel(), dataset=SimpleNamespace(x_val=list(range(20))), result=result)


@pytest.fixture
def fakes(monkeypatch):
    state = SimpleNamespace(calls=[], onnx_error=None, passed=True, weights_error=None)

    def weights(model, path):
        if state.weights_error:
            raise state.weights_error
        path.write_bytes(b"w" * 10)
        return 10

    def onnx(model, example, path):
        state.calls.append(("onnx", list(example)))
        if state.onnx_error:
            raise state.onnx_error
        path.write_bytes(b"onnx-bytes")
        return {"exporter": "torchscript", "torch": "x"}

    def verify(model, path, rows):
        state.calls.append(("verify", list(rows)))
        return {"passed": state.passed, "max_abs_diff": 1e-7, "tolerance": 1e-4, "rows": len(rows), "opset": 17, "runtime": "1.0"}

    monkeypatch.setattr(export_module, "export_weights", weights)
    monkeypatch.setattr(export_module, "export_onnx", onnx)
    monkeypatch.setattr(export_module, "verify_onnx", verify)
    return state


@pytest.fixture
def store(tmp_path):
    return ExportStore(tmp_path / "exports")


def test_export_writes_three_files_and_describes_them(store, fakes, tmp_path):
    info = store.export(1, JOB, outcome())
    folder = tmp_path / "exports" / "1" / JOB
    assert sorted(p.name for p in folder.iterdir()) == ["meta.json", "model.onnx", "model.pt"]
    assert info["job_id"] == JOB and info["parameters"] == 123 and info["output_dim"] == 3
    assert info["class_names"] == ["a", "b", "c"] and info["input_shape"] == [10]
    assert info["metrics"]["accuracy"] == 0.9 and info["spec"]["arch"] == "ann"
    assert info["onnx"]["available"] is True and info["onnx"]["exporter"] == "torchscript"
    assert info["onnx"]["verification"]["passed"] is True
    assert info["files"] == {"weights": 10, "onnx": 10, "meta": (folder / "meta.json").stat().st_size}
    assert info["files"]["onnx"] == len(b"onnx-bytes")
    assert store.info(1, JOB) == info


def test_the_example_and_the_check_use_different_numbers_of_rows(store, fakes):
    store.export(1, JOB, outcome())
    example = dict((name, rows) for name, rows in fakes.calls)
    assert len(example["onnx"]) == export_module.EXAMPLE_ROWS
    assert len(example["verify"]) == export_module.VERIFY_ROWS
    assert export_module.EXAMPLE_ROWS != export_module.VERIFY_ROWS  # proves the batch axis is dynamic


def test_meta_has_no_file_paths(store, fakes, tmp_path):
    store.export(1, JOB, outcome())
    text = (tmp_path / "exports" / "1" / JOB / "meta.json").read_text(encoding="utf-8")
    json.loads(text)
    assert str(tmp_path) not in text and "\\\\" not in text and "/exports/" not in text


def test_file_returns_path_media_type_and_a_download_name(store, fakes):
    store.export(1, JOB, outcome())
    path, media, name = store.file(1, JOB, "onnx")
    assert path.read_bytes() == b"onnx-bytes" and media == "application/octet-stream"
    assert name == "omnigen-aaaaaaaa-model.onnx"
    assert store.file(1, JOB, "meta")[1] == "application/json"
    assert store.file(1, JOB, "weights")[0].name == "model.pt"
    for bad in ("zip", "", "../meta", "ONNX"):
        with pytest.raises(NotFoundError):
            store.file(1, JOB, bad)


def test_other_users_see_nothing(store, fakes):
    store.export(1, JOB, outcome())
    with pytest.raises(NotFoundError):
        store.info(2, JOB)
    with pytest.raises(NotFoundError):
        store.file(2, JOB, "onnx")
    with pytest.raises(NotFoundError):
        store.delete(2, JOB)
    assert store.info(1, JOB)["job_id"] == JOB


@pytest.mark.parametrize("bad", ["", "abc", "../x", "A" * 32, "g" * 32, "a" * 31, "a" * 33, None, 5, "a" * 32 + "/.."])
def test_bad_job_ids_look_like_missing_exports(store, fakes, bad):
    with pytest.raises(NotFoundError):
        store.info(1, bad)
    with pytest.raises(NotFoundError):
        store.file(1, bad, "meta")
    with pytest.raises(NotFoundError):
        store.delete(1, bad)
    with pytest.raises(NotFoundError):
        store.export(1, bad, outcome())


def test_unknown_but_well_formed_id_is_not_found(store, fakes):
    with pytest.raises(NotFoundError):
        store.info(1, JOB)


def test_limit_per_user_and_replacing_is_allowed_at_the_limit(store, fakes, monkeypatch):
    monkeypatch.setattr(export_module, "MAX_EXPORTS_PER_USER", 2)
    store.export(1, JOB, outcome())
    store.export(1, JOB2, outcome())
    with pytest.raises(ConflictError, match="Delete one"):
        store.export(1, JOB3, outcome())
    store.export(1, JOB, outcome())  # same job again: replaces, not a third export
    store.export(2, JOB3, outcome())  # another user has their own room
    store.delete(1, JOB2)
    store.export(1, JOB3, outcome())


def test_exporting_again_replaces_the_files(store, fakes, tmp_path):
    first = store.export(1, JOB, outcome())
    second = store.export(1, JOB, outcome())
    assert second["created_at"] >= first["created_at"]
    names = sorted(p.name for p in (tmp_path / "exports" / "1").iterdir())
    assert names == [JOB]  # no .tmp folder left behind


def test_onnx_failure_keeps_weights_and_meta_and_says_why(store, fakes, tmp_path):
    fakes.onnx_error = ExportError("ONNX export failed (RuntimeError)")
    info = store.export(1, JOB, outcome())
    assert info["onnx"] == {"available": False, "error": "ONNX export failed (RuntimeError)"}
    assert info["files"]["weights"] == 10 and info["files"]["onnx"] is None
    with pytest.raises(NotFoundError):
        store.file(1, JOB, "onnx")
    assert not (tmp_path / "exports" / "1" / JOB / "model.onnx").exists()


def test_a_failed_check_is_reported_not_hidden(store, fakes):
    fakes.passed = False
    info = store.export(1, JOB, outcome())
    assert info["onnx"]["available"] is True and info["onnx"]["verification"]["passed"] is False


def test_a_crash_leaves_nothing_behind(store, fakes, tmp_path):
    fakes.weights_error = RuntimeError("disk full")
    with pytest.raises(RuntimeError):
        store.export(1, JOB, outcome())
    user_dir = tmp_path / "exports" / "1"
    assert not user_dir.exists() or list(user_dir.iterdir()) == []
    with pytest.raises(NotFoundError):
        store.info(1, JOB)


def test_a_crash_while_replacing_keeps_the_old_export(store, fakes):
    store.export(1, JOB, outcome())
    fakes.weights_error = RuntimeError("disk full")
    with pytest.raises(RuntimeError):
        store.export(1, JOB, outcome())
    assert store.info(1, JOB)["files"]["weights"] == 10  # the old export is intact


def test_a_leftover_temp_folder_is_cleaned_and_not_counted(store, fakes, tmp_path, monkeypatch):
    monkeypatch.setattr(export_module, "MAX_EXPORTS_PER_USER", 1)
    stale = tmp_path / "exports" / "1" / (JOB + ".tmp")
    stale.mkdir(parents=True)
    (stale / "junk").write_text("x")
    store.export(1, JOB, outcome())
    assert not stale.exists()
    assert store.info(1, JOB)["job_id"] == JOB


def test_delete_removes_the_files(store, fakes, tmp_path):
    store.export(1, JOB, outcome())
    store.delete(1, JOB)
    assert not (tmp_path / "exports" / "1" / JOB).exists()
    with pytest.raises(NotFoundError):
        store.info(1, JOB)
    with pytest.raises(NotFoundError):
        store.delete(1, JOB)


def test_shared_store_uses_the_data_dir_setting(monkeypatch):
    from pathlib import Path

    from src.core.config import get_settings

    monkeypatch.setattr(export_module, "_store", None)
    shared = export_module.get_export_store()
    assert shared is export_module.get_export_store()
    assert shared.root == Path(get_settings().dl_data_dir) / "exports"
    monkeypatch.setattr(export_module, "_store", None)