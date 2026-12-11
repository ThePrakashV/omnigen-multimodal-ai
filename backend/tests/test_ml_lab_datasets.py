"""Phase 23A: dataset store (real temp folder, no model, no network)."""
import json
import time

import pytest

from src.core.config import Settings
from src.core.exceptions import BadRequestError, ConflictError, NotFoundError
from src.ml_lab.datasets import DatasetStore
from src.ml_lab.validation import Limits

LIMITS = Limits(max_bytes=1024 * 1024, max_rows=100, max_columns=5)
GOOD = (b"age,city\n" + b"21,Chennai\n35,Madurai\n" * 20)


@pytest.fixture
def store(tmp_path):
    return DatasetStore(tmp_path / "ml", LIMITS, max_per_user=3)


def test_save_and_get(store):
    meta = store.save(1, "people.csv", GOOD)
    assert len(meta["id"]) == 32
    assert meta["name"] == "people.csv"
    assert meta["size_bytes"] == len(GOOD)
    assert meta["profile"]["rows"] == 40
    assert store.get(1, meta["id"]) == meta


def test_saved_file_is_inside_user_folder(store, tmp_path):
    meta = store.save(7, "people.csv", GOOD)
    folder = tmp_path / "ml" / "7"
    assert (folder / f"{meta['id']}.csv").read_bytes() == GOOD
    assert (folder / f"{meta['id']}.json").is_file()
    assert [p.name for p in folder.glob("*.tmp")] == []


def test_metadata_does_not_leak_server_paths(store):
    meta = store.save(1, "..\\..\\evil\\people.csv", GOOD)
    text = json.dumps(meta)
    assert meta["name"] == "people.csv"
    assert "evil" not in text
    assert "ml" + "\\" not in text


def test_list_is_newest_first(store):
    first = store.save(1, "a.csv", GOOD)
    time.sleep(0.01)
    second = store.save(1, "b.csv", GOOD)
    assert [m["id"] for m in store.list_for_user(1)] == [second["id"], first["id"]]


def test_list_for_unknown_user_is_empty(store):
    assert store.list_for_user(999) == []


def test_other_user_gets_the_same_404(store):
    meta = store.save(1, "people.csv", GOOD)
    with pytest.raises(NotFoundError):
        store.get(2, meta["id"])
    with pytest.raises(NotFoundError):
        store.load_frame(2, meta["id"])
    with pytest.raises(NotFoundError):
        store.delete(2, meta["id"])
    assert store.list_for_user(2) == []
    assert store.get(1, meta["id"])["id"] == meta["id"]  # still there for the owner


@pytest.mark.parametrize("bad", ["../x", "..\\x", "abc", "", "G" * 32, "a" * 31, "a" * 33, "../" + "a" * 29])
def test_bad_ids_are_404(store, bad):
    with pytest.raises(NotFoundError):
        store.get(1, bad)
    with pytest.raises(NotFoundError):
        store.delete(1, bad)


def test_load_frame_returns_dataframe(store):
    meta = store.save(1, "people.csv", GOOD)
    loaded_meta, frame = store.load_frame(1, meta["id"])
    assert loaded_meta["id"] == meta["id"]
    assert frame.shape == (40, 2)
    assert list(frame.columns) == ["age", "city"]


def test_delete_removes_both_files(store, tmp_path):
    meta = store.save(1, "people.csv", GOOD)
    store.delete(1, meta["id"])
    assert list((tmp_path / "ml" / "1").iterdir()) == []
    with pytest.raises(NotFoundError):
        store.get(1, meta["id"])
    with pytest.raises(NotFoundError):
        store.delete(1, meta["id"])


def test_limit_per_user(store):
    for i in range(3):
        store.save(1, f"d{i}.csv", GOOD)
    with pytest.raises(ConflictError):
        store.save(1, "d4.csv", GOOD)
    store.save(2, "other.csv", GOOD)  # another user is not affected


def test_slot_is_free_again_after_delete(store):
    metas = [store.save(1, f"d{i}.csv", GOOD) for i in range(3)]
    store.delete(1, metas[0]["id"])
    store.save(1, "new.csv", GOOD)


def test_wrong_extension_writes_nothing(store, tmp_path):
    with pytest.raises(BadRequestError, match="Only .csv"):
        store.save(1, "people.xlsx", GOOD)
    assert not (tmp_path / "ml" / "1").exists() or list((tmp_path / "ml" / "1").iterdir()) == []


def test_invalid_content_writes_nothing(store, tmp_path):
    for bad in (b"", b"a,b\n", b"a,b\n1,2,3\n"):
        with pytest.raises(BadRequestError):
            store.save(1, "bad.csv", bad)
    folder = tmp_path / "ml" / "1"
    assert not folder.exists() or list(folder.iterdir()) == []


def test_broken_metadata_is_skipped_in_list_and_404_on_get(store, tmp_path):
    good = store.save(1, "good.csv", GOOD)
    broken = store.save(1, "broken.csv", GOOD)
    (tmp_path / "ml" / "1" / f"{broken['id']}.json").write_text("{not json", encoding="utf-8")
    assert [m["id"] for m in store.list_for_user(1)] == [good["id"]]
    with pytest.raises(NotFoundError):
        store.get(1, broken["id"])


def test_missing_csv_file_is_404_on_load(store, tmp_path):
    meta = store.save(1, "people.csv", GOOD)
    (tmp_path / "ml" / "1" / f"{meta['id']}.csv").unlink()
    with pytest.raises(NotFoundError):
        store.load_frame(1, meta["id"])


def test_ml_settings_defaults():
    settings = Settings(database_url="x", secret_key="k" * 32, _env_file=None)
    assert settings.ml_data_dir == "data/ml"
    assert settings.ml_max_upload_bytes == 5 * 1024 * 1024
    assert settings.ml_max_rows == 10_000
    assert settings.ml_max_columns == 50
    assert settings.ml_max_datasets_per_user == 20