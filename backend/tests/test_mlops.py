import json
from pathlib import Path

import pytest

from src.mlops.tracking import (
    already_logged,
    load_report,
    log_reports,
    open_store,
    report_kind,
    split_report,
)

REPORT = {
    "created": "2026-11-15T10:28:24",
    "chat_model": "llama3.2:3b",
    "embed_model": "nomic-embed-text",
    "top_k": 4,
    "suite": "small",
    "document": "doc.txt",
    "summary": {"total": 10, "answer_accuracy": 1.0, "refusal_rate": 1.0, "note": "text", "flag": True},
    "results": [],
}


def _write(folder: Path, name: str, data) -> Path:
    path = folder / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_report_kind():
    assert report_kind(Path("rag_eval_small_1.json")) == "rag"
    assert report_kind(Path("agent_eval_1.json")) == "agent"
    assert report_kind(Path("other.json")) is None


def test_split_report_params_and_numeric_metrics_only():
    params, metrics = split_report(REPORT, "rag")
    assert params["kind"] == "rag"
    assert params["chat_model"] == "llama3.2:3b"
    assert params["top_k"] == "4"
    assert "max_steps" not in params
    assert metrics == {"total": 10.0, "answer_accuracy": 1.0, "refusal_rate": 1.0}


def test_load_report_rejects_a_file_without_summary(tmp_path):
    path = _write(tmp_path, "rag_eval_x.json", {"no": "summary"})
    with pytest.raises(ValueError):
        load_report(path)


def test_log_reports_logs_once_then_skips(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    name = _write(reports, "rag_eval_small_1.json", REPORT).name
    store = tmp_path / "mlruns"

    first = log_reports(reports, store)
    assert first["logged"] == [name] and first["failed"] == []

    second = log_reports(reports, store)
    assert second["logged"] == [] and second["skipped"] == [name]

    client, experiment_id = open_store(store)
    assert already_logged(client, experiment_id, name)
    runs = client.search_runs([experiment_id])
    assert len(runs) == 1
    assert runs[0].data.metrics["answer_accuracy"] == 1.0
    assert runs[0].data.params["chat_model"] == "llama3.2:3b"


def test_bad_files_are_reported_not_raised(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    _write(reports, "rag_eval_bad.json", {"no": "summary"})
    _write(reports, "notes.json", {})
    result = log_reports(reports, tmp_path / "mlruns")
    assert result["logged"] == []
    assert len(result["failed"]) == 2


def test_missing_or_empty_report_folder(tmp_path):
    assert log_reports(tmp_path / "nope", tmp_path / "m")["logged"] == []
    (tmp_path / "empty").mkdir()
    assert log_reports(tmp_path / "empty", tmp_path / "m")["logged"] == []