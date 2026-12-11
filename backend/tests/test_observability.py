import json
import re
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.monitoring import metrics, tracing

DASHBOARD = (
    Path(__file__).resolve().parents[1]
    / "observability"
    / "grafana"
    / "dashboards"
    / "omnigen.json"
)

# A labeled metric has no samples until its first request, so the names a dashboard can
# query are built from the metric family plus the suffixes Prometheus adds to its type.
SUFFIXES = {
    "counter": ("_total", "_created"),
    "histogram": ("_bucket", "_count", "_sum", "_created"),
}


def _known_metric_names() -> set[str]:
    names: set[str] = set()
    for family in metrics.REGISTRY.collect():
        names.add(family.name)
        for sample in family.samples:
            names.add(sample.name)
        for suffix in SUFFIXES.get(family.type, ()):
            names.add(family.name + suffix)
    return names


def _settings(enabled: bool, trace_file) -> SimpleNamespace:
    return SimpleNamespace(
        otel_enabled=enabled, otel_trace_file=str(trace_file), app_version="0.1.0"
    )


def test_tracing_is_off_by_default_setting():
    assert tracing.setup_tracing(FastAPI(), _settings(False, "unused.jsonl")) is None


def test_tracing_writes_spans_and_skips_metrics(tmp_path):
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    trace_file = tmp_path / "logs" / "traces.jsonl"
    app = FastAPI()

    @app.get("/ping")
    def ping():
        return {"ok": True}

    @app.get("/metrics")
    def metrics_route():
        return {"ok": True}

    provider = tracing.setup_tracing(app, _settings(True, trace_file))
    assert provider is not None
    try:
        with TestClient(app) as client:
            assert client.get("/ping").status_code == 200
            assert client.get("/metrics").status_code == 200
        provider.force_flush()
        text = trace_file.read_text(encoding="utf-8")
    finally:
        FastAPIInstrumentor.uninstrument_app(app)
        provider.shutdown()

    names = [json.loads(line)["name"] for line in text.splitlines() if line.strip()]
    assert any("/ping" in name for name in names)
    assert not any("/metrics" in name for name in names)
    assert "omnigen-backend" in text


def test_tracing_bad_path_does_not_crash(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a folder", encoding="utf-8")
    settings = _settings(True, blocker / "traces.jsonl")
    assert tracing.setup_tracing(FastAPI(), settings) is None


def test_dashboard_uses_only_real_metric_names():
    dashboard = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    expressions = [
        target["expr"] for panel in dashboard["panels"] for target in panel["targets"]
    ]
    assert expressions, "dashboard has no queries"

    known = _known_metric_names()
    used = {name for expr in expressions for name in re.findall(r"omnigen_[a-z_]+", expr)}
    assert used, "no omnigen metric is used"
    assert used <= known, f"unknown metrics in dashboard: {sorted(used - known)}"