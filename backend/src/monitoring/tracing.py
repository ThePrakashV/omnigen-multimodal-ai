"""OpenTelemetry tracing (Phase 16C). Off by default: set OTEL_ENABLED=true in .env.

Every HTTP request becomes a span, written as one JSON line to OTEL_TRACE_FILE (default
logs/traces.jsonl, git-ignored). No cloud, no collector. /metrics, /docs and the WebSocket
route are excluded (a long-lived chat socket would otherwise create thousands of spans).

Traces can contain URL query text (for example the UTCP demo tools), so treat the file as private.
"""

import logging
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from src.core.config import get_settings

logger = logging.getLogger("omnigen.monitoring")

SERVICE_NAME = "omnigen-backend"
EXCLUDED_URLS = "metrics,/docs,/openapi.json,/api/v1/ws"


def _json_lines_exporter(path: Path):
    """A span exporter that appends one JSON line per span. The file is opened per batch."""
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    class JsonLinesSpanExporter(SpanExporter):
        def __init__(self) -> None:
            self._lock = threading.Lock()

        def export(self, spans) -> SpanExportResult:
            try:
                lines = "".join(span.to_json(indent=None) + "\n" for span in spans)
                with self._lock, path.open("a", encoding="utf-8") as handle:
                    handle.write(lines)
                return SpanExportResult.SUCCESS
            except Exception:
                logger.debug("Could not write spans", exc_info=True)
                return SpanExportResult.FAILURE

        def shutdown(self) -> None:
            return None

        def force_flush(self, timeout_millis: int = 30000) -> bool:
            return True

    return JsonLinesSpanExporter()


def setup_tracing(app: FastAPI, settings: Any = None):
    """Returns the TracerProvider when tracing is on, otherwise None. Never raises."""
    settings = settings or get_settings()
    if not getattr(settings, "otel_enabled", False):
        return None
    try:
        # Imported here so a disabled tracing costs nothing at startup
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        path = Path(settings.otel_trace_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        provider = TracerProvider(
            resource=Resource.create(
                {"service.name": SERVICE_NAME, "service.version": settings.app_version}
            )
        )
        provider.add_span_processor(BatchSpanProcessor(_json_lines_exporter(path)))
        FastAPIInstrumentor.instrument_app(
            app, tracer_provider=provider, excluded_urls=EXCLUDED_URLS
        )
    except Exception:
        logger.exception("Tracing could not start; the app continues without it")
        return None
    logger.info("Tracing is on, spans go to %s", path)
    return provider