"""Prometheus metrics (Phase 16A).

Uses its own registry (not the global one), so tests and auto-reload never fail with
"Duplicated timeseries". Labels stay bounded: the route label is the route TEMPLATE
("/api/v1/images/jobs/{job_id}"), never the raw URL, so ids, tokens and query text never
become metric labels.
"""

import logging
import time

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.core.config import get_settings
from src.realtime.manager import manager as ws_manager

logger = logging.getLogger("omnigen.monitoring")

REGISTRY = CollectorRegistry()
STARTED_AT = time.time()
UNMATCHED = "unmatched"
SKIP_PATHS = frozenset({"/metrics"})
JOB_STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")

# LLM and image requests can take minutes on a CPU laptop, so the buckets go up to 2 minutes
DURATION_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)

REQUESTS = Counter(
    "omnigen_http_requests",
    "HTTP requests handled",
    ["method", "route", "status"],
    registry=REGISTRY,
)
DURATION = Histogram(
    "omnigen_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "route"],
    buckets=DURATION_BUCKETS,
    registry=REGISTRY,
)
IN_PROGRESS = Gauge(
    "omnigen_http_requests_in_progress",
    "HTTP requests being handled right now",
    registry=REGISTRY,
)
WS_CONNECTIONS = Gauge(
    "omnigen_websocket_connections",
    "Open WebSocket connections",
    registry=REGISTRY,
)
IMAGE_JOBS = Gauge(
    "omnigen_image_jobs",
    "Image generation jobs kept in memory, by status",
    ["status"],
    registry=REGISTRY,
)
UPTIME = Gauge(
    "omnigen_uptime_seconds",
    "Seconds since the backend process started",
    registry=REGISTRY,
)
BUILD_INFO = Gauge(
    "omnigen_build_info",
    "Always 1. The labels carry the app version and environment",
    ["version", "environment"],
    registry=REGISTRY,
)


def image_job_counts() -> dict[str, int]:
    """Jobs per status from the in-memory image queue. Zeros if the queue was never created."""
    counts = {status: 0 for status in JOB_STATUSES}
    try:
        from src.images import jobs as image_jobs

        manager = getattr(image_jobs, "_manager", None)
        stored = getattr(manager, "_jobs", None)
        if isinstance(stored, dict):
            for job in list(stored.values()):
                status = getattr(job, "status", None)
                if status in counts:
                    counts[status] += 1
    except Exception:
        logger.debug("Could not read image job counts", exc_info=True)
    return counts


def _wire_gauges() -> None:
    """Gauges that are read fresh at every scrape."""
    WS_CONNECTIONS.set_function(lambda: ws_manager.active_count)
    UPTIME.set_function(lambda: time.time() - STARTED_AT)
    for status in JOB_STATUSES:
        IMAGE_JOBS.labels(status=status).set_function(
            lambda status=status: image_job_counts()[status]
        )
    settings = get_settings()
    BUILD_INFO.labels(version=settings.app_version, environment=settings.app_env).set(1)


_wire_gauges()


def route_template(scope: Scope) -> str:
    """'/api/v1/items/{item_id}' for a matched route, 'unmatched' for anything else."""
    route = scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str) and path:
        return path
    try:
        for candidate in getattr(scope.get("app"), "routes", []):
            match, _ = candidate.matches(scope)
            if match == Match.FULL:
                found = getattr(candidate, "path", None)
                return found if isinstance(found, str) and found else UNMATCHED
    except Exception:
        logger.debug("Route lookup for metrics failed", exc_info=True)
    return UNMATCHED


def render_metrics() -> tuple[bytes, str]:
    """Body and content type for GET /metrics."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST


class MetricsMiddleware:
    """Counts requests and measures their time. WebSocket and /metrics itself are skipped.

    Pure ASGI (not BaseHTTPMiddleware), so streaming responses and WebSockets are not touched.
    A problem inside the metrics code never breaks a request.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") in SKIP_PATHS:
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET"))
        status = {"code": 500}  # stays 500 if the app crashes before sending a response

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status["code"] = int(message["status"])
            await send(message)

        started = time.perf_counter()
        IN_PROGRESS.inc()
        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            IN_PROGRESS.dec()
            try:
                route = route_template(scope)
                REQUESTS.labels(method=method, route=route, status=str(status["code"])).inc()
                DURATION.labels(method=method, route=route).observe(time.perf_counter() - started)
            except Exception:
                logger.debug("Could not record request metrics", exc_info=True)