import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware

from src.api.router import api_router
from src.core.config import get_settings
from src.core.exceptions import register_exception_handlers
from src.core.logging_config import setup_logging
from src.db.session import init_db
from src.monitoring.metrics import MetricsMiddleware, render_metrics
from src.monitoring.tracing import setup_tracing
from src.security.store import start_event_recording, stop_event_recording

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger("omnigen")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s v%s [%s]", settings.app_name,
                settings.app_version, settings.app_env)
    try:
        init_db()
        logger.info("Database ready")
    except Exception:
        # One module failing must not crash the whole app
        logger.exception("Database init failed. App continues; DB endpoints return 503")
    # Phase 26: store security findings in the database (a failure only means no history)
    try:
        start_event_recording()
    except Exception:
        logger.exception("Security event recording could not start")
    yield
    try:
        stop_event_recording()
    except Exception:
        logger.exception("Security event recording did not stop cleanly")
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    app = FastAPI(
        title=f"{settings.app_name} API",
        description="OmniGen: Next-Gen Multimodal AI Studio",
        version=settings.app_version,
        debug=settings.debug,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if settings.metrics_enabled:
        app.add_middleware(MetricsMiddleware)

    # Off unless OTEL_ENABLED=true; never raises
    setup_tracing(app)

    register_exception_handlers(app)
    app.include_router(api_router)

    @app.get("/", tags=["Root"])
    async def root():
        return {"message": f"Welcome to {settings.app_name}", "docs": "/docs"}

    if settings.metrics_enabled:

        @app.get("/metrics", include_in_schema=False)
        async def metrics() -> Response:
            """Prometheus scrape endpoint. Counts only, no user data."""
            body, content_type = render_metrics()
            return Response(content=body, media_type=content_type)

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        "src.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        reload_dirs=["src"],
        log_config=None,
    )