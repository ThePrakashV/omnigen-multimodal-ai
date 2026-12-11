"""Admin overview (Phase 16A): is everything up, how busy is the app.

Every check has a timeout and never raises. One service being down only changes its own
entry and the overall word ("ok" or "degraded").
"""

import asyncio
import logging
import time
from datetime import datetime, timezone

import httpx
from sqlalchemy import text

from src.cache import cag, redis_client
from src.core.config import get_settings
from src.db import session as db_session
from src.images.comfy_client import get_image_backend
from src.monitoring.metrics import STARTED_AT, image_job_counts
from src.realtime.manager import manager as ws_manager

logger = logging.getLogger("omnigen.monitoring")


class CheckFailed(Exception):
    """A check failed and its message is safe to show to an admin."""


async def _timed(awaitable, timeout: float) -> dict:
    """Run one check. Returns {status, latency_ms, detail}. Never raises."""
    started = time.perf_counter()
    status = "ok"
    try:
        detail = await asyncio.wait_for(awaitable, timeout)
    except CheckFailed as exc:
        status, detail = "down", str(exc)
    except TimeoutError:
        status, detail = "down", "timed out"
    except Exception as exc:
        # Only the error class name: messages can contain URLs or internal paths
        status, detail = "down", type(exc).__name__
    return {
        "status": status,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "detail": detail,
    }


def _db_ping() -> None:
    with db_session.SessionLocal() as db:
        db.execute(text("SELECT 1"))


async def check_database() -> str:
    await asyncio.to_thread(_db_ping)
    return "connected"


async def check_redis() -> str:
    if not await redis_client.ping():
        raise CheckFailed("no reply")
    return "connected"


async def check_ollama() -> str:
    settings = get_settings()
    async with httpx.AsyncClient(
        base_url=settings.ollama_base_url, timeout=settings.monitor_check_timeout_seconds
    ) as client:
        response = await client.get("/api/tags")
        response.raise_for_status()
        models = response.json().get("models", [])
    return f"{len(models)} model(s) installed"


async def check_comfyui() -> str:
    info = await get_image_backend().describe()
    if not info.get("reachable"):
        raise CheckFailed("not reachable")
    if not info.get("checkpoint_available"):
        raise CheckFailed("checkpoint missing")
    return "ready"


async def _cache_stats() -> dict:
    try:
        return await cag.stats()
    except Exception:
        return {"available": False}


async def build_overview() -> dict:
    timeout = get_settings().monitor_check_timeout_seconds
    database, redis, ollama, comfyui = await asyncio.gather(
        _timed(check_database(), timeout),
        _timed(check_redis(), timeout),
        _timed(check_ollama(), timeout),
        _timed(check_comfyui(), timeout),
    )
    services = {"database": database, "redis": redis, "ollama": ollama, "comfyui": comfyui}
    overall = "ok" if all(item["status"] == "ok" for item in services.values()) else "degraded"

    settings = get_settings()
    jobs = image_job_counts()
    return {
        "overall": overall,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "app": {
            "name": settings.app_name,
            "version": settings.app_version,
            "environment": settings.app_env,
            "uptime_seconds": int(time.time() - STARTED_AT),
        },
        "services": services,
        "websocket": {
            "connections": ws_manager.active_count,
            "users": len(ws_manager.connected_users),
        },
        "image_jobs": {**jobs, "total": sum(jobs.values())},
        "cache": await _cache_stats(),
    }