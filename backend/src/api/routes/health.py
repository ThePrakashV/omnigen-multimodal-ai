from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.cache import redis_client
from src.core.config import get_settings
from src.core.exceptions import ServiceUnavailableError
from src.db.session import get_db

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("")
async def health_check():
    settings = get_settings()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/db")
def database_health(db: Session = Depends(get_db)):
    """Checks the PostgreSQL connection. Returns 503 if the DB is down."""
    db.execute(text("SELECT 1"))
    return {"status": "ok", "database": "connected"}


@router.get("/redis")
async def redis_health():
    """Checks the Redis connection. Returns 503 if Redis is down."""
    if not await redis_client.ping():
        raise ServiceUnavailableError("Redis is unavailable")
    return {"status": "ok", "redis": "connected"}


@router.get("/simulate-error")
async def simulate_module_failure():
    """Testing aid: pretends an AI module crashed. Removed in a later phase."""
    raise ServiceUnavailableError("Demo module is down (simulated)")