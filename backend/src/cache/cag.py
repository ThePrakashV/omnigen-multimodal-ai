import hashlib
import json
import logging
import re

from redis.exceptions import RedisError

from src.cache.redis_client import get_redis
from src.core.config import get_settings
from src.core.exceptions import ServiceUnavailableError
from src.schemas.chat import ChatMessage

logger = logging.getLogger("omnigen.cag")

_HITS_KEY = "omnigen:cag:stats:hits"
_MISSES_KEY = "omnigen:cag:stats:misses"


def make_key(
    user_id: str, provider: str, model: str | None, messages: list[ChatMessage]
) -> str:
    """Same user + provider + model + conversation gives the same key."""
    payload = json.dumps(
        {
            "provider": provider,
            "model": model or "",
            "messages": [[m.role, m.content.strip()] for m in messages],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"omnigen:cag:{user_id}:{digest}"


def split_tokens(text: str) -> list[str]:
    """Cut a cached answer into word-sized pieces. Joined back, they equal the original."""
    return re.findall(r"\S+\s*|\s+", text)


async def lookup(key: str) -> str | None:
    """Return the cached answer, or None (miss, disabled or Redis down). Never raises."""
    if not get_settings().cag_enabled:
        return None
    try:
        redis = get_redis()
        value = await redis.get(key)
        await redis.incr(_HITS_KEY if value is not None else _MISSES_KEY)
        return value
    except (RedisError, OSError):
        logger.warning("CAG lookup skipped (Redis unavailable)")
        return None


async def store(key: str, answer: str) -> bool:
    """Save a finished answer. Returns False if it was skipped. Never raises."""
    settings = get_settings()
    if not settings.cag_enabled or not answer.strip():
        return False
    if len(answer) > settings.cag_max_chars:
        return False
    try:
        await get_redis().set(key, answer, ex=settings.cag_ttl_seconds)
        return True
    except (RedisError, OSError):
        logger.warning("CAG store skipped (Redis unavailable)")
        return False


async def stats() -> dict:
    """Hit and miss counters. Raises 503 if Redis is down (the caller asked for it)."""
    settings = get_settings()
    try:
        redis = get_redis()
        hits = int(await redis.get(_HITS_KEY) or 0)
        misses = int(await redis.get(_MISSES_KEY) or 0)
    except (RedisError, OSError):
        raise ServiceUnavailableError("Cache store (Redis) is unavailable")
    total = hits + misses
    return {
        "enabled": settings.cag_enabled,
        "ttl_seconds": settings.cag_ttl_seconds,
        "hits": hits,
        "misses": misses,
        "hit_rate": round(hits / total, 4) if total else 0.0,
    }