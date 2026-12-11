import logging

import redis.asyncio as redis_async
from redis.exceptions import RedisError

from src.core.config import get_settings

logger = logging.getLogger("omnigen.redis")

# One shared client for the whole app. Tests replace this with a fake.
_client = None


def get_redis():
    """Create the Redis client on first use (no connection is made until a command runs)."""
    global _client
    if _client is None:
        settings = get_settings()
        timeout = settings.redis_socket_timeout_seconds
        _client = redis_async.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=timeout,
            socket_timeout=timeout,
        )
    return _client


async def ping() -> bool:
    """True if Redis answers, False if it is down. Never raises."""
    try:
        return bool(await get_redis().ping())
    except (RedisError, OSError):
        return False