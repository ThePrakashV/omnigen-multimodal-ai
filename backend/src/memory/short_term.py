import json
import logging
import re

from redis.exceptions import RedisError

from src.cache.redis_client import get_redis
from src.core.config import get_settings
from src.core.exceptions import BadRequestError, ServiceUnavailableError
from src.schemas.chat import ChatMessage

logger = logging.getLogger("omnigen.memory")

_CONVERSATION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def is_valid_conversation_id(value: str) -> bool:
    return bool(_CONVERSATION_ID_RE.fullmatch(value))


def validate_conversation_id(value: str) -> str:
    if not is_valid_conversation_id(value):
        raise BadRequestError(
            "conversation_id must be 1 to 64 characters: letters, digits, - or _"
        )
    return value


def _key(user_id: str, conversation_id: str) -> str:
    # The user id is part of the key, so one user can never read another user's chat
    return f"omnigen:stm:{user_id}:{conversation_id}"


async def load_messages(
    user_id: str, conversation_id: str, strict: bool = False
) -> list[ChatMessage]:
    """Stored history, oldest first. strict=False: Redis down gives an empty list."""
    try:
        raw_items = await get_redis().lrange(_key(user_id, conversation_id), 0, -1)
    except (RedisError, OSError):
        if strict:
            raise ServiceUnavailableError("Memory store (Redis) is unavailable")
        logger.warning("Short-term memory skipped (Redis unavailable)")
        return []

    messages: list[ChatMessage] = []
    for item in raw_items:
        try:
            data = json.loads(item)
            messages.append(ChatMessage(role=data["role"], content=data["content"]))
        except (ValueError, KeyError, TypeError):
            continue  # skip a damaged entry instead of failing the whole chat
    return messages


async def append_messages(
    user_id: str, conversation_id: str, messages: list[ChatMessage]
) -> bool:
    """Add messages, keep only the newest stm_max_messages, refresh the TTL. Never raises."""
    if not messages:
        return True
    settings = get_settings()
    key = _key(user_id, conversation_id)
    values = [
        json.dumps({"role": m.role, "content": m.content}, ensure_ascii=False)
        for m in messages
    ]
    try:
        redis = get_redis()
        await redis.rpush(key, *values)
        await redis.ltrim(key, -settings.stm_max_messages, -1)
        await redis.expire(key, settings.stm_ttl_seconds)
        return True
    except (RedisError, OSError):
        logger.warning("Short-term memory not saved (Redis unavailable)")
        return False


async def clear_messages(
    user_id: str, conversation_id: str, strict: bool = False
) -> int:
    """Delete one conversation. Returns how many keys were removed."""
    try:
        return int(await get_redis().delete(_key(user_id, conversation_id)))
    except (RedisError, OSError):
        if strict:
            raise ServiceUnavailableError("Memory store (Redis) is unavailable")
        logger.warning("Short-term memory not cleared (Redis unavailable)")
        return 0