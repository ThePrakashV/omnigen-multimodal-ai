"""Extra check for the WebSocket endpoints (Phase 26D-2b).

A JWT stays valid until it expires (30 minutes), even if the account was deactivated or
deleted in the meantime. The HTTP endpoints look the user up in the database on every
request (api/deps.py), the WebSocket endpoints only read the token. In block mode
``verify_active_user`` closes that gap: the user must still exist and be active.

flag / off: always True, no database access (so the old behaviour and the old tests do not
change). block: one short database lookup per connection, in a worker thread. If the
database cannot be reached the answer is False (fail closed).
"""

import asyncio
import logging
from collections.abc import Callable

from src.core.config import get_settings
from src.security import events
from src.security.guard import FINDINGS
from src.security.validator import MODE_BLOCK

logger = logging.getLogger("omnigen.security")

KIND_INACTIVE_USER = "inactive_user"


def _default_lookup() -> Callable[[int], bool]:
    from src.security import store  # imported late: keeps this module light

    return store.user_is_active


def _reject(user_id: str, why: str) -> bool:
    try:
        FINDINGS.labels(kind=KIND_INACTIVE_USER, action="blocked").inc()
    except Exception:
        logger.debug("Could not count security finding", exc_info=True)
    logger.warning("WebSocket user rejected: user=%s reason=%s", user_id, why)
    events.emit(user_id, KIND_INACTIVE_USER, "blocked", why)
    return False


async def verify_active_user(
    user_id: str, lookup: Callable[[int], bool] | None = None
) -> bool:
    """True if this WebSocket user may connect."""
    settings = get_settings()
    if (settings.security_mode or "").strip().lower() != MODE_BLOCK:
        return True
    try:
        numeric = int(user_id)
    except (TypeError, ValueError):
        return _reject(str(user_id), "not_a_registered_user")
    check = lookup if lookup is not None else _default_lookup()
    try:
        active = await asyncio.to_thread(check, numeric)
    except Exception:
        logger.warning("Active-user check failed: user=%s", user_id, exc_info=True)
        return _reject(str(user_id), "check_failed")
    return True if active else _reject(str(user_id), "inactive_or_deleted")