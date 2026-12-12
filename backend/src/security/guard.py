"""Chat guard (Phase 26B-B): the one function the chat endpoints call.

``screen_chat`` joins the pure parts of 26B-A (rate limiter, validator, injection rules)
with the project settings, the Prometheus registry and the standard error format:

  * returns the messages that may go to the LLM (client "system" messages are removed in
    block mode);
  * raises ``BadRequestError`` (HTTP 400 / WebSocket chat_error) when the request must
    not be answered: too long, rate limit, or a likely attack in block mode;
  * counts every finding in ``omnigen_security_findings_total{kind,action}``.

Nothing here logs or returns the user's text: only kinds, actions and rule ids.
Mode "off" skips everything (limits and rate limit too).
"""

import logging
import threading
from collections.abc import Sequence

from prometheus_client import Counter

from src.core.config import get_settings
from src.core.exceptions import BadRequestError
from src.monitoring.metrics import REGISTRY
from src.security import events
from src.security.ratelimit import SlidingWindowLimiter
from src.security.validator import (
    KIND_CLIENT_SYSTEM,
    KIND_INJECTION,
    KIND_TOO_LONG,
    REASON_EMPTY,
    REASON_INJECTION,
    REASON_TOO_LONG,
    ChatCheck,
    ValidationPolicy,
    check_chat_messages,
)

logger = logging.getLogger("omnigen.security")

KIND_RATE_LIMITED = "rate_limited"
ACTION_FLAGGED = "flagged"
ACTION_BLOCKED = "blocked"
ACTION_STRIPPED = "stripped"

# Both labels have a small fixed set of values, so the metric stays bounded
FINDINGS = Counter(
    "omnigen_security_findings",
    "Security findings on chat input, by kind and action",
    ["kind", "action"],
    registry=REGISTRY,
)

_limiter: SlidingWindowLimiter | None = None
_limiter_key: tuple[int, float] | None = None
_lock = threading.Lock()


def _get_limiter(max_events: int, window_seconds: float) -> SlidingWindowLimiter:
    """One limiter per process. It is rebuilt only if the settings changed."""
    global _limiter, _limiter_key
    with _lock:
        key = (max_events, window_seconds)
        if _limiter is None or _limiter_key != key:
            _limiter = SlidingWindowLimiter(max_events, window_seconds)
            _limiter_key = key
        return _limiter


def reset_rate_limiter() -> None:
    """Forget all rate-limit history (used by tests)."""
    global _limiter, _limiter_key
    with _lock:
        _limiter = None
        _limiter_key = None


def _record(kind: str, action: str, who: str, rules: tuple[str, ...] = ()) -> None:
    FINDINGS.labels(kind=kind, action=action).inc()
    level = logging.WARNING if action == ACTION_BLOCKED else logging.INFO
    logger.log(
        level,
        "Security finding: user=%s kind=%s action=%s rules=%s",
        who,
        kind,
        action,
        ",".join(rules) or "-",
    )
    # Phase 26D: keep the finding (no message text, only kind, action and rule ids)
    events.emit(who, kind, action, ",".join(rules) or "-")


def _action_for(kind: str, check: ChatCheck, policy: ValidationPolicy) -> str:
    if kind == KIND_TOO_LONG:
        return ACTION_BLOCKED
    if kind == KIND_CLIENT_SYSTEM:
        return ACTION_STRIPPED if policy.strip_client_system else ACTION_FLAGGED
    if kind == KIND_INJECTION and check.blocked and check.reason == REASON_INJECTION:
        return ACTION_BLOCKED
    return ACTION_FLAGGED


def _rejection(check: ChatCheck, policy: ValidationPolicy) -> BadRequestError:
    if check.reason == REASON_TOO_LONG:
        return BadRequestError(
            "The conversation is too long. Shorten it or start a new chat.",
            details={"reason": REASON_TOO_LONG, "max_chars": policy.max_total_chars},
        )
    if check.reason == REASON_INJECTION:
        return BadRequestError(
            "This message looks like an attempt to override the assistant's rules, "
            "so it was not sent to the model.",
            details={"reason": REASON_INJECTION},
        )
    return BadRequestError(
        "No usable message was sent.", details={"reason": REASON_EMPTY}
    )


def screen_chat(messages: Sequence, user_id: int | str) -> list:
    """Return the messages that may be sent to the LLM, or raise BadRequestError."""
    settings = get_settings()
    policy = ValidationPolicy.for_mode(
        settings.security_mode, settings.security_max_total_chars
    )
    if not policy.enabled:
        return list(messages)
    who = str(user_id)

    max_events = settings.security_chat_rate_max
    if max_events > 0:
        limiter = _get_limiter(max_events, settings.security_chat_rate_window_seconds)
        decision = limiter.allow(who)
        if not decision.allowed:
            _record(KIND_RATE_LIMITED, ACTION_BLOCKED, who)
            wait = decision.retry_after_seconds
            raise BadRequestError(
                f"Too many chat requests. Try again in {wait} seconds.",
                details={"reason": KIND_RATE_LIMITED, "retry_after_seconds": wait},
            )

    check = check_chat_messages(list(messages), policy)
    for finding in check.findings:
        _record(finding.kind, _action_for(finding.kind, check, policy), who, finding.rules)
    if check.blocked:
        raise _rejection(check, policy)
    return list(check.messages)