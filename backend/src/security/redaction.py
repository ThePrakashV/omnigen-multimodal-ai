"""Secret and personal-data redaction (Phase 26B).

Pure Python: no project imports, no network, no model. Two jobs:

1. ``redact_text`` / ``redact_value`` hide secrets (JWT, Bearer tokens, API keys,
   passwords, ``token=...`` in URLs, passwords inside database URLs) and, when
   ``pii=True``, also e-mail addresses, card numbers and phone numbers.
2. ``RedactingFilter`` plugs into ``logging`` so a secret that reaches a log call
   is hidden before any handler writes it.

The functions never return or log the secret itself: ``find_sensitive`` returns
only the KIND of secret that was found ("jwt", "email", ...).
"""

import logging
import re
from collections.abc import Callable, Mapping

REDACTED = "[REDACTED]"
TRUNCATED = "[TRUNCATED]"
MAX_DEPTH = 6

# Dictionary keys whose value is always hidden, whatever the value looks like
SENSITIVE_KEYS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "secret_key",
        "token",
        "access_token",
        "refresh_token",
        "api_key",
        "apikey",
        "authorization",
        "cookie",
        "set-cookie",
        "hashed_password",
        "database_url",
    }
)

_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")
_BEARER = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}")
_DB_URL = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://[^:/\s@]+:)([^@\s]+)(@)")
_API_KEY = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,})")
_ASSIGN = re.compile(
    r"(?i)\b(access_token|refresh_token|token|api[_-]?key|apikey|secret[_-]?key"
    r"|secret|password|passwd|authorization)"
    r"([\"']?\s*[=:]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s&,;\"']+)"
)
_EMAIL = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
)
_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_PHONE = re.compile(r"(?<![\w.])\+?\d[\d ().-]{7,}\d(?!\w)")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _card_sub(match: re.Match) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if 13 <= len(digits) <= 19 and _luhn_ok(digits):
        return "[CARD]"
    return match.group(0)


def _phone_sub(match: re.Match) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if 10 <= len(digits) <= 15:
        return "[PHONE]"
    return match.group(0)


# (kind, pattern, replacement). Order matters: the specific token shapes come first.
_SECRET_RULES: list[tuple[str, re.Pattern, Callable[[re.Match], str]]] = [
    ("jwt", _JWT, lambda m: REDACTED),
    ("bearer", _BEARER, lambda m: REDACTED),
    ("db_url_password", _DB_URL, lambda m: m.group(1) + REDACTED + m.group(3)),
    ("api_key", _API_KEY, lambda m: REDACTED),
    ("secret_assignment", _ASSIGN, lambda m: m.group(1) + m.group(2) + REDACTED),
]
_PII_RULES: list[tuple[str, re.Pattern, Callable[[re.Match], str]]] = [
    ("email", _EMAIL, lambda m: "[EMAIL]"),
    ("card", _CARD, _card_sub),
    ("phone", _PHONE, _phone_sub),
]


def redact_text(text: str, *, pii: bool = False) -> str:
    """Return ``text`` with secrets (and, if ``pii``, personal data) hidden."""
    if not isinstance(text, str) or not text:
        return text if isinstance(text, str) else ""
    rules = _SECRET_RULES + _PII_RULES if pii else _SECRET_RULES
    for _kind, pattern, replacement in rules:
        text = pattern.sub(replacement, text)
    return text


def find_sensitive(text: str, *, pii: bool = True) -> list[str]:
    """Kinds of sensitive data found in ``text``. Never returns the data itself."""
    if not isinstance(text, str) or not text:
        return []
    rules = _SECRET_RULES + _PII_RULES if pii else _SECRET_RULES
    return [
        kind for kind, pattern, replacement in rules if pattern.sub(replacement, text) != text
    ]


def redact_value(value, *, pii: bool = False, _depth: int = 0):
    """Redact strings inside dicts, lists and tuples. Sensitive keys are always hidden."""
    if _depth > MAX_DEPTH:
        return TRUNCATED
    if isinstance(value, str):
        return redact_text(value, pii=pii)
    if isinstance(value, (bytes, bytearray)):
        return "[BYTES]"
    if isinstance(value, Mapping):
        cleaned = {}
        for key, item in value.items():
            if str(key).lower() in SENSITIVE_KEYS:
                cleaned[key] = REDACTED
            else:
                cleaned[key] = redact_value(item, pii=pii, _depth=_depth + 1)
        return cleaned
    if isinstance(value, (list, tuple, set, frozenset)):
        return [redact_value(item, pii=pii, _depth=_depth + 1) for item in value]
    return value


class RedactingFilter(logging.Filter):
    """Hides secrets in the message and in the traceback text of a log record."""

    def __init__(self, pii: bool = False) -> None:
        super().__init__()
        self._pii = pii

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = redact_text(record.getMessage(), pii=self._pii)
            record.args = None
            if record.exc_info and not record.exc_text:
                record.exc_text = logging.Formatter().formatException(record.exc_info)
            if record.exc_text:
                record.exc_text = redact_text(record.exc_text, pii=self._pii)
        except Exception:
            # A logging helper must never break the application
            pass
        return True


def install_log_filter(pii: bool = False, logger: logging.Logger | None = None) -> int:
    """Add the filter to every handler of ``logger`` (default: root). Safe to call twice.

    Returns how many handlers got a new filter. A filter on a handler sees the records
    of ALL child loggers, which a filter on a logger would not.
    """
    target = logger if logger is not None else logging.getLogger()
    added = 0
    for handler in target.handlers:
        if not any(isinstance(item, RedactingFilter) for item in handler.filters):
            handler.addFilter(RedactingFilter(pii=pii))
            added += 1
    return added