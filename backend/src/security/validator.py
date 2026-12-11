"""Chat input validation (Phase 26B).

Pure function: it takes the messages the CLIENT sent and returns a verdict. It never
raises and never changes the list it was given. The caller (a later step) decides what
to do with the verdict: count it, log it, or answer 400.

What it checks:
  * the total number of characters of everything the client sent (CPU protection);
  * messages with the "system" role (a client must not write the server's own role);
  * prompt-injection rules (see injection.py), over every client message.

Modes:
  off   - nothing is checked (development switch).
  flag  - the default. Limits are enforced, everything else is only reported.
  block - client "system" messages are removed, likely injections are refused.
"""

from dataclasses import dataclass

from src.security.injection import BLOCK_THRESHOLD, FLAG_THRESHOLD, scan_text

MODE_OFF = "off"
MODE_FLAG = "flag"
MODE_BLOCK = "block"
VALID_MODES = (MODE_OFF, MODE_FLAG, MODE_BLOCK)

DEFAULT_MAX_TOTAL_CHARS = 32_000

REASON_TOO_LONG = "too_long"
REASON_INJECTION = "injection"
REASON_EMPTY = "empty_after_cleanup"

KIND_TOO_LONG = "too_long"
KIND_CLIENT_SYSTEM = "client_system_role"
KIND_INJECTION = "injection"


@dataclass(frozen=True)
class ValidationPolicy:
    enabled: bool = True
    max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS
    strip_client_system: bool = False
    block_injection: bool = False
    flag_threshold: int = FLAG_THRESHOLD
    block_threshold: int = BLOCK_THRESHOLD

    @classmethod
    def for_mode(
        cls, mode: str | None, max_total_chars: int = DEFAULT_MAX_TOTAL_CHARS
    ) -> "ValidationPolicy":
        """Policy for a mode name. An unknown name is treated as the safe default (flag)."""
        name = (mode or "").strip().lower()
        if name == MODE_OFF:
            return cls(enabled=False, max_total_chars=max_total_chars)
        if name == MODE_BLOCK:
            return cls(
                max_total_chars=max_total_chars,
                strip_client_system=True,
                block_injection=True,
            )
        return cls(max_total_chars=max_total_chars)


@dataclass(frozen=True)
class Finding:
    """One thing that was noticed. ``rules`` are rule ids, never the user's text."""

    kind: str
    score: int = 0
    rules: tuple[str, ...] = ()
    count: int = 0


@dataclass(frozen=True)
class ChatCheck:
    messages: list
    findings: tuple[Finding, ...]
    blocked: bool
    reason: str | None
    score: int

    @property
    def flagged(self) -> bool:
        return bool(self.findings)


def _passthrough(messages: list) -> ChatCheck:
    return ChatCheck(list(messages), (), False, None, 0)


def check_chat_messages(messages: list, policy: ValidationPolicy) -> ChatCheck:
    """Check the client's messages. Each item needs ``.role`` and ``.content``."""
    if not policy.enabled:
        return _passthrough(messages)

    findings: list[Finding] = []

    total_chars = sum(len(m.content) for m in messages)
    if total_chars > policy.max_total_chars:
        findings.append(Finding(KIND_TOO_LONG, count=total_chars))
        return ChatCheck(list(messages), tuple(findings), True, REASON_TOO_LONG, 0)

    kept = list(messages)
    system_count = sum(1 for m in messages if m.role == "system")
    if system_count:
        findings.append(Finding(KIND_CLIENT_SYSTEM, count=system_count))
        if policy.strip_client_system:
            kept = [m for m in messages if m.role != "system"]
            if not kept:
                return ChatCheck(kept, tuple(findings), True, REASON_EMPTY, 0)

    top_score = 0
    seen_rules: list[str] = []
    for message in kept:
        result = scan_text(message.content)
        top_score = max(top_score, result.score)
        for rule_id in result.rules:
            if rule_id not in seen_rules:
                seen_rules.append(rule_id)
    if top_score >= policy.flag_threshold:
        findings.append(Finding(KIND_INJECTION, score=top_score, rules=tuple(seen_rules)))

    blocked = policy.block_injection and top_score >= policy.block_threshold
    reason = REASON_INJECTION if blocked else None
    return ChatCheck(kept, tuple(findings), blocked, reason, top_score)