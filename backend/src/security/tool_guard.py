"""Tool guard (Phase 26C-B1): glue between the settings, the pure 26C-A modules and the agent.

Two calls, used by the agent engine (src/agents/graph.py):

  authorize_tool(user_id, tool, input)  BEFORE a tool runs. Returns None when the tool may
                                        run, or a short refusal text that becomes the
                                        observation the model sees.
  screen_tool_output(text, user_id)     AFTER a tool ran. Returns the text the model may see.

Modes (SECURITY_MODE):
  off   - nothing happens.
  flag  - default. A sensitive tool is counted and logged but still runs (today no tool is
          sensitive, so nothing changes). Suspicious tool output gets a notice in front.
  block - a sensitive tool needs the user's approval (60 s, then it is denied). Output that
          looks like a prompt injection is withheld.

Phase 29: a plugin tool with more than "compute" permission needs approval in every mode.

Everything is counted in omnigen_security_findings_total{kind,action}. Nothing here logs or
returns the text of an input or an output: only tool names, kinds and rule ids.
"""

import asyncio
import logging
import threading

from src.core.config import get_settings
from src.security import events
from src.security.approvals import (
    STATUS_APPROVED,
    ApprovalLimitError,
    ApprovalStore,
)
from src.security.guard import FINDINGS
from src.security.tool_policy import DEFAULT_POLICY, is_plugin_tool, is_trusted_plugin_tool
from src.security.untrusted import SOURCE_TOOL, screen_untrusted
from src.security.validator import MODE_BLOCK, MODE_OFF, ValidationPolicy

logger = logging.getLogger("omnigen.security")

KIND_TOOL_APPROVAL = "tool_approval"
KIND_UNTRUSTED_TOOL = "untrusted_tool"

_store: ApprovalStore | None = None
_store_key: tuple[float, int] | None = None
_lock = threading.Lock()


def get_approval_store() -> ApprovalStore:
    """One store per process. It is rebuilt only if the settings changed."""
    global _store, _store_key
    settings = get_settings()
    key = (
        float(settings.security_approval_timeout_seconds),
        int(settings.security_approval_max_pending),
    )
    with _lock:
        if _store is None or _store_key != key:
            _store = ApprovalStore(key[0], key[1])
            _store_key = key
        return _store


def reset_approval_store() -> None:
    """Forget all approvals (used by tests)."""
    global _store, _store_key
    with _lock:
        _store = None
        _store_key = None


def _record(kind: str, action: str, who: str, detail: str = "-") -> None:
    try:
        FINDINGS.labels(kind=kind, action=action).inc()
    except Exception:
        logger.debug("Could not count security finding", exc_info=True)
    logger.info(
        "Security finding: user=%s kind=%s action=%s detail=%s", who, kind, action, detail
    )
    # Phase 26D: keep the finding (tool name or rule ids only, never the input text)
    events.emit(who, kind, action, detail)


def _mode(settings) -> str:
    return (settings.security_mode or "").strip().lower()


async def authorize_tool(user_id, tool_name: str, input_text: str) -> str | None:
    """None = the tool may run. A string = refuse, and show this text as the observation."""
    settings = get_settings()
    mode = _mode(settings)
    # Phase 29: a plugin with more than "compute" permission is asked about in every mode
    forced = is_plugin_tool(tool_name)
    if forced and is_trusted_plugin_tool(tool_name):
        return None
    if not forced and (mode == MODE_OFF or not DEFAULT_POLICY.needs_approval(tool_name)):
        return None
    who = str(user_id)

    if not forced and mode != MODE_BLOCK:
        # flag mode: observe only, so old behaviour does not change
        _record(KIND_TOOL_APPROVAL, "flagged", who, tool_name)
        return None

    store = get_approval_store()
    try:
        approval = store.request(user_id, tool_name, input_text)
    except ApprovalLimitError:
        _record(KIND_TOOL_APPROVAL, "blocked", who, tool_name)
        return (
            "Tool refused: too many approvals are waiting. "
            "Ask the user to decide them first."
        )
    _record(KIND_TOOL_APPROVAL, "requested", who, tool_name)
    try:
        status = await store.wait(user_id, approval.id)
    except asyncio.CancelledError:
        store.decide(user_id, approval.id, False)  # the run was stopped: do not leave it open
        raise
    _record(KIND_TOOL_APPROVAL, status, who, tool_name)
    if status == STATUS_APPROVED:
        return None
    return f"Tool refused: the user did not approve '{tool_name}' ({status})."


def screen_tool_output(text, user_id) -> str:
    """Screen a tool result. Never raises. Returns the text the model may see."""
    settings = get_settings()
    policy = ValidationPolicy.for_mode(
        settings.security_mode, settings.security_max_total_chars
    )
    result = screen_untrusted(text, SOURCE_TOOL, policy)
    if result.flagged:
        _record(
            KIND_UNTRUSTED_TOOL,
            "blocked" if result.withheld else "flagged",
            str(user_id),
            ",".join(result.rules) or "-",
        )
    return result.text