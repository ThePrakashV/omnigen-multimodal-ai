"""MCP / UTCP guard (Phase 26C-B2).

The description of a remote tool goes straight into the agent's system prompt, so a
poisoned description could steer the model. ``safe_tool_description`` checks it with the
same rules as the chat input and, if it looks like an instruction, returns the tool name
only. Mode "off" leaves everything unchanged. The flagged text is never logged.
"""

import logging

from src.core.config import get_settings
from src.security.guard import FINDINGS
from src.security.untrusted import screen_description
from src.security.validator import ValidationPolicy

logger = logging.getLogger("omnigen.security")

KIND_TOOL_DESCRIPTION = "tool_description"


def safe_tool_description(description, name: str) -> str:
    settings = get_settings()
    policy = ValidationPolicy.for_mode(
        settings.security_mode, settings.security_max_total_chars
    )
    text, flagged = screen_description(description, name, policy)
    if flagged:
        try:
            FINDINGS.labels(kind=KIND_TOOL_DESCRIPTION, action="blocked").inc()
        except Exception:
            logger.debug("Could not count security finding", exc_info=True)
        logger.warning("Tool description replaced by the tool name: tool=%s", name)
    return text