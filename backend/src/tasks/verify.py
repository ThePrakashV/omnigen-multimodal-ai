"""Result verification (Phase 33C). Rules only: a model never grades its own work.

  failed      the output is empty, is a tool error, or does not pass the step's check
  verified    it passed the step's check, or came from a tool that only computes
  unverified  it looks fine, but nothing proves that it is right
"""

from src.tasks.spec import Check

VERIFIED = "verified"
UNVERIFIED = "unverified"
FAILED = "failed"

# Tools whose answer is computed by code, so there is nothing a model could make up
EXACT_TOOLS = frozenset({"calculator", "current_time"})
# What the tools and the security guard return instead of raising an error
ERROR_STARTS = (
    "Calculator error:",
    "Tool error:",
    "Tool failed",
    "Unknown tool",
    "Tool refused",
    "[Content withheld",
)


def verify(output: str, check: Check, tool: str = "") -> tuple[str, str]:
    """Returns (verdict, reason)."""
    text = output.strip()
    if not text or text == "(empty result)":
        return FAILED, "The result is empty"
    if text.startswith(ERROR_STARTS):
        return FAILED, text[:200]
    if check.kind == "contains":
        if check.value.strip().casefold() not in text.casefold():
            return FAILED, f"The result does not contain '{check.value.strip()}'"
        return VERIFIED, "Contains the expected text"
    if check.kind == "not_contains":
        if check.value.strip().casefold() in text.casefold():
            return FAILED, f"The result contains '{check.value.strip()}'"
        return VERIFIED, "Does not contain the unwanted text"
    if check.kind == "is_number":
        try:
            float(text.replace(",", ""))
        except ValueError:
            return FAILED, "The result is not a number"
        return VERIFIED, "The result is a number"
    if tool in EXACT_TOOLS:
        return VERIFIED, "Computed by code"
    return UNVERIFIED, "No check set for this step"