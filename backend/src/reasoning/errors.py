"""Shared error type for the reasoning engines."""


class ReasoningInputError(ValueError):
    """The caller gave rules, actions, tasks or options that cannot be used.

    The message is written for the user. Phase 20B maps this error to HTTP 400.
    """