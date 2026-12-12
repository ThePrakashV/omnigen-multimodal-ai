"""Optional speed settings for Ollama chat calls (Phase 25C).

Nothing is sent unless it is set in .env, so without settings Ollama behaves as before.
"""


def ollama_extras(settings) -> dict:
    """Extra keys for an /api/chat payload: "options" and / or "keep_alive"."""
    extras: dict = {}
    options: dict = {}
    if settings.ollama_num_ctx:
        options["num_ctx"] = settings.ollama_num_ctx
    if settings.ollama_num_thread:
        options["num_thread"] = settings.ollama_num_thread
    if options:
        extras["options"] = options
    keep_alive = settings.ollama_keep_alive.strip()
    if keep_alive:
        # Ollama reads a string as a duration ("30m"); a bare number must be sent as a number
        extras["keep_alive"] = int(keep_alive) if keep_alive.lstrip("-").isdigit() else keep_alive
    return extras