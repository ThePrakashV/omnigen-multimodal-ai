from src.core.config import get_settings
from src.core.exceptions import BadRequestError
from src.llm.anthropic_provider import AnthropicProvider
from src.llm.base import LLMProvider
from src.llm.gemini_provider import GeminiProvider
from src.llm.ollama_provider import OllamaProvider
from src.llm.openai_provider import OpenAIProvider

# One place that knows all providers. Adding a new LLM = one new class + one entry here.
_PROVIDERS: dict[str, LLMProvider] = {
    provider.name: provider
    for provider in (
        OllamaProvider(),
        OpenAIProvider(),
        GeminiProvider(),
        AnthropicProvider(),
    )
}


def all_providers() -> dict[str, LLMProvider]:
    return _PROVIDERS


def get_provider(name: str | None = None) -> LLMProvider:
    """Return an enabled provider, or raise a clean 400 error."""
    chosen = (name or get_settings().default_llm_provider).strip().lower()
    provider = _PROVIDERS.get(chosen)
    if provider is None:
        raise BadRequestError(
            f"Unknown provider '{chosen}'", details={"available": list(_PROVIDERS)}
        )
    if not provider.is_configured():
        raise BadRequestError(
            f"Provider '{chosen}' is not enabled. Add its API key and model to .env"
        )
    return provider