from collections.abc import AsyncIterator

from src.core.config import get_settings
from src.llm.base import LLMProvider, safe_json, stream_sse
from src.schemas.chat import ChatMessage


def _extract(data: str) -> str:
    if data == "[DONE]":
        return ""
    parsed = safe_json(data)
    if not parsed:
        return ""
    choices = parsed.get("choices") or []
    if not choices:
        return ""
    return (choices[0].get("delta") or {}).get("content") or ""


class OpenAIProvider(LLMProvider):
    """Optional. Works with OpenAI and OpenAI-compatible servers (change OPENAI_BASE_URL)."""

    name = "openai"

    def is_configured(self) -> bool:
        s = get_settings()
        return bool(s.openai_api_key.get_secret_value() and s.openai_model)

    async def stream(
        self, messages: list[ChatMessage], model: str | None = None
    ) -> AsyncIterator[str]:
        s = get_settings()
        payload = {
            "model": model or s.openai_model,
            "messages": [m.model_dump() for m in messages],
            "stream": True,
        }
        headers = {
            "Authorization": f"Bearer {s.openai_api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        url = f"{s.openai_base_url.rstrip('/')}/chat/completions"
        async for token in stream_sse("OpenAI", url, headers, payload, _extract):
            yield token