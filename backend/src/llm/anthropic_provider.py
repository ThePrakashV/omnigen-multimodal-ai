from collections.abc import AsyncIterator

from src.core.config import get_settings
from src.llm.base import LLMProvider, safe_json, stream_sse
from src.schemas.chat import ChatMessage


def _extract(data: str) -> str:
    parsed = safe_json(data)
    if not parsed or parsed.get("type") != "content_block_delta":
        return ""
    delta = parsed.get("delta") or {}
    if delta.get("type") != "text_delta":
        return ""
    return delta.get("text", "")


class AnthropicProvider(LLMProvider):
    """Optional. Claude through the Anthropic Messages API (REST, no SDK)."""

    name = "anthropic"

    def is_configured(self) -> bool:
        s = get_settings()
        return bool(s.anthropic_api_key.get_secret_value() and s.anthropic_model)

    async def stream(
        self, messages: list[ChatMessage], model: str | None = None
    ) -> AsyncIterator[str]:
        s = get_settings()
        system_text = "\n".join(m.content for m in messages if m.role == "system")
        payload: dict = {
            "model": model or s.anthropic_model,
            "max_tokens": s.anthropic_max_tokens,
            "stream": True,
            "messages": [
                {"role": m.role, "content": m.content}
                for m in messages
                if m.role != "system"
            ],
        }
        if system_text:
            payload["system"] = system_text

        headers = {
            "x-api-key": s.anthropic_api_key.get_secret_value(),
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        url = f"{s.anthropic_base_url.rstrip('/')}/messages"
        async for token in stream_sse("Anthropic", url, headers, payload, _extract):
            yield token