from collections.abc import AsyncIterator

from src.core.config import get_settings
from src.llm.base import LLMProvider, safe_json, stream_sse
from src.schemas.chat import ChatMessage


def _extract(data: str) -> str:
    parsed = safe_json(data)
    if not parsed:
        return ""
    candidates = parsed.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "".join(part.get("text", "") for part in parts)


class GeminiProvider(LLMProvider):
    """Optional. Google Gemini REST API (key is sent in a header, never in the URL)."""

    name = "gemini"

    def is_configured(self) -> bool:
        s = get_settings()
        return bool(s.gemini_api_key.get_secret_value() and s.gemini_model)

    async def stream(
        self, messages: list[ChatMessage], model: str | None = None
    ) -> AsyncIterator[str]:
        s = get_settings()
        system_text = "\n".join(m.content for m in messages if m.role == "system")
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
            if m.role != "system"
        ]
        payload: dict = {"contents": contents}
        if system_text:
            payload["systemInstruction"] = {"parts": [{"text": system_text}]}

        headers = {
            "x-goog-api-key": s.gemini_api_key.get_secret_value(),
            "Content-Type": "application/json",
        }
        model_name = model or s.gemini_model
        url = (
            f"{s.gemini_base_url.rstrip('/')}/models/{model_name}"
            ":streamGenerateContent?alt=sse"
        )
        async for token in stream_sse("Gemini", url, headers, payload, _extract):
            yield token