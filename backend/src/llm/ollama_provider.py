import json
import logging
from collections.abc import AsyncIterator

import httpx

from src.core.config import get_settings
from src.core.exceptions import ServiceUnavailableError
from src.llm.base import LLMProvider
from src.llm.ollama_options import ollama_extras
from src.schemas.chat import ChatMessage

logger = logging.getLogger("omnigen.llm.ollama")


class OllamaProvider(LLMProvider):
    """Local LLM through the Ollama HTTP API (primary provider)."""

    name = "ollama"

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        # transport is only used by tests (httpx.MockTransport)
        self._transport = transport

    def is_configured(self) -> bool:
        return True  # local, no key needed

    def _client(self, timeout: httpx.Timeout) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=get_settings().ollama_base_url,
            timeout=timeout,
            transport=self._transport,
        )

    async def health(self) -> bool:
        try:
            async with self._client(httpx.Timeout(3.0)) as client:
                response = await client.get("/api/tags")
                return response.status_code == 200
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[str] | None:
        """Names of the installed chat models. None if Ollama cannot be reached."""
        try:
            async with self._client(httpx.Timeout(3.0)) as client:
                response = await client.get("/api/tags")
                response.raise_for_status()
                items = response.json().get("models", [])
        except (httpx.HTTPError, ValueError, AttributeError):
            return None
        names = [item.get("name", "") for item in items if isinstance(item, dict)]
        # Embedding models (nomic-embed-text) cannot chat
        return sorted(name for name in names if name and "embed" not in name.lower())

    async def stream(
        self, messages: list[ChatMessage], model: str | None = None
    ) -> AsyncIterator[str]:
        settings = get_settings()
        candidates = [model or settings.ollama_model]
        # Fallback only when the caller did not force a specific model
        if model is None and settings.ollama_fallback_model not in candidates:
            candidates.append(settings.ollama_fallback_model)

        timeout = httpx.Timeout(
            connect=settings.ollama_connect_timeout_seconds,
            read=settings.ollama_read_timeout_seconds,
            write=10.0,
            pool=5.0,
        )
        payload_messages = [m.model_dump() for m in messages]

        try:
            async with self._client(timeout) as client:
                for index, model_name in enumerate(candidates):
                    payload = {
                        "model": model_name,
                        "messages": payload_messages,
                        "stream": True,
                        **ollama_extras(settings),
                    }
                    async with client.stream(
                        "POST", "/api/chat", json=payload
                    ) as response:
                        if response.status_code == 404:
                            if index < len(candidates) - 1:
                                logger.warning(
                                    "Model %s not found, trying fallback", model_name
                                )
                                continue
                            raise ServiceUnavailableError(
                                f"Model '{model_name}' not found. "
                                f"Run: ollama pull {model_name}"
                            )
                        if response.status_code >= 400:
                            raise ServiceUnavailableError(
                                f"Ollama returned HTTP {response.status_code}"
                            )
                        async for line in response.aiter_lines():
                            if not line:
                                continue
                            try:
                                chunk = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if chunk.get("error"):
                                raise ServiceUnavailableError(
                                    f"Ollama error: {chunk['error']}"
                                )
                            token = chunk.get("message", {}).get("content", "")
                            if token:
                                yield token
                            if chunk.get("done"):
                                return
                        return
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise ServiceUnavailableError(
                "Ollama is not running. Start the Ollama app and try again."
            )
        except httpx.ReadTimeout:
            raise ServiceUnavailableError(
                "Ollama took too long to respond (model may still be loading)"
            )
        except httpx.HTTPError:
            logger.exception("Ollama stream failed")
            raise ServiceUnavailableError("Lost connection to Ollama")