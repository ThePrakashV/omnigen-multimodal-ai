import json
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable

import httpx

from src.core.exceptions import ServiceUnavailableError
from src.schemas.chat import ChatMessage

logger = logging.getLogger("omnigen.llm")


class LLMProvider(ABC):
    """Every LLM (local or cloud) must look like this to the rest of the app."""

    name: str = "base"

    @abstractmethod
    def is_configured(self) -> bool:
        """True if this provider can be used right now (key/model present)."""

    @abstractmethod
    def stream(
        self, messages: list[ChatMessage], model: str | None = None
    ) -> AsyncIterator[str]:
        """Yield the answer token by token (chunk by chunk)."""

    async def complete(
        self, messages: list[ChatMessage], model: str | None = None
    ) -> str:
        """Non-streaming helper: collect the whole stream into one string."""
        parts: list[str] = []
        async for token in self.stream(messages, model):
            parts.append(token)
        return "".join(parts)

    async def health(self) -> bool | None:
        """True/False if we can check cheaply; None means 'not checked'."""
        return None


async def iter_sse_data(response: httpx.Response) -> AsyncIterator[str]:
    """Yield the payload of every 'data: ...' line of a Server-Sent-Events stream."""
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            yield line[5:].strip()


def safe_json(data: str) -> dict | None:
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


async def stream_sse(
    provider_name: str,
    url: str,
    headers: dict[str, str],
    payload: dict,
    extract: Callable[[str], str],
) -> AsyncIterator[str]:
    """Shared streaming code for the cloud providers (all use SSE).

    Error messages never include headers or keys.
    """
    timeout = httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=10.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST", url, headers=headers, json=payload
            ) as response:
                status = response.status_code
                if status in (401, 403):
                    raise ServiceUnavailableError(
                        f"{provider_name} rejected the API key (HTTP {status})"
                    )
                if status == 429:
                    raise ServiceUnavailableError(
                        f"{provider_name} rate limit or quota reached (HTTP 429)"
                    )
                if status >= 400:
                    raise ServiceUnavailableError(
                        f"{provider_name} returned HTTP {status}"
                    )
                async for data in iter_sse_data(response):
                    token = extract(data)
                    if token:
                        yield token
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise ServiceUnavailableError(f"Cannot reach {provider_name}")
    except httpx.ReadTimeout:
        raise ServiceUnavailableError(f"{provider_name} timed out")
    except httpx.HTTPError:
        logger.exception("%s stream failed", provider_name)
        raise ServiceUnavailableError(f"Lost connection to {provider_name}")