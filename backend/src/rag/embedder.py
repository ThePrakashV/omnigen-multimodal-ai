import logging
from abc import ABC, abstractmethod

import httpx
import numpy as np

from src.core.config import get_settings
from src.core.exceptions import ServiceUnavailableError

logger = logging.getLogger("omnigen.rag.embed")


class Embedder(ABC):
    """Turns text into vectors. Swap the implementation without touching RAG code."""

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dim)."""

    @abstractmethod
    async def embed_query(self, text: str) -> np.ndarray:
        """Return a float32 array of shape (dim,)."""


class OllamaEmbedder(Embedder):
    """Embeddings from the local Ollama server (nomic-embed-text by default)."""

    # nomic-embed-text works best with these task prefixes
    DOC_PREFIX = "search_document: "
    QUERY_PREFIX = "search_query: "

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        # transport is only used by tests (httpx.MockTransport)
        self._transport = transport

    async def _embed(self, inputs: list[str]) -> np.ndarray:
        settings = get_settings()
        model = settings.ollama_embed_model
        timeout = httpx.Timeout(
            connect=settings.ollama_connect_timeout_seconds,
            read=settings.ollama_read_timeout_seconds,
            write=10.0,
            pool=5.0,
        )
        try:
            async with httpx.AsyncClient(
                base_url=settings.ollama_base_url,
                timeout=timeout,
                transport=self._transport,
            ) as client:
                response = await client.post(
                    "/api/embed", json={"model": model, "input": inputs}
                )
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise ServiceUnavailableError(
                "Ollama is not running. Start the Ollama app and try again."
            )
        except httpx.ReadTimeout:
            raise ServiceUnavailableError(
                "Embedding model took too long to respond (it may still be loading)"
            )
        except httpx.HTTPError:
            logger.exception("Ollama embedding request failed")
            raise ServiceUnavailableError("Lost connection to Ollama")

        if response.status_code == 404:
            raise ServiceUnavailableError(
                f"Embedding model '{model}' not found. Run: ollama pull {model}"
            )
        if response.status_code >= 400:
            raise ServiceUnavailableError(
                f"Ollama returned HTTP {response.status_code}"
            )

        try:
            embeddings = response.json().get("embeddings")
        except ValueError:
            embeddings = None
        if not embeddings or len(embeddings) != len(inputs):
            raise ServiceUnavailableError("Ollama returned an unexpected embedding response")
        return np.asarray(embeddings, dtype=np.float32)

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        return await self._embed([self.DOC_PREFIX + t for t in texts])

    async def embed_query(self, text: str) -> np.ndarray:
        vectors = await self._embed([self.QUERY_PREFIX + text])
        return vectors[0]


_embedder: Embedder = OllamaEmbedder()


def get_embedder() -> Embedder:
    """FastAPI dependency. Tests replace it with a fake embedder."""
    return _embedder