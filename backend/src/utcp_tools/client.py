import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from src.core.exceptions import BadRequestError, OmniGenError, ServiceUnavailableError
from src.mcp_tools.client import (
    CALL_TIMEOUT_SECONDS,
    MAX_ARGUMENT_CHARS,
    MAX_OUTPUT_CHARS,
    MAX_PARALLEL_CALLS,
    McpClient,
    RemoteTool,
)

logger = logging.getLogger("omnigen.utcp")

# UTCP is OFF unless this environment variable holds the URL of a UTCP manual.
UTCP_URL_ENV = "OMNIGEN_UTCP_MANUAL_URL"
DEFAULT_MANUAL_NAME = "omnigen"
ALLOWED_TOOLS = frozenset({"slugify", "reading_time"})


@dataclass(frozen=True)
class ManualSpec:
    name: str
    url: str
    allowed_tools: frozenset[str]


def schema_to_dict(schema: Any) -> dict:
    """Turn the library's JsonSchema model into a plain dict (what the adapter reads)."""
    if schema is None:
        return {}
    if isinstance(schema, dict):
        return dict(schema)
    dump = getattr(schema, "model_dump", None)
    return dump(exclude_none=True) if dump else {}


def result_to_text(result: Any) -> str:
    if result is None:
        return "(empty result)"
    text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
    text = text.strip()
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[: MAX_OUTPUT_CHARS - 3] + "..."
    return text or "(empty result)"


def map_utcp_error(exc: Exception, name: str) -> OmniGenError:
    """Short, safe messages. The library's own messages can echo the whole input text."""
    if isinstance(exc, OmniGenError):
        return exc
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return ServiceUnavailableError(f"UTCP manual '{name}' took too long")
    status = getattr(exc, "status", None)
    if isinstance(status, int) and 400 <= status < 500:
        return BadRequestError(f"The UTCP tool rejected the input (HTTP {status})")
    if isinstance(exc, ValueError) and "not found" in str(exc).lower():
        return BadRequestError("Tool not found in the UTCP manual")
    return ServiceUnavailableError(f"UTCP manual '{name}' is not available")


class UtcpToolClient(McpClient):
    """Reads a UTCP manual and calls its tools directly over HTTP (no server in between).

    Uses the same three-method contract as the MCP client, so the same adapter and
    registry work for both. For every request a fresh library client is opened and closed.
    """

    def __init__(self, specs: dict[str, ManualSpec]) -> None:
        self._specs = dict(specs)
        self._slots = asyncio.Semaphore(MAX_PARALLEL_CALLS)

    @classmethod
    def from_url(cls, url: str, name: str = DEFAULT_MANUAL_NAME) -> "UtcpToolClient":
        return cls({name: ManualSpec(name=name, url=url, allowed_tools=ALLOWED_TOOLS)})

    def servers(self) -> list[str]:
        return list(self._specs)

    def _spec(self, server: str) -> ManualSpec:
        spec = self._specs.get(server)
        if spec is None:
            raise BadRequestError(
                f"Unknown UTCP manual: {server}", details={"available": list(self._specs)}
            )
        return spec

    async def _open(self, spec: ManualSpec):
        from utcp.utcp_client import UtcpClient  # imported late: only when UTCP is used

        return await UtcpClient.create(
            config={
                "manual_call_templates": [
                    {
                        "name": spec.name,
                        "call_template_type": "http",
                        "http_method": "GET",
                        "url": spec.url,
                    }
                ]
            }
        )

    async def _execute(self, spec: ManualSpec, work: Callable[[Any], Awaitable[Any]]):
        async def guarded():
            client = await self._open(spec)
            try:
                return await work(client)
            finally:
                try:
                    await client.close()
                except Exception:
                    logger.debug("UTCP client close failed", exc_info=True)

        async with self._slots:
            try:
                return await asyncio.wait_for(guarded(), timeout=CALL_TIMEOUT_SECONDS)
            except Exception as exc:
                if not isinstance(exc, OmniGenError):
                    # type only: the message may contain the user's text
                    logger.warning("UTCP manual %s failed: %s", spec.name, type(exc).__name__)
                raise map_utcp_error(exc, spec.name) from None

    async def list_tools(self, server: str) -> list[RemoteTool]:
        spec = self._spec(server)

        async def work(client):
            return await client.search_tools(spec.name, limit=100)

        found = await self._execute(spec, work)
        prefix = f"{spec.name}."
        remotes: list[RemoteTool] = []
        for tool in found:
            name = tool.name[len(prefix):] if tool.name.startswith(prefix) else tool.name
            if name not in spec.allowed_tools:
                continue
            remotes.append(
                RemoteTool(
                    name=name,
                    description=(tool.description or "").strip(),
                    input_schema=schema_to_dict(tool.inputs),
                )
            )
        return remotes

    async def call_tool(self, server: str, tool: str, arguments: dict[str, Any]) -> str:
        spec = self._spec(server)
        if tool not in spec.allowed_tools:
            raise BadRequestError(
                f"Tool '{tool}' is not allowed on UTCP manual '{server}'",
                details={"allowed": sorted(spec.allowed_tools)},
            )
        if len(json.dumps(arguments, default=str)) > MAX_ARGUMENT_CHARS:
            raise BadRequestError("Tool arguments are too large")

        async def work(client):
            return await client.call_tool(f"{spec.name}.{tool}", arguments)

        return result_to_text(await self._execute(spec, work))