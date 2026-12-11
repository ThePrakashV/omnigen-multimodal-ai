import asyncio
import json
import logging
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.core.exceptions import BadRequestError, OmniGenError, ServiceUnavailableError

logger = logging.getLogger("omnigen.mcp")

BACKEND_ROOT = Path(__file__).resolve().parents[2]

CALL_TIMEOUT_SECONDS = 30
MAX_OUTPUT_CHARS = 5000
MAX_ARGUMENT_CHARS = 20_000
MAX_PARALLEL_CALLS = 2


@dataclass(frozen=True)
class ServerSpec:
    name: str
    command: str
    args: tuple[str, ...]
    allowed_tools: frozenset[str]  # only these tools may be listed or called
    cwd: Path = BACKEND_ROOT


@dataclass(frozen=True)
class RemoteTool:
    name: str
    description: str
    input_schema: dict


SERVERS: dict[str, ServerSpec] = {
    "local": ServerSpec(
        name="local",
        command=sys.executable,
        args=("-m", "src.mcp_tools.server"),
        allowed_tools=frozenset({"word_count", "text_stats", "title_case"}),
    )
}


class McpClient(ABC):
    @abstractmethod
    def servers(self) -> list[str]: ...

    @abstractmethod
    async def list_tools(self, server: str) -> list[RemoteTool]: ...

    @abstractmethod
    async def call_tool(self, server: str, tool: str, arguments: dict[str, Any]) -> str: ...


def _run_in_own_loop(factory: Callable[[], Awaitable[Any]]) -> Any:
    """Run one MCP session in its own event loop (inside a worker thread).

    On Windows, child processes need the Proactor loop. uvicorn can switch the main
    loop to the Selector loop (reload mode), so the MCP session never uses it.
    """
    if sys.platform == "win32":
        loop = asyncio.ProactorEventLoop()
    else:
        loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(factory())
    finally:
        loop.close()


class StdioMcpClient(McpClient):
    """Starts the MCP server as a child process for every request, then closes it.

    Slower than a long-lived connection (about 1 to 3 seconds per call) but simple and
    safe: no process is left running, and a broken server cannot hang the app.
    """

    def __init__(self, specs: dict[str, ServerSpec] | None = None) -> None:
        self._specs = dict(specs if specs is not None else SERVERS)
        self._slots = asyncio.Semaphore(MAX_PARALLEL_CALLS)

    def servers(self) -> list[str]:
        return list(self._specs)

    def _spec(self, server: str) -> ServerSpec:
        spec = self._specs.get(server)
        if spec is None:
            raise BadRequestError(
                f"Unknown MCP server: {server}", details={"available": list(self._specs)}
            )
        return spec

    async def _session(self, spec: ServerSpec, work: Callable[[ClientSession], Awaitable[Any]]):
        # env is not passed: the library gives the child a small safe set (PATH etc.),
        # so secrets of the backend process are not handed to the MCP server.
        params = StdioServerParameters(
            command=spec.command, args=list(spec.args), cwd=str(spec.cwd)
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await work(session)

    async def _execute(self, spec: ServerSpec, work: Callable[[ClientSession], Awaitable[Any]]):
        async def guarded():
            return await asyncio.wait_for(
                self._session(spec, work), timeout=CALL_TIMEOUT_SECONDS
            )

        async with self._slots:
            try:
                return await asyncio.to_thread(_run_in_own_loop, guarded)
            except OmniGenError:
                raise
            except (asyncio.TimeoutError, TimeoutError):
                raise ServiceUnavailableError(f"MCP server '{spec.name}' took too long")
            except Exception:
                logger.exception("MCP server %s failed", spec.name)
                raise ServiceUnavailableError(f"MCP server '{spec.name}' is not available")

    async def list_tools(self, server: str) -> list[RemoteTool]:
        spec = self._spec(server)

        async def work(session: ClientSession):
            return await session.list_tools()

        result = await self._execute(spec, work)
        return [
            RemoteTool(
                name=tool.name,
                description=(tool.description or "").strip(),
                input_schema=dict(tool.inputSchema or {}),
            )
            for tool in result.tools
            if tool.name in spec.allowed_tools
        ]

    async def call_tool(self, server: str, tool: str, arguments: dict[str, Any]) -> str:
        spec = self._spec(server)
        if tool not in spec.allowed_tools:
            raise BadRequestError(
                f"Tool '{tool}' is not allowed on MCP server '{server}'",
                details={"allowed": sorted(spec.allowed_tools)},
            )
        if len(json.dumps(arguments, default=str)) > MAX_ARGUMENT_CHARS:
            raise BadRequestError("Tool arguments are too large")

        async def work(session: ClientSession):
            return await session.call_tool(tool, arguments)

        started = time.perf_counter()
        result = await self._execute(spec, work)
        text = "\n".join(
            part.text for part in result.content if getattr(part, "type", "") == "text"
        ).strip()
        if len(text) > MAX_OUTPUT_CHARS:
            text = text[: MAX_OUTPUT_CHARS - 3] + "..."
        logger.info(
            "MCP call: server=%s tool=%s error=%s ms=%s",
            server, tool, bool(result.isError), int((time.perf_counter() - started) * 1000),
        )
        if result.isError:
            raise BadRequestError(text or "The MCP tool reported an error")
        return text or "(empty result)"


_client: McpClient | None = None


def get_mcp_client() -> McpClient:
    """FastAPI dependency. Creates the client once and reuses it."""
    global _client
    if _client is None:
        _client = StdioMcpClient()
    return _client