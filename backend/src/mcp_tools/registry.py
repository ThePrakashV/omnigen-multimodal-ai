import asyncio
import logging
import os
import time
from collections.abc import Callable

from fastapi import Depends

from src.agents.graph import AgentEngine, get_agent_engine
from src.agents.tools import Tool
from src.core.exceptions import OmniGenError
from src.mcp_tools.adapter import to_agent_tools
from src.mcp_tools.client import McpClient, get_mcp_client
from src.plugins.registry import PluginRegistry, get_plugin_registry
from src.utcp_tools.client import UTCP_URL_ENV, UtcpToolClient

logger = logging.getLogger("omnigen.mcp.registry")

MCP_PREFIX = "mcp_"
OK_CACHE_SECONDS = 60  # tool list is reused for one minute
FAIL_CACHE_SECONDS = 15  # a broken server is not retried on every request


class McpToolRegistry:
    """Discovers the allowed tools of one protocol ("mcp" or "utcp") and caches the answer."""

    def __init__(
        self,
        client: McpClient,
        ok_ttl: float = OK_CACHE_SECONDS,
        fail_ttl: float = FAIL_CACHE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        protocol: str = "mcp",
    ) -> None:
        self._client = client
        self._ok_ttl = ok_ttl
        self._fail_ttl = fail_ttl
        self._clock = clock
        self.protocol = protocol
        self._cache: dict[str, Tool] = {}
        self._expires = 0.0
        self._lock = asyncio.Lock()

    @property
    def prefix(self) -> str:
        return f"{self.protocol}_"

    async def tools(self) -> dict[str, Tool]:
        async with self._lock:
            now = self._clock()
            if now < self._expires:
                return self._cache
            found: dict[str, Tool] = {}
            healthy = True
            for server in self._client.servers():
                try:
                    remotes = await self._client.list_tools(server)
                except OmniGenError as exc:
                    logger.warning("%s server %s skipped: %s", self.protocol, server, exc.message)
                    healthy = False
                    continue
                found.update(to_agent_tools(self._client, server, remotes, self.protocol))
            self._cache = found
            self._expires = now + (self._ok_ttl if healthy else self._fail_ttl)
            return self._cache


async def attach_mcp_tools(engine: AgentEngine, registry: McpToolRegistry) -> None:
    """Put the tools of this registry's protocol after the other tools of the engine.

    Only tools with this registry's own prefix are replaced, so MCP and UTCP tools
    never remove each other, and the order of the tools stays the same after a refresh.
    The engine gets a NEW dict, so a run that is already going keeps the dict it started with.
    """
    new_tools = await registry.tools()
    current = engine.tools
    merged: dict[str, Tool] = {}
    for name, tool in current.items():  # keep the order the tools already have
        if not name.startswith(registry.prefix):
            merged[name] = tool
        elif name in new_tools:
            merged[name] = new_tools[name]
    for name, tool in new_tools.items():
        merged.setdefault(name, tool)
    if merged.keys() != current.keys() or any(merged[n] is not current[n] for n in merged):
        engine.tools = merged


_registry: McpToolRegistry | None = None
_utcp_cache: tuple[str, McpToolRegistry] | None = None


def get_mcp_registry() -> McpToolRegistry:
    """FastAPI dependency. Creates the MCP registry once and reuses it."""
    global _registry
    if _registry is None:
        _registry = McpToolRegistry(get_mcp_client())
    return _registry


def get_utcp_registry() -> McpToolRegistry | None:
    """FastAPI dependency. None (UTCP off) unless OMNIGEN_UTCP_MANUAL_URL is set."""
    global _utcp_cache
    url = os.environ.get(UTCP_URL_ENV, "").strip()
    if not url:
        return None
    if _utcp_cache is None or _utcp_cache[0] != url:
        _utcp_cache = (url, McpToolRegistry(UtcpToolClient.from_url(url), protocol="utcp"))
    return _utcp_cache[1]


async def mcp_tools_dependency(
    mcp_registry: McpToolRegistry = Depends(get_mcp_registry),
    utcp_registry: McpToolRegistry | None = Depends(get_utcp_registry),
    plugin_registry: PluginRegistry = Depends(get_plugin_registry),
) -> None:
    """Router dependency for /agents and /team. It must never break the agents."""
    engine = get_agent_engine()
    for registry in (mcp_registry, utcp_registry, plugin_registry):
        if registry is None:
            continue
        try:
            await attach_mcp_tools(engine, registry)
        except Exception:
            logger.exception("%s tool refresh failed", registry.protocol)