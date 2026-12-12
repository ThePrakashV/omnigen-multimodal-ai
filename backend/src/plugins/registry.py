"""Active plugins as agent tools (Phase 29).

Same interface as McpToolRegistry (``prefix`` and ``tools``), so attach_mcp_tools() puts
them next to the built-in, MCP and UTCP tools. Listing tools starts no process: names and
descriptions come from the registered manifest.
"""

import asyncio
import logging

from src.agents.tools import Tool, ToolContext
from src.core.exceptions import OmniGenError
from src.mcp_tools.adapter import agent_tool_name, build_arguments, describe
from src.mcp_tools.client import RemoteTool
from src.plugins import service
from src.plugins.runtime import run_tool
from src.security.tool_policy import set_trusted_plugin_tools

logger = logging.getLogger("omnigen.plugins.registry")

PROTOCOL = "plugin"


def _make_tool(plugin_id: str, spec, content_hash: str) -> Tool:
    name = agent_tool_name(plugin_id, spec.name, PROTOCOL)
    schema = spec.input_schema.model_dump()
    remote = RemoteTool(spec.name, spec.description, schema)

    async def run(ctx: ToolContext, text: str) -> str:
        arguments = build_arguments(schema, text)
        return await run_tool(ctx.user_id, plugin_id, spec.name, arguments, content_hash)

    return Tool(name, describe(plugin_id, remote, PROTOCOL), run)


def load_tools() -> tuple[dict[str, Tool], set[str]]:
    """(all tools of active plugins, names that may run without approval)."""
    tools: dict[str, Tool] = {}
    trusted: set[str] = set()
    for plugin_id in service.enabled_ids():
        try:
            manifest, _folder, content_hash, _config = service.enabled_plugin(plugin_id)
        except OmniGenError as exc:
            logger.warning("Plugin %s skipped: %s", plugin_id, exc.message)
            continue
        for spec in manifest.tools:
            tool = _make_tool(plugin_id, spec, content_hash)
            tools[tool.name] = tool
            if not manifest.needs_approval:
                trusted.add(tool.name)
    return tools, trusted


class PluginRegistry:
    protocol = PROTOCOL
    prefix = f"{PROTOCOL}_"

    async def tools(self) -> dict[str, Tool]:
        try:
            tools, trusted = await asyncio.to_thread(load_tools)
        except Exception:
            # Fail closed: without the database no plugin tool stays available
            logger.exception("Plugins could not be loaded")
            tools, trusted = {}, set()
        set_trusted_plugin_tools(trusted)
        return tools


_registry = PluginRegistry()


def get_plugin_registry() -> PluginRegistry:
    """FastAPI dependency."""
    return _registry