"""Run one plugin tool (Phase 29), through the MCP and UTCP clients that already exist.

Limits: 30 s per call and 5000 characters of output (from those clients), 2 plugin calls
at the same time, 30 calls per user per minute. There is no memory or CPU limit.
"""

import asyncio
import logging
import sys
import time
from typing import Any

from src.core.exceptions import BadRequestError, ConflictError, OmniGenError
from src.mcp_tools.client import McpClient, ServerSpec, StdioMcpClient
from src.plugins import service
from src.plugins.manifest import ENTRY_FILE, PluginManifest, ToolSpec, value_matches
from src.security.ratelimit import SlidingWindowLimiter
from src.utcp_tools.client import ManualSpec, UtcpToolClient

logger = logging.getLogger("omnigen.plugins.runtime")

MAX_PARALLEL_PLUGIN_CALLS = 2
call_limiter = SlidingWindowLimiter(30, 60.0)
_running = 0


class CheckedUtcpClient(UtcpToolClient):
    """A manual is data from outside: every tool in it must call an allowed host."""

    async def _open(self, spec: ManualSpec):
        client = await super()._open(spec)
        try:
            for tool in await client.search_tools(spec.name, limit=100):
                template = tool.tool_call_template
                if (
                    getattr(template, "call_template_type", "") != "http"
                    or getattr(template, "auth", None) is not None
                ):
                    raise BadRequestError("The manual has a tool type that is not allowed")
                service.check_url(getattr(template, "url", ""))
        except BaseException:
            await client.close()
            raise
        return client


def build_client(manifest: PluginManifest, folder: str) -> McpClient:
    allowed = frozenset(tool.name for tool in manifest.tools)
    if manifest.type == "utcp_http":
        return CheckedUtcpClient(
            {manifest.id: ManualSpec(manifest.id, manifest.manual_url, allowed)}
        )
    path = service.plugins_dir().resolve() / folder
    spec = ServerSpec(
        name=manifest.id,
        command=sys.executable,
        # -E: ignore PYTHON* variables, -P: no imports from the folder, -B: no .pyc files.
        # The child gets no backend environment variables, but it is NOT a sandbox.
        args=("-E", "-P", "-B", str(path / ENTRY_FILE)),
        allowed_tools=allowed,
        cwd=path,
    )
    return StdioMcpClient({manifest.id: spec})


def check_arguments(tool: ToolSpec, arguments: dict[str, Any]) -> None:
    fields = tool.input_schema.properties
    for key, value in arguments.items():
        if key not in fields:
            raise BadRequestError(f"Unknown argument: {key}")
        if not value_matches(value, fields[key].type):
            raise BadRequestError(f"'{key}' must be a {fields[key].type}")
    missing = [k for k in tool.input_schema.required if k not in arguments]
    if missing:
        raise BadRequestError(f"Missing argument: {', '.join(missing)}")


def clean_output(text: str) -> str:
    """Remove control characters (the length is already limited by the client)."""
    return "".join(c for c in text if c in "\n\t" or c.isprintable()).strip() or "(empty result)"


async def run_tool(
    user_id: int,
    plugin_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    expected_hash: str | None = None,
) -> str:
    """Check everything again at call time, run the tool, audit the result (not the data)."""
    global _running
    manifest, folder, content_hash, config = await asyncio.to_thread(
        service.enabled_plugin, plugin_id
    )
    if expected_hash is not None and content_hash != expected_hash:
        raise ConflictError("The plugin was changed during this run. Start again")
    tool = next((t for t in manifest.tools if t.name == tool_name), None)
    if tool is None:
        raise BadRequestError("Unknown plugin tool")
    check_arguments(tool, arguments)
    decision = call_limiter.allow(str(user_id))
    if not decision.allowed:
        raise ConflictError(
            f"Too many plugin calls. Try again in {decision.retry_after_seconds} s"
        )
    if _running >= MAX_PARALLEL_PLUGIN_CALLS:
        raise ConflictError("Other plugin calls are running. Try again in a moment")

    _running += 1
    started = time.perf_counter()
    status = "error"
    try:
        full = {**arguments, **{key: config[key] for key in tool.config_keys}}
        client = build_client(manifest, folder)
        output = clean_output(await client.call_tool(plugin_id, tool_name, full))
        status = "ok"
        return output
    except OmniGenError:
        raise
    except Exception:
        logger.exception("Plugin %s failed", plugin_id)
        raise BadRequestError("The plugin failed")
    finally:
        _running -= 1
        ms = int((time.perf_counter() - started) * 1000)
        await asyncio.to_thread(
            service.audit, user_id, "call", plugin_id,
            f"tool={tool_name} status={status} ms={ms}",
        )