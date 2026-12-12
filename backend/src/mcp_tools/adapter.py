import json
import re
from typing import Any

from src.agents.tools import Tool, ToolContext
from src.core.exceptions import BadRequestError
from src.mcp_tools.client import McpClient, RemoteTool
from src.security.mcp_guard import safe_tool_description

MAX_DESCRIPTION_CHARS = 300


def agent_tool_name(server: str, tool: str, protocol: str = "mcp") -> str:
    """Name the agent sees, for example mcp_local_word_count or utcp_omnigen_slugify."""
    return re.sub(r"[^a-zA-Z0-9_]", "_", f"{protocol}_{server}_{tool}")


def build_arguments(schema: dict, text: str) -> dict[str, Any]:
    """Turn the agent's single input string into the arguments the MCP tool expects.

    - one string parameter: the text is that parameter
    - no parameters: empty arguments
    - otherwise: the text must be a JSON object with known keys
    """
    properties = schema.get("properties") or {}
    required = schema.get("required") or []
    text = text.strip()

    if not properties:
        return {}
    if len(properties) == 1:
        (key, spec), = properties.items()
        if isinstance(spec, dict) and spec.get("type") == "string":
            if not text:
                raise BadRequestError("Input is empty")
            return {key: text}

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise BadRequestError("This tool needs a JSON object as input")
    if not isinstance(data, dict):
        raise BadRequestError("This tool needs a JSON object as input")
    unknown = [k for k in data if k not in properties]
    if unknown:
        raise BadRequestError(f"Unknown argument: {', '.join(unknown)}")
    missing = [k for k in required if k not in data]
    if missing:
        raise BadRequestError(f"Missing argument: {', '.join(missing)}")
    return data


def describe(server: str, remote: RemoteTool, protocol: str = "mcp") -> str:
    properties = remote.input_schema.get("properties") or {}
    if len(properties) == 1 and next(iter(properties.values())).get("type") == "string":
        hint = "Input: plain text."
    elif properties:
        hint = f"Input: JSON object with keys {', '.join(properties)}."
    else:
        hint = "Input: any text (ignored)."
    # Phase 26: the description goes into the agent's system prompt, so it is checked
    description = safe_tool_description(remote.description, remote.name)
    text = f"[{protocol.upper()} {server}] {description or remote.name} {hint}"
    return text if len(text) <= MAX_DESCRIPTION_CHARS else text[: MAX_DESCRIPTION_CHARS - 3] + "..."


def _runner(client: McpClient, server: str, remote: RemoteTool):
    async def run(ctx: ToolContext, text: str) -> str:
        arguments = build_arguments(remote.input_schema, text)
        return await client.call_tool(server, remote.name, arguments)

    return run


def to_agent_tools(
    client: McpClient, server: str, remotes: list[RemoteTool], protocol: str = "mcp"
) -> dict[str, Tool]:
    """Wrap MCP or UTCP tools in the same Tool object the Phase 12 agent already uses."""
    return {
        agent_tool_name(server, remote.name, protocol): Tool(
            agent_tool_name(server, remote.name, protocol),
            describe(server, remote, protocol),
            _runner(client, server, remote),
        )
        for remote in remotes
    }