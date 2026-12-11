import logging
import time

from fastapi import APIRouter, Depends

from src.api.deps import get_current_user
from src.core.exceptions import OmniGenError
from src.mcp_tools.adapter import agent_tool_name
from src.mcp_tools.client import CALL_TIMEOUT_SECONDS, McpClient, get_mcp_client
from src.schemas.mcp import (
    McpCallRequest,
    McpCallResponse,
    McpServerInfo,
    McpStatus,
    McpToolInfo,
)

logger = logging.getLogger("omnigen.mcp.api")

router = APIRouter(prefix="/mcp", tags=["MCP"], dependencies=[Depends(get_current_user)])


@router.get("/status", response_model=McpStatus)
async def mcp_status(client: McpClient = Depends(get_mcp_client)) -> McpStatus:
    """Lists the MCP servers and their allowed tools. A broken server does not fail the call."""
    servers: list[McpServerInfo] = []
    for name in client.servers():
        try:
            remotes = await client.list_tools(name)
        except OmniGenError as exc:
            servers.append(McpServerInfo(name=name, available=False, error=exc.message))
            continue
        servers.append(
            McpServerInfo(
                name=name,
                available=True,
                tools=[
                    McpToolInfo(
                        name=r.name,
                        agent_name=agent_tool_name(name, r.name),
                        description=r.description,
                    )
                    for r in remotes
                ],
            )
        )
    return McpStatus(servers=servers, call_timeout_seconds=CALL_TIMEOUT_SECONDS)


@router.post("/call", response_model=McpCallResponse)
async def mcp_call(
    request: McpCallRequest, client: McpClient = Depends(get_mcp_client)
) -> McpCallResponse:
    """Call one allowed MCP tool directly (for testing without the agent)."""
    started = time.perf_counter()
    output = await client.call_tool(request.server, request.tool, request.arguments)
    return McpCallResponse(
        server=request.server,
        tool=request.tool,
        output=output,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
    )