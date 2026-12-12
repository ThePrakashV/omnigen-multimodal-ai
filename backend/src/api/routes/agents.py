from fastapi import APIRouter, Depends

from src.agents.graph import AgentEngine, get_agent_engine
from src.api.deps import get_current_user
from src.core.exceptions import BadRequestError
from src.llm.registry import get_provider
from src.mcp_tools.registry import mcp_tools_dependency
from src.models.user import User
from src.rag.embedder import Embedder, get_embedder
from src.realtime.manager import manager
from src.schemas.chat import ChatMessage
from src.schemas.agents import AgentRunRequest, AgentRunResponse, AgentStatus
from src.security.guard import screen_chat

router = APIRouter(
    prefix="/agents",
    tags=["Agents"],
    dependencies=[Depends(get_current_user), Depends(mcp_tools_dependency)],
)


@router.get("/status", response_model=AgentStatus)
async def agent_status(engine: AgentEngine = Depends(get_agent_engine)) -> dict:
    """Shows the tools the agent can use and its limits."""
    return engine.describe()


@router.post("/run", response_model=AgentRunResponse)
async def run_agent(
    request: AgentRunRequest,
    current_user: User = Depends(get_current_user),
    embedder: Embedder = Depends(get_embedder),
    engine: AgentEngine = Depends(get_agent_engine),
) -> AgentRunResponse:
    """Run the agent loop (think, tool, observe, answer). Live steps go to the WebSocket."""
    question = request.question.strip()
    if not question:
        raise BadRequestError("Question is empty")
    # Phase 26: the same rate limit and injection check as the chat
    question = screen_chat([ChatMessage(role="user", content=question)], current_user.id)[-1].content
    provider = get_provider(request.provider)

    async def emit(frame: dict) -> None:
        await manager.send_to_user(str(current_user.id), frame)

    return await engine.run(
        user_id=current_user.id,
        question=question,
        provider=provider,
        model=request.model,
        embedder=embedder,
        emit=emit,
        max_steps=request.max_steps,
        tool_names=request.tools,
    )