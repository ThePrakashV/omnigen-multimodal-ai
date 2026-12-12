from fastapi import APIRouter, Depends

from src.agents.multi import MultiAgentEngine, get_team_engine
from src.api.deps import get_current_user
from src.core.exceptions import BadRequestError
from src.llm.registry import get_provider
from src.mcp_tools.registry import mcp_tools_dependency
from src.models.user import User
from src.rag.embedder import Embedder, get_embedder
from src.realtime.manager import manager
from src.schemas.chat import ChatMessage
from src.schemas.team import TeamRunRequest, TeamRunResponse, TeamStatus
from src.security.guard import screen_chat

router = APIRouter(
    prefix="/team",
    tags=["Multi-Agent"],
    dependencies=[Depends(get_current_user), Depends(mcp_tools_dependency)],
)


@router.get("/status", response_model=TeamStatus)
async def team_status(engine: MultiAgentEngine = Depends(get_team_engine)) -> dict:
    """Shows the team members, the tools and the limits."""
    return engine.describe()


@router.post("/run", response_model=TeamRunResponse)
async def run_team(
    request: TeamRunRequest,
    current_user: User = Depends(get_current_user),
    embedder: Embedder = Depends(get_embedder),
    engine: MultiAgentEngine = Depends(get_team_engine),
) -> TeamRunResponse:
    """Supervisor, researcher and writer work together. Live steps go to the WebSocket."""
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
        max_rounds=request.max_rounds,
        researcher_steps=request.researcher_steps,
    )