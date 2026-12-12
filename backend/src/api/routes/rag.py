from fastapi import APIRouter, Depends

from src.api.deps import get_current_user
from src.llm.registry import get_provider
from src.models.user import User
from src.rag import service
from src.rag.embedder import Embedder, get_embedder
from src.schemas.chat import ChatMessage
from src.schemas.rag import AskRequest, AskResponse, SourceRead
from src.security.guard import screen_chat

router = APIRouter(prefix="/rag", tags=["RAG"], dependencies=[Depends(get_current_user)])


@router.post("/ask", response_model=AskResponse)
async def ask(
    request: AskRequest,
    current_user: User = Depends(get_current_user),
    embedder: Embedder = Depends(get_embedder),
) -> AskResponse:
    """Non-streaming document Q&A. Use the WebSocket chat (rag=true) for streaming."""
    provider = get_provider(request.provider)
    # Phase 26: the same rate limit and injection check as the chat
    history = screen_chat(
        [ChatMessage(role="user", content=request.question)], current_user.id
    )
    messages, hits = await service.prepare_rag(
        current_user.id, history, embedder, request.doc_ids
    )
    answer = await provider.complete(messages, request.model)
    return AskResponse(
        provider=provider.name,
        answer=answer,
        sources=[SourceRead(**s) for s in service.sources_payload(hits)],
    )