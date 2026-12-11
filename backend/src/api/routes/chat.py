from fastapi import APIRouter, Depends

from src.api.deps import get_current_user
from src.core.config import get_settings
from src.llm.registry import all_providers, get_provider
from src.models.user import User
from src.schemas.chat import ChatRequest, ChatResponse
from src.security.guard import screen_chat

# Every chat endpoint needs a logged-in user (JWT from Phase 2)
router = APIRouter(
    prefix="/chat", tags=["Chat"], dependencies=[Depends(get_current_user)]
)


@router.get("/providers")
async def list_providers() -> dict:
    """Which LLM providers are enabled, and is the local Ollama reachable?"""
    items = []
    for name, provider in all_providers().items():
        enabled = provider.is_configured()
        reachable = await provider.health() if enabled else None
        items.append({"name": name, "enabled": enabled, "reachable": reachable})
    return {"default": get_settings().default_llm_provider, "providers": items}


@router.post("/complete", response_model=ChatResponse)
async def complete(
    request: ChatRequest, current_user: User = Depends(get_current_user)
) -> ChatResponse:
    """Non-streaming chat: waits for the full answer. Use the WebSocket for streaming."""
    # Phase 26: rate limit, size limit, client "system" role, prompt-injection rules
    messages = screen_chat(request.messages, current_user.id)
    provider = get_provider(request.provider)
    content = await provider.complete(messages, request.model)
    return ChatResponse(provider=provider.name, content=content)