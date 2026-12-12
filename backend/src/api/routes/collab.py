from fastapi import APIRouter, Depends

from src.api.deps import get_current_user
from src.collab.engine import (
    MAX_COMPARE,
    TIMEOUT_SECONDS,
    CollabEngine,
    Participant,
    get_collab_engine,
)
from src.core.config import get_settings
from src.core.exceptions import BadRequestError
from src.llm.registry import all_providers, get_provider
from src.models.user import User
from src.schemas.chat import ChatMessage
from src.schemas.collab import CollabRequest, CollabResponse, CollabStatus, ModelChoice
from src.security.guard import screen_chat

router = APIRouter(
    prefix="/collab",
    tags=["Multi-Model"],
    dependencies=[Depends(get_current_user)],
)


def _configured_model(provider: str) -> str:
    """The model from .env (ollama_model, openai_model, ...)."""
    return getattr(get_settings(), f"{provider}_model", "")


def _resolve(choice: ModelChoice) -> Participant:
    provider = get_provider(choice.provider)
    configured = _configured_model(provider.name)
    model = (choice.model or "").strip() or configured
    if not model:
        raise BadRequestError(f"No model is set for '{provider.name}'")
    # A paid API is only used with the model the owner put in .env
    if provider.name != "ollama" and model != configured:
        raise BadRequestError(f"'{provider.name}' can only use the model set in .env")
    # The model is always explicit, so Ollama never switches to its fallback model
    return Participant(provider=provider, model=model)


@router.get("/status", response_model=CollabStatus)
async def collab_status() -> dict:
    """Models that can take part: installed Ollama models and enabled cloud providers."""
    models = []
    reachable = False
    for name, provider in all_providers().items():
        if not provider.is_configured():
            continue
        if name == "ollama":
            installed = await provider.list_models()
            reachable = installed is not None
            models += [{"provider": name, "model": m, "local": True} for m in installed or []]
        else:
            models.append({"provider": name, "model": _configured_model(name), "local": False})
    return {
        "models": models,
        "ollama_reachable": reachable,
        "max_compare": MAX_COMPARE,
        "timeout_seconds": TIMEOUT_SECONDS,
    }


@router.post("/run", response_model=CollabResponse)
async def run_collab(
    request: CollabRequest,
    current_user: User = Depends(get_current_user),
    engine: CollabEngine = Depends(get_collab_engine),
) -> CollabResponse:
    """Two or three models work on one question, one after another."""
    question = request.question.strip()
    if not question:
        raise BadRequestError("Question is empty")
    if request.mode == "review" and len(request.participants) != 2:
        raise BadRequestError("Review needs exactly 2 models: a writer and a reviewer")
    # Phase 26: the same rate limit and injection check as the chat
    question = screen_chat([ChatMessage(role="user", content=question)], current_user.id)[-1].content

    participants = [_resolve(choice) for choice in request.participants]
    if len({(p.provider.name, p.model) for p in participants}) != len(participants):
        raise BadRequestError("Choose different models")

    return await engine.run(
        user_id=current_user.id,
        mode=request.mode,
        question=question,
        participants=participants,
    )