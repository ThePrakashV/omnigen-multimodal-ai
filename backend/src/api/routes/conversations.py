from fastapi import APIRouter, Depends

from src.api.deps import get_current_user
from src.memory import short_term
from src.models.user import User
from src.schemas.memory import ConversationRead

router = APIRouter(prefix="/conversations", tags=["Conversations"])


@router.get("/{conversation_id}/messages", response_model=ConversationRead)
async def get_conversation(
    conversation_id: str, current_user: User = Depends(get_current_user)
) -> dict:
    """Stored short-term history of one conversation (empty list if none or expired)."""
    cid = short_term.validate_conversation_id(conversation_id)
    messages = await short_term.load_messages(str(current_user.id), cid, strict=True)
    return {"conversation_id": cid, "messages": messages}


@router.delete("/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: str, current_user: User = Depends(get_current_user)
) -> None:
    cid = short_term.validate_conversation_id(conversation_id)
    await short_term.clear_messages(str(current_user.id), cid, strict=True)