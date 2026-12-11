from fastapi import APIRouter, Depends, Query

from src.api.deps import get_current_user
from src.memory import long_term
from src.models.user import User
from src.rag.embedder import Embedder, get_embedder
from src.schemas.memory import MemoryCreate, MemoryHit, MemoryRead

router = APIRouter(prefix="/memories", tags=["Memories"])


@router.post("", response_model=MemoryRead, status_code=201)
async def create_memory(
    payload: MemoryCreate,
    current_user: User = Depends(get_current_user),
    embedder: Embedder = Depends(get_embedder),
) -> dict:
    return await long_term.add_memory(
        current_user.id, payload.kind, payload.content, embedder
    )


@router.get("", response_model=list[MemoryRead])
async def list_memories(current_user: User = Depends(get_current_user)) -> list[dict]:
    return await long_term.list_memories(current_user.id)


@router.get("/search", response_model=list[MemoryHit])
async def search_memories(
    q: str = Query(min_length=1, max_length=1000),
    current_user: User = Depends(get_current_user),
    embedder: Embedder = Depends(get_embedder),
) -> list[dict]:
    """Shows what semantic recall would return for this text (useful for testing)."""
    return await long_term.recall(current_user.id, q, embedder)


@router.delete("/{memory_id}", status_code=204)
async def delete_memory(
    memory_id: int, current_user: User = Depends(get_current_user)
) -> None:
    await long_term.delete_memory(current_user.id, memory_id)