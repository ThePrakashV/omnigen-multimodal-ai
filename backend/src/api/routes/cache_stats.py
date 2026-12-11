from fastapi import APIRouter, Depends

from src.api.deps import require_role
from src.cache import cag
from src.models.user import User

router = APIRouter(prefix="/cache", tags=["Cache"])


@router.get("/stats")
async def cache_stats(_admin: User = Depends(require_role("admin"))) -> dict:
    """CAG hit and miss counters. Admin only."""
    return await cag.stats()