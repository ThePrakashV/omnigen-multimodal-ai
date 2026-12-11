from fastapi import APIRouter, Depends

from src.api.deps import require_role
from src.models.user import User
from src.monitoring.overview import build_overview

router = APIRouter(prefix="/admin", tags=["Admin"])


@router.get("/overview")
async def admin_overview(_admin: User = Depends(require_role("admin"))) -> dict:
    """Service health, uptime, WebSocket and image job counts. Admin only."""
    return await build_overview()