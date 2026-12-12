"""Knowledge graph API (Phase 32B): extract facts, review them, delete them."""

import asyncio
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Path, Query

from src.api.deps import get_current_user
from src.core.exceptions import NotFoundError
from src.knowledge import service, store
from src.knowledge.extractor import FactExtractor, get_extractor
from src.models.user import User
from src.schemas.knowledge import (
    ExtractRequest,
    FactList,
    FactRead,
    FactStatus,
    JobStatus,
)

router = APIRouter(
    prefix="/knowledge", tags=["Knowledge Graph"], dependencies=[Depends(get_current_user)]
)

FactId = Annotated[int, Path(ge=1, le=2_000_000_000)]


@router.post("/extract", response_model=JobStatus, status_code=202)
async def extract(
    request: ExtractRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    extractor: FactExtractor = Depends(get_extractor),
) -> dict:
    """Start reading your memories or one document. Ask /knowledge/extract/status for progress."""
    passages = await service.start_job(
        current_user.id, request.source_type, request.source_id, request.offset
    )
    started = service.job_status(current_user.id)
    background_tasks.add_task(
        service.run_job, current_user.id, request.source_type, passages, extractor
    )
    return started


@router.get("/extract/status", response_model=JobStatus)
async def extract_status(current_user: User = Depends(get_current_user)) -> dict:
    return service.job_status(current_user.id)


@router.get("/facts", response_model=FactList)
async def list_facts(
    status: FactStatus | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
    current_user: User = Depends(get_current_user),
) -> dict:
    items, total = await asyncio.to_thread(
        store.list_facts, current_user.id, status, limit, offset
    )
    return {"items": items, "total": total}


async def _set_status(user_id: int, fact_id: int, status: str) -> dict:
    fact = await asyncio.to_thread(store.set_status, user_id, fact_id, status)
    if fact is None:
        # Unknown or somebody else's: always the same answer
        raise NotFoundError("Fact not found")
    return fact


@router.post("/facts/{fact_id}/approve", response_model=FactRead)
async def approve(fact_id: FactId, current_user: User = Depends(get_current_user)) -> dict:
    return await _set_status(current_user.id, fact_id, store.STATUS_APPROVED)


@router.post("/facts/{fact_id}/reject", response_model=FactRead)
async def reject(fact_id: FactId, current_user: User = Depends(get_current_user)) -> dict:
    return await _set_status(current_user.id, fact_id, store.STATUS_REJECTED)


@router.delete("/facts/{fact_id}", status_code=204)
async def delete(fact_id: FactId, current_user: User = Depends(get_current_user)) -> None:
    if not await asyncio.to_thread(store.delete_fact, current_user.id, fact_id):
        raise NotFoundError("Fact not found")