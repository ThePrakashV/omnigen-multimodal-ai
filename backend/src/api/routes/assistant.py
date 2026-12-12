"""Personal assistant: tasks, reminders and short task commands (Phase 27)."""

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Response

from src.api.deps import get_current_user
from src.assistant import service
from src.models.user import User
from src.schemas.assistant import (
    CommandRequest,
    CommandResponse,
    TaskCreate,
    TaskRead,
    TaskUpdate,
)

router = APIRouter(prefix="/assistant", tags=["Assistant"])

TaskId = Annotated[int, Path(ge=1, le=2_147_483_647)]


@router.get("/tasks", response_model=list[TaskRead])
async def list_tasks(user: User = Depends(get_current_user)) -> list[dict]:
    """My open tasks, then my latest finished ones."""
    return await asyncio.to_thread(service.list_tasks, user.id)


@router.post("/tasks", response_model=TaskRead, status_code=201)
async def create_task(body: TaskCreate, user: User = Depends(get_current_user)) -> dict:
    return await asyncio.to_thread(service.add_task, user.id, body.title, body.due_at)


@router.patch("/tasks/{task_id}", response_model=TaskRead)
async def update_task(
    task_id: TaskId, body: TaskUpdate, user: User = Depends(get_current_user)
) -> dict:
    return await asyncio.to_thread(service.set_done, user.id, task_id, body.done)


@router.delete("/tasks/{task_id}", status_code=204)
async def remove_task(task_id: TaskId, user: User = Depends(get_current_user)) -> Response:
    await asyncio.to_thread(service.delete_task, user.id, task_id)
    return Response(status_code=204)


@router.post("/reminders/due", response_model=list[TaskRead])
async def due_reminders(user: User = Depends(get_current_user)) -> list[dict]:
    """Reminders that became due. Each one is returned only once."""
    return await asyncio.to_thread(service.claim_due, user.id)


@router.post("/command", response_model=CommandResponse)
async def run_command(
    body: CommandRequest, user: User = Depends(get_current_user)
) -> CommandResponse:
    now = datetime.now(timezone(timedelta(minutes=body.tz_offset_minutes)))
    reply = await asyncio.to_thread(service.run_command, user.id, body.text, now)
    return CommandResponse(handled=reply is not None, reply=reply or "")