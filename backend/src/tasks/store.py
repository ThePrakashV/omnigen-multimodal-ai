"""Database access for tasks (Phase 33A). Every query is limited to one user.

Sync code (same pattern as src/workflows/store.py); async callers use asyncio.to_thread.
"""

import json
import uuid
from datetime import datetime, timezone

from sqlalchemy import delete, select

from src.core.exceptions import BadRequestError, NotFoundError
from src.db import session as db_session
from src.models.task import TaskRun

MAX_TASKS_PER_USER = 30
FINISHED = ("done", "failed", "cancelled", "interrupted")


def _task(row: TaskRun) -> dict:
    steps = row.steps or {}
    return {
        "id": row.id,
        "goal": row.goal,
        "status": row.status,
        "plan": row.plan,
        "steps": steps,
        # True only when every step of a finished task passed a real check
        "verified": row.status == "done"
        and all(s.get("verdict") == "verified" for s in steps.values()),
        "error": row.error,
        "created_at": row.created_at,
        "finished_at": row.finished_at,
    }


def _own(db, user_id: int, task_id: str) -> TaskRun:
    row = db.get(TaskRun, task_id)
    if row is None or row.user_id != user_id:
        raise NotFoundError("Task not found")
    return row


def create(user_id: int, goal: str, plan: dict) -> dict:
    """A new draft. The oldest finished tasks make room for it."""
    with db_session.SessionLocal() as db:
        rows = db.scalars(
            select(TaskRun).where(TaskRun.user_id == user_id)
            .order_by(TaskRun.created_at.desc())
        ).all()
        extra = len(rows) - (MAX_TASKS_PER_USER - 1)
        if extra > 0:
            old = [r for r in reversed(rows) if r.status in FINISHED][:extra]
            if len(old) < extra:
                raise BadRequestError(
                    f"You already have {MAX_TASKS_PER_USER} tasks. Delete one first"
                )
            for row in old:
                db.delete(row)
        row = TaskRun(id=uuid.uuid4().hex, user_id=user_id, goal=goal, plan=plan,
                      steps={}, error="")
        db.add(row)
        db.commit()
        return _task(row)


def get(user_id: int, task_id: str) -> dict:
    with db_session.SessionLocal() as db:
        return _task(_own(db, user_id, task_id))


def list_all(user_id: int) -> list[dict]:
    with db_session.SessionLocal() as db:
        rows = db.scalars(
            select(TaskRun).where(TaskRun.user_id == user_id)
            .order_by(TaskRun.created_at.desc())
        ).all()
        return [_task(r) for r in rows]


def set_plan(user_id: int, task_id: str, plan: dict) -> dict:
    """A changed plan is a draft again and forgets the old results."""
    with db_session.SessionLocal() as db:
        row = _own(db, user_id, task_id)
        row.plan, row.steps, row.status = plan, {}, "draft"
        row.error, row.finished_at = "", None
        db.commit()
        return _task(row)


def update(task_id: str, *, status: str | None = None, steps: dict | None = None,
           error: str | None = None) -> None:
    with db_session.SessionLocal() as db:
        row = db.get(TaskRun, task_id)
        if row is None:
            return
        if steps is not None:
            row.steps = steps
        if error is not None:
            row.error = error[:500]
        if status is not None:
            row.status = status
            row.finished_at = datetime.now(timezone.utc) if status in FINISHED else None
        db.commit()


def remove(user_id: int, task_id: str) -> None:
    with db_session.SessionLocal() as db:
        db.delete(_own(db, user_id, task_id))
        db.commit()


# ---------- privacy ----------

def export_all(user_id: int) -> list[dict]:
    return json.loads(json.dumps(list_all(user_id), default=str))


def running_ids(user_id: int) -> list[str]:
    with db_session.SessionLocal() as db:
        return list(db.scalars(
            select(TaskRun.id)
            .where(TaskRun.user_id == user_id, TaskRun.status == "running")
        ))


def delete_all(user_id: int) -> int:
    with db_session.SessionLocal() as db:
        count = db.execute(delete(TaskRun).where(TaskRun.user_id == user_id)).rowcount
        db.commit()
    return count