"""Database access for workflows and runs (Phase 30C). Every query is limited to one user.

Sync code (same pattern as src/plugins/service.py); async callers use asyncio.to_thread.
"""

import json
from datetime import datetime, timezone

from sqlalchemy import delete, func, select

from src.core.exceptions import BadRequestError, NotFoundError
from src.db import session as db_session
from src.models.workflow import Workflow, WorkflowRun

MAX_WORKFLOWS_PER_USER = 50
MAX_RUNS_KEPT_PER_USER = 30


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _workflow(row: Workflow) -> dict:
    return {
        "id": row.id, "name": row.name, "description": row.description,
        "spec": row.spec, "updated_at": row.updated_at,
    }


def _run(row: WorkflowRun) -> dict:
    return {
        "id": row.id, "workflow_id": row.workflow_id, "status": row.status,
        "nodes": row.nodes, "outputs": row.outputs, "error": row.error,
        "started_at": row.started_at, "finished_at": row.finished_at,
    }


def _own_workflow(db, user_id: int, workflow_id: int) -> Workflow:
    row = db.get(Workflow, workflow_id)
    if row is None or row.user_id != user_id:
        raise NotFoundError("Workflow not found")
    return row


def _own_run(db, user_id: int, run_id: str) -> WorkflowRun:
    row = db.get(WorkflowRun, run_id)
    if row is None or row.user_id != user_id:
        raise NotFoundError("Run not found")
    return row


def list_workflows(user_id: int) -> list[dict]:
    with db_session.SessionLocal() as db:
        rows = db.scalars(
            select(Workflow).where(Workflow.user_id == user_id)
            .order_by(Workflow.updated_at.desc(), Workflow.id.desc())
        ).all()
        return [_workflow(r) for r in rows]


def get_workflow(user_id: int, workflow_id: int) -> dict:
    with db_session.SessionLocal() as db:
        return _workflow(_own_workflow(db, user_id, workflow_id))


def save_workflow(user_id: int, workflow_id: int | None, name: str, description: str,
                  spec: dict) -> dict:
    """Create (workflow_id None) or replace."""
    with db_session.SessionLocal() as db:
        if workflow_id is None:
            count = db.scalar(
                select(func.count()).select_from(Workflow).where(Workflow.user_id == user_id)
            )
            if count >= MAX_WORKFLOWS_PER_USER:
                raise BadRequestError(
                    f"You already have {MAX_WORKFLOWS_PER_USER} workflows. Delete one first"
                )
            row = Workflow(user_id=user_id)
            db.add(row)
        else:
            row = _own_workflow(db, user_id, workflow_id)
        row.name, row.description, row.spec, row.updated_at = name, description, spec, _now()
        db.commit()
        return _workflow(row)


def delete_workflow(user_id: int, workflow_id: int) -> None:
    with db_session.SessionLocal() as db:
        db.delete(_own_workflow(db, user_id, workflow_id))
        db.commit()


def create_run(user_id: int, run_id: str, workflow_id: int | None, nodes: dict) -> dict:
    with db_session.SessionLocal() as db:
        if workflow_id is not None:
            _own_workflow(db, user_id, workflow_id)
        old = db.scalars(
            select(WorkflowRun.id).where(WorkflowRun.user_id == user_id)
            .order_by(WorkflowRun.started_at.desc())
            .offset(MAX_RUNS_KEPT_PER_USER - 1)
        ).all()
        if old:
            db.execute(delete(WorkflowRun).where(WorkflowRun.id.in_(old)))
        row = WorkflowRun(id=run_id, user_id=user_id, workflow_id=workflow_id, nodes=nodes,
                          outputs={}, error="")
        db.add(row)
        db.commit()
        return _run(row)


def update_run(run_id: str, *, nodes: dict | None = None, status: str | None = None,
               outputs: dict | None = None, error: str | None = None) -> None:
    with db_session.SessionLocal() as db:
        row = db.get(WorkflowRun, run_id)
        if row is None:
            return
        if nodes is not None:
            row.nodes = nodes
        if outputs is not None:
            row.outputs = outputs
        if error is not None:
            row.error = error[:500]
        if status is not None:
            row.status = status
            row.finished_at = _now()
        db.commit()


def get_run(user_id: int, run_id: str) -> dict:
    with db_session.SessionLocal() as db:
        return _run(_own_run(db, user_id, run_id))


def list_runs(user_id: int) -> list[dict]:
    with db_session.SessionLocal() as db:
        rows = db.scalars(
            select(WorkflowRun).where(WorkflowRun.user_id == user_id)
            .order_by(WorkflowRun.started_at.desc())
        ).all()
        return [_run(r) for r in rows]


def delete_run(user_id: int, run_id: str) -> None:
    with db_session.SessionLocal() as db:
        db.delete(_own_run(db, user_id, run_id))
        db.commit()

# ---------- privacy (Phase 34) ----------

def export_all(user_id: int) -> dict:
    """Saved workflows and run history of one user, JSON-safe."""
    data = {"workflows": list_workflows(user_id), "runs": list_runs(user_id)}
    return json.loads(json.dumps(data, default=str))


def running_ids(user_id: int) -> list[str]:
    with db_session.SessionLocal() as db:
        return list(db.scalars(
            select(WorkflowRun.id)
            .where(WorkflowRun.user_id == user_id, WorkflowRun.status == "running")
        ))


def delete_all(user_id: int) -> int:
    """Delete the runs and the workflows. Returns the number of workflows."""
    with db_session.SessionLocal() as db:
        db.execute(delete(WorkflowRun).where(WorkflowRun.user_id == user_id))
        count = db.execute(delete(Workflow).where(Workflow.user_id == user_id)).rowcount
        db.commit()
    return count