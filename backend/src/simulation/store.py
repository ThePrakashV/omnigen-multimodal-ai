"""Simulation history (Phase 35C). Every query is limited to one user. Sync code."""

import json
import uuid
from datetime import datetime, timezone

from sqlalchemy import delete, select

from src.core.exceptions import NotFoundError
from src.db import session as db_session
from src.models.simulation import SimulationRun

MAX_RUNS_PER_USER = 50


def _run(row: SimulationRun) -> dict:
    return {
        "id": row.id, "status": row.status, "config": row.config, "result": row.result,
        "error": row.error, "created_at": row.created_at, "finished_at": row.finished_at,
    }


def _own(db, user_id: int, run_id: str) -> SimulationRun:
    row = db.get(SimulationRun, run_id)
    if row is None or row.user_id != user_id:
        raise NotFoundError("Simulation not found")
    return row


def create(user_id: int, config: dict) -> dict:
    """The oldest runs make room for new ones."""
    with db_session.SessionLocal() as db:
        old = db.scalars(
            select(SimulationRun.id).where(SimulationRun.user_id == user_id)
            .order_by(SimulationRun.created_at.desc())
            .offset(MAX_RUNS_PER_USER - 1)
        ).all()
        if old:
            db.execute(delete(SimulationRun).where(SimulationRun.id.in_(old)))
        row = SimulationRun(id=uuid.uuid4().hex, user_id=user_id, config=config,
                            result={}, error="")
        db.add(row)
        db.commit()
        return _run(row)


def get(user_id: int, run_id: str) -> dict:
    with db_session.SessionLocal() as db:
        return _run(_own(db, user_id, run_id))


def list_all(user_id: int) -> list[dict]:
    with db_session.SessionLocal() as db:
        rows = db.scalars(
            select(SimulationRun).where(SimulationRun.user_id == user_id)
            .order_by(SimulationRun.created_at.desc())
        ).all()
        return [_run(r) for r in rows]


def finish(run_id: str, status: str, result: dict, error: str = "") -> None:
    with db_session.SessionLocal() as db:
        row = db.get(SimulationRun, run_id)
        if row is None:
            return
        row.status, row.result, row.error = status, result, error[:300]
        row.finished_at = datetime.now(timezone.utc)
        db.commit()


def remove(user_id: int, run_id: str) -> None:
    with db_session.SessionLocal() as db:
        db.delete(_own(db, user_id, run_id))
        db.commit()


# ---------- privacy ----------

def export_all(user_id: int) -> list[dict]:
    return json.loads(json.dumps(list_all(user_id), default=str))


def running_ids(user_id: int) -> list[str]:
    with db_session.SessionLocal() as db:
        return list(db.scalars(
            select(SimulationRun.id)
            .where(SimulationRun.user_id == user_id, SimulationRun.status == "running")
        ))


def delete_all(user_id: int) -> int:
    with db_session.SessionLocal() as db:
        count = db.execute(
            delete(SimulationRun).where(SimulationRun.user_id == user_id)
        ).rowcount
        db.commit()
    return count