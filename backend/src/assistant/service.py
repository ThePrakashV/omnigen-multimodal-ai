"""Tasks and reminders (Phase 27). Sync code; async callers use asyncio.to_thread.

Every function takes user_id and only ever touches that user's rows. Task text is never
sent to a language model and never written to the logs.
"""

import re
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, func, select, update

from src.assistant import parser
from src.core.exceptions import BadRequestError, NotFoundError
from src.db import session as db_session
from src.models.assistant import AssistantTask
from src.tasks import store as task_store

MAX_OPEN_TASKS = 200
DONE_SHOWN = 20
SPOKEN_LIMIT = 5
# Phase 33: "plan a task to ..." makes a draft in the Task Execution Center. It never runs it.
_PLAN_TASK = re.compile(r"^\s*plan(?: a)? task(?: to)?\s+(?P<goal>.+?)[.!?]?\s*$", re.IGNORECASE)


def _utc(value: datetime | None) -> datetime | None:
    """SQLite gives naive values back; everything stored is UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _to_dict(row: AssistantTask) -> dict:
    return {
        "id": row.id,
        "title": row.title,
        "due_at": _utc(row.due_at),
        "done": row.done,
        "notified": row.notified,
        "created_at": _utc(row.created_at),
    }


def add_task(user_id: int, title: str, due_at: datetime | None = None) -> dict:
    with db_session.SessionLocal() as db:
        open_count = db.scalar(
            select(func.count())
            .select_from(AssistantTask)
            .where(AssistantTask.user_id == user_id, AssistantTask.done.is_(False))
        )
        if open_count >= MAX_OPEN_TASKS:
            raise BadRequestError(f"You already have {MAX_OPEN_TASKS} open tasks")
        row = AssistantTask(user_id=user_id, title=title, due_at=_utc(due_at))
        db.add(row)
        db.commit()
        db.refresh(row)
        return _to_dict(row)


def open_tasks(user_id: int) -> list[dict]:
    """Timed tasks first (earliest first), then the others (oldest first)."""
    with db_session.SessionLocal() as db:
        rows = db.scalars(
            select(AssistantTask)
            .where(AssistantTask.user_id == user_id, AssistantTask.done.is_(False))
            .order_by(AssistantTask.id)
        ).all()
        items = [_to_dict(row) for row in rows]
    far = datetime.max.replace(tzinfo=timezone.utc)
    return sorted(items, key=lambda t: (t["due_at"] or far, t["id"]))


def list_tasks(user_id: int) -> list[dict]:
    with db_session.SessionLocal() as db:
        done = db.scalars(
            select(AssistantTask)
            .where(AssistantTask.user_id == user_id, AssistantTask.done.is_(True))
            .order_by(AssistantTask.id.desc())
            .limit(DONE_SHOWN)
        ).all()
        done_items = [_to_dict(row) for row in done]
    return open_tasks(user_id) + done_items


def _own_row(db, user_id: int, task_id: int) -> AssistantTask:
    row = db.scalar(
        select(AssistantTask).where(
            AssistantTask.id == task_id, AssistantTask.user_id == user_id
        )
    )
    if row is None:
        raise NotFoundError("Task not found")
    return row


def set_done(user_id: int, task_id: int, done: bool) -> dict:
    with db_session.SessionLocal() as db:
        row = _own_row(db, user_id, task_id)
        row.done = done
        db.commit()
        db.refresh(row)
        return _to_dict(row)


def delete_task(user_id: int, task_id: int) -> None:
    with db_session.SessionLocal() as db:
        db.delete(_own_row(db, user_id, task_id))
        db.commit()


def claim_due(user_id: int, now: datetime | None = None) -> list[dict]:
    """Reminders that are due and not shown yet. Each one is returned only once."""
    now = _utc(now or datetime.now(timezone.utc))
    claimed = []
    with db_session.SessionLocal() as db:
        rows = db.scalars(
            select(AssistantTask).where(
                AssistantTask.user_id == user_id,
                AssistantTask.done.is_(False),
                AssistantTask.notified.is_(False),
                AssistantTask.due_at.is_not(None),
                AssistantTask.due_at <= now,
            )
        ).all()
        for row in rows:
            # Conditional update: of two open tabs only one gets the reminder
            result = db.execute(
                update(AssistantTask)
                .where(AssistantTask.id == row.id, AssistantTask.notified.is_(False))
                .values(notified=True)
                .execution_options(synchronize_session=False)
            )
            if result.rowcount:
                claimed.append({**_to_dict(row), "notified": True})
        db.commit()
    return claimed


def export_all(user_id: int) -> list[dict]:
    with db_session.SessionLocal() as db:
        rows = db.scalars(
            select(AssistantTask)
            .where(AssistantTask.user_id == user_id)
            .order_by(AssistantTask.id)
        ).all()
        return [_to_dict(row) for row in rows]


def delete_all(user_id: int) -> int:
    with db_session.SessionLocal() as db:
        count = db.execute(
            delete(AssistantTask).where(AssistantTask.user_id == user_id)
        ).rowcount
        db.commit()
    return count


# ---------- spoken replies ----------

def _when(due: datetime, now: datetime) -> str:
    local = due.astimezone(now.tzinfo)
    clock = local.strftime("%I:%M %p").lstrip("0")
    if local.date() == now.date():
        return f"today at {clock}"
    if local.date() == now.date() + timedelta(days=1):
        return f"tomorrow at {clock}"
    return f"on {local.day} {local.strftime('%B')} at {clock}"


def _line(task: dict, now: datetime) -> str:
    when = f", {_when(task['due_at'], now)}" if task["due_at"] else ""
    return f"Task {task['id']}: {task['title']}{when}."


def _lines(tasks: list[dict], now: datetime) -> str:
    text = " ".join(_line(task, now) for task in tasks[:SPOKEN_LIMIT])
    more = len(tasks) - SPOKEN_LIMIT
    return f"{text} And {more} more on the screen." if more > 0 else text


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def _brief(user_id: int, now: datetime) -> str:
    tasks = open_tasks(user_id)
    overdue = [t for t in tasks if t["due_at"] and t["due_at"] <= now]
    today = [
        t for t in tasks
        if t["due_at"] and t["due_at"] > now and t["due_at"].astimezone(now.tzinfo).date() == now.date()
    ]
    undated = [t for t in tasks if not t["due_at"]]
    parts = [f"Today is {now.strftime('%A')}, {now.day} {now.strftime('%B')}."]
    if overdue:
        parts.append(f"Overdue: {_lines(overdue, now)}")
    parts.append(f"Later today: {_lines(today, now)}" if today else "Nothing else is timed for today.")
    if undated:
        parts.append(f"You also have {_count(len(undated), 'task')} without a time.")
    return " ".join(parts)


def run_command(user_id: int, text: str, now: datetime) -> str | None:
    """Run a task command and return the reply, or None if the text is not one."""
    if match := _PLAN_TASK.match(text):
        try:
            task_store.create(user_id, match["goal"][:1000], {"steps": []})
        except BadRequestError as exc:
            return f"{exc.message}."
        return "I made a task draft. Open the Tasks page to check the plan and run it."
    command = parser.parse(text, now)
    if command is None:
        return None
    if command.kind == parser.ASK:
        return command.message
    if command.kind == parser.LIST:
        tasks = open_tasks(user_id)
        if not tasks:
            return "You have no open tasks."
        return f"You have {_count(len(tasks), 'open task')}. {_lines(tasks, now)}"
    if command.kind == parser.BRIEF:
        return _brief(user_id, now)
    try:
        if command.kind == parser.DONE:
            task = set_done(user_id, command.task_id, True)
            return f"Done: {task['title']}."
        if command.kind == parser.DELETE:
            delete_task(user_id, command.task_id)
            return f"Deleted task {command.task_id}."
        task = add_task(user_id, command.title, command.due_at)
    except (BadRequestError, NotFoundError) as exc:
        return f"{exc.message}."
    if task["due_at"]:
        return f"Okay, I will remind you {_when(task['due_at'], now)}: {task['title']}."
    return f"Added task {task['id']}: {task['title']}. It has no reminder time."