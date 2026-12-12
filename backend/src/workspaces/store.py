"""Shared workspaces (Phase 36). Sync code; async callers use asyncio.to_thread.

Every function takes the calling user_id and checks membership first. A workspace the
caller is not a member of answers "not found", the same as one that does not exist.
Items are copies: nothing here gives access to another user's own data.
"""

import json
from datetime import datetime, timezone

from pydantic import ValidationError
from sqlalchemy import delete, func, select, update

from src.core.exceptions import (
    BadRequestError,
    ConflictError,
    ForbiddenError,
    NotFoundError,
)
from src.db import session as db_session
from src.models.user import User
from src.models.workspace import (
    Workspace,
    WorkspaceActivity,
    WorkspaceItem,
    WorkspaceMember,
)
from src.schemas.reasoning import RulesRunRequest
from src.schemas.workspaces import MAX_BODY_CHARS, pretty

OWNER, EDITOR, VIEWER = "owner", "editor", "viewer"
CAN_WRITE = (OWNER, EDITOR)

MAX_OWNED = 10
MAX_MEMBERS = 20
MAX_ITEMS = 100
MAX_ACTIVITY = 200
ACTIVITY_SHOWN = 30


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _role(db, user_id: int, workspace_id: int, *allowed: str) -> str:
    """The caller's role. Raises if not a member, or the role is not one of `allowed`."""
    role = db.scalar(
        select(WorkspaceMember.role).where(
            WorkspaceMember.workspace_id == workspace_id,
            WorkspaceMember.user_id == user_id,
        )
    )
    if role is None:
        raise NotFoundError("Workspace not found")
    if allowed and role not in allowed:
        raise ForbiddenError("Your role in this workspace does not allow that")
    return role


def _log(db, workspace_id: int, user_id: int, action: str, detail: str = "") -> None:
    db.add(WorkspaceActivity(
        workspace_id=workspace_id, user_id=user_id, action=action, detail=detail[:200]
    ))
    db.flush()
    old = db.scalars(
        select(WorkspaceActivity.id)
        .where(WorkspaceActivity.workspace_id == workspace_id)
        .order_by(WorkspaceActivity.id.desc())
        .offset(MAX_ACTIVITY)
    ).all()
    if old:
        db.execute(delete(WorkspaceActivity).where(WorkspaceActivity.id.in_(old)))


def _names(db, user_ids: set[int]) -> dict[int, User]:
    if not user_ids:
        return {}
    return {u.id: u for u in db.scalars(select(User).where(User.id.in_(user_ids)))}


def _name(users: dict[int, User], user_id: int) -> str:
    return users[user_id].full_name if user_id in users else f"user {user_id}"


def _item(row: WorkspaceItem, users: dict[int, User]) -> dict:
    body = row.body or {}
    text = body.get("text", "") if row.kind == "note" else pretty(body)
    return {
        "id": row.id, "kind": row.kind, "title": row.title, "text": text,
        "version": row.version, "author_id": row.author_id,
        "author": _name(users, row.author_id), "updated_at": row.updated_at,
    }


def _body(kind: str, text: str) -> dict:
    """What is stored for a typed item. Rule sets must fit the /reasoning format."""
    if kind == "note":
        return {"text": text}
    try:
        data = json.loads(text)
        RulesRunRequest.model_validate(data)
    except (json.JSONDecodeError, ValidationError, RecursionError):
        raise BadRequestError(
            'A rule set must be JSON like {"rules": [{"name", "if_all", "then"}], "facts": []}'
        ) from None
    return data


# ---------- workspaces ----------

def create(user_id: int, name: str) -> dict:
    with db_session.SessionLocal() as db:
        owned = db.scalar(
            select(func.count()).select_from(Workspace).where(Workspace.owner_id == user_id)
        )
        if owned >= MAX_OWNED:
            raise BadRequestError(f"You already own {MAX_OWNED} workspaces. Delete one first")
        row = Workspace(owner_id=user_id, name=name)
        db.add(row)
        db.flush()
        db.add(WorkspaceMember(workspace_id=row.id, user_id=user_id, role=OWNER))
        _log(db, row.id, user_id, "workspace_created", name)
        db.commit()
        return {"id": row.id, "name": row.name, "role": OWNER, "created_at": row.created_at}


def list_mine(user_id: int) -> list[dict]:
    with db_session.SessionLocal() as db:
        rows = db.execute(
            select(Workspace, WorkspaceMember.role)
            .join(WorkspaceMember, WorkspaceMember.workspace_id == Workspace.id)
            .where(WorkspaceMember.user_id == user_id)
            .order_by(Workspace.id)
        ).all()
        return [
            {"id": w.id, "name": w.name, "role": role, "created_at": w.created_at}
            for w, role in rows
        ]


def detail(user_id: int, workspace_id: int) -> dict:
    with db_session.SessionLocal() as db:
        role = _role(db, user_id, workspace_id)
        space = db.get(Workspace, workspace_id)
        members = db.scalars(
            select(WorkspaceMember).where(WorkspaceMember.workspace_id == workspace_id)
            .order_by(WorkspaceMember.id)
        ).all()
        items = db.scalars(
            select(WorkspaceItem).where(WorkspaceItem.workspace_id == workspace_id)
            .order_by(WorkspaceItem.id)
        ).all()
        activity = db.scalars(
            select(WorkspaceActivity).where(WorkspaceActivity.workspace_id == workspace_id)
            .order_by(WorkspaceActivity.id.desc()).limit(ACTIVITY_SHOWN)
        ).all()
        users = _names(db, {m.user_id for m in members}
                       | {i.author_id for i in items} | {a.user_id for a in activity})
        return {
            "id": space.id, "name": space.name, "role": role, "created_at": space.created_at,
            "members": [
                {
                    "user_id": m.user_id, "role": m.role,
                    "full_name": _name(users, m.user_id),
                    "email": users[m.user_id].email if m.user_id in users else "",
                }
                for m in members
            ],
            "items": [_item(i, users) for i in items],
            "activity": [
                {"id": a.id, "user": _name(users, a.user_id), "action": a.action,
                 "detail": a.detail, "created_at": a.created_at}
                for a in activity
            ],
        }


def _drop(db, workspace_id: int) -> None:
    for model in (WorkspaceMember, WorkspaceItem, WorkspaceActivity):
        db.execute(delete(model).where(model.workspace_id == workspace_id))
    db.execute(delete(Workspace).where(Workspace.id == workspace_id))


def remove(user_id: int, workspace_id: int) -> None:
    with db_session.SessionLocal() as db:
        _role(db, user_id, workspace_id, OWNER)
        _drop(db, workspace_id)
        db.commit()


# ---------- members ----------

def add_member(user_id: int, workspace_id: int, email: str, role: str) -> None:
    with db_session.SessionLocal() as db:
        _role(db, user_id, workspace_id, OWNER)
        user = db.scalar(select(User).where(User.email == email.lower()))
        if user is None or not user.is_active:
            raise NotFoundError("No active user has this email. Ask them to register first")
        members = db.scalars(
            select(WorkspaceMember.user_id)
            .where(WorkspaceMember.workspace_id == workspace_id)
        ).all()
        if user.id in members:
            raise ConflictError("This user is already a member")
        if len(members) >= MAX_MEMBERS:
            raise BadRequestError(f"A workspace can have at most {MAX_MEMBERS} members")
        db.add(WorkspaceMember(workspace_id=workspace_id, user_id=user.id, role=role))
        _log(db, workspace_id, user_id, "member_added", f"{user.full_name} as {role}")
        db.commit()


def _member(db, workspace_id: int, user_id: int) -> WorkspaceMember:
    row = db.scalar(
        select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == workspace_id,
            WorkspaceMember.user_id == user_id,
        )
    )
    if row is None:
        raise NotFoundError("Member not found")
    return row


def set_role(user_id: int, workspace_id: int, member_id: int, role: str) -> None:
    with db_session.SessionLocal() as db:
        _role(db, user_id, workspace_id, OWNER)
        row = _member(db, workspace_id, member_id)
        if row.role == OWNER:
            raise BadRequestError("The owner's role cannot be changed")
        row.role = role
        name = _name(_names(db, {member_id}), member_id)
        _log(db, workspace_id, user_id, "role_changed", f"{name} is now {role}")
        db.commit()


def remove_member(user_id: int, workspace_id: int, member_id: int) -> None:
    """The owner removes anyone else; a member may remove only themself (leave)."""
    with db_session.SessionLocal() as db:
        role = _role(db, user_id, workspace_id)
        if role != OWNER and member_id != user_id:
            raise ForbiddenError("Only the owner can remove other members")
        row = _member(db, workspace_id, member_id)
        if row.role == OWNER:
            raise BadRequestError("The owner cannot leave. Delete the workspace instead")
        db.delete(row)
        name = _name(_names(db, {member_id}), member_id)
        _log(db, workspace_id, user_id, "member_removed", name)
        db.commit()


# ---------- items ----------

def add_item(user_id: int, workspace_id: int, kind: str, title: str, body: dict) -> dict:
    with db_session.SessionLocal() as db:
        _role(db, user_id, workspace_id, *CAN_WRITE)
        count = db.scalar(
            select(func.count()).select_from(WorkspaceItem)
            .where(WorkspaceItem.workspace_id == workspace_id)
        )
        if count >= MAX_ITEMS:
            raise BadRequestError(f"A workspace can hold at most {MAX_ITEMS} items")
        row = WorkspaceItem(
            workspace_id=workspace_id, author_id=user_id, kind=kind, title=title, body=body
        )
        db.add(row)
        _log(db, workspace_id, user_id, "item_added", f"{kind}: {title}")
        db.commit()
        return _item(row, _names(db, {user_id}))


def add_typed_item(user_id: int, workspace_id: int, kind: str, title: str, text: str) -> dict:
    return add_item(user_id, workspace_id, kind, title, _body(kind, text))


def _own_item(db, workspace_id: int, item_id: int) -> WorkspaceItem:
    row = db.get(WorkspaceItem, item_id)
    if row is None or row.workspace_id != workspace_id:
        raise NotFoundError("Item not found")
    return row


def update_item(user_id: int, workspace_id: int, item_id: int, title: str, text: str,
                version: int) -> dict:
    with db_session.SessionLocal() as db:
        _role(db, user_id, workspace_id, *CAN_WRITE)
        row = _own_item(db, workspace_id, item_id)
        if row.kind == "workflow":
            raise BadRequestError("A shared workflow cannot be edited. Share it again")
        if len(text) > MAX_BODY_CHARS:
            raise BadRequestError("The item is too long")
        # Conditional update: of two people saving the same version only one wins
        result = db.execute(
            update(WorkspaceItem)
            .where(WorkspaceItem.id == item_id, WorkspaceItem.version == version)
            .values(title=title, body=_body(row.kind, text), version=version + 1,
                    updated_at=_now())
            .execution_options(synchronize_session=False)
        )
        if not result.rowcount:
            raise ConflictError("Someone else saved this item first. Reload and edit again")
        _log(db, workspace_id, user_id, "item_updated", title)
        db.commit()
        db.refresh(row)
        return _item(row, _names(db, {row.author_id}))


def delete_item(user_id: int, workspace_id: int, item_id: int) -> None:
    """The owner deletes any item, an editor only their own."""
    with db_session.SessionLocal() as db:
        role = _role(db, user_id, workspace_id, *CAN_WRITE)
        row = _own_item(db, workspace_id, item_id)
        if role != OWNER and row.author_id != user_id:
            raise ForbiddenError("You can delete only your own items")
        _log(db, workspace_id, user_id, "item_deleted", row.title)
        db.delete(row)
        db.commit()


def workflow_item(user_id: int, workspace_id: int, item_id: int) -> dict:
    """The stored snapshot of a shared workflow. Any member may copy it."""
    with db_session.SessionLocal() as db:
        _role(db, user_id, workspace_id)
        row = _own_item(db, workspace_id, item_id)
        if row.kind != "workflow":
            raise BadRequestError("This item is not a workflow")
        return {"name": row.title, **row.body}


# ---------- privacy ----------

def export_all(user_id: int) -> dict:
    """My memberships and the items I wrote. Other people's content is not included."""
    with db_session.SessionLocal() as db:
        items = db.scalars(
            select(WorkspaceItem).where(WorkspaceItem.author_id == user_id)
            .order_by(WorkspaceItem.id)
        ).all()
        mine = [
            {"workspace_id": i.workspace_id, "kind": i.kind, "title": i.title,
             "body": i.body, "updated_at": i.updated_at}
            for i in items
        ]
    data = {"workspaces": list_mine(user_id), "items": mine}
    return json.loads(json.dumps(data, default=str))


def delete_all(user_id: int) -> int:
    """Delete the workspaces I own (with everything in them), leave all others and
    remove what I wrote there. Returns the number of owned workspaces deleted."""
    with db_session.SessionLocal() as db:
        owned = db.scalars(select(Workspace.id).where(Workspace.owner_id == user_id)).all()
        for workspace_id in owned:
            _drop(db, workspace_id)
        for model, column in (
            (WorkspaceMember, WorkspaceMember.user_id),
            (WorkspaceItem, WorkspaceItem.author_id),
            (WorkspaceActivity, WorkspaceActivity.user_id),
        ):
            db.execute(delete(model).where(column == user_id))
        db.commit()
    return len(owned)