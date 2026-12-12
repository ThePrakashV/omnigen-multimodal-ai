import json
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, EmailStr, Field, StringConstraints

MAX_BODY_CHARS = 10_000

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
MemberRole = Literal["editor", "viewer"]


class WorkspaceCreate(BaseModel):
    name: Name


class MemberAdd(BaseModel):
    email: EmailStr
    role: MemberRole = "viewer"


class MemberUpdate(BaseModel):
    role: MemberRole


class ItemCreate(BaseModel):
    # "workflow" items are made from a saved workflow, not typed by hand
    kind: Literal["note", "rules"] = "note"
    title: Name
    text: str = Field(max_length=MAX_BODY_CHARS)


class ItemUpdate(BaseModel):
    title: Name
    text: str = Field(max_length=MAX_BODY_CHARS)
    version: int = Field(ge=1)


class WorkflowShare(BaseModel):
    workflow_id: int = Field(ge=1, le=2_147_483_647)


class WorkspaceInfo(BaseModel):
    id: int
    name: str
    role: str
    created_at: datetime


class MemberInfo(BaseModel):
    user_id: int
    email: str
    full_name: str
    role: str


class ItemInfo(BaseModel):
    id: int
    kind: str
    title: str
    text: str
    version: int
    author_id: int
    author: str
    updated_at: datetime


class ActivityInfo(BaseModel):
    id: int
    user: str
    action: str
    detail: str
    created_at: datetime


class WorkspaceDetail(WorkspaceInfo):
    members: list[MemberInfo]
    items: list[ItemInfo]
    activity: list[ActivityInfo]


class CopiedWorkflow(BaseModel):
    workflow_id: int
    name: str


def pretty(value: dict) -> str:
    return json.dumps(value, indent=2)