"""Multi-user workspaces (Phase 36): members with roles, shared notes, rules and workflows."""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Response

from src.api.deps import get_current_user
from src.models.user import User
from src.schemas.workspaces import (
    CopiedWorkflow,
    ItemCreate,
    ItemInfo,
    ItemUpdate,
    MemberAdd,
    MemberUpdate,
    WorkflowShare,
    WorkspaceCreate,
    WorkspaceDetail,
    WorkspaceInfo,
)
from src.workflows import store as workflow_store
from src.workspaces import store

router = APIRouter(prefix="/workspaces", tags=["Workspaces"])

Id = Annotated[int, Path(ge=1, le=2_147_483_647)]


@router.get("", response_model=list[WorkspaceInfo])
async def list_workspaces(user: User = Depends(get_current_user)) -> list[dict]:
    return await asyncio.to_thread(store.list_mine, user.id)


@router.post("", response_model=WorkspaceInfo, status_code=201)
async def create_workspace(
    body: WorkspaceCreate, user: User = Depends(get_current_user)
) -> dict:
    return await asyncio.to_thread(store.create, user.id, body.name)


@router.get("/{workspace_id}", response_model=WorkspaceDetail)
async def get_workspace(workspace_id: Id, user: User = Depends(get_current_user)) -> dict:
    return await asyncio.to_thread(store.detail, user.id, workspace_id)


@router.delete("/{workspace_id}", status_code=204)
async def delete_workspace(
    workspace_id: Id, user: User = Depends(get_current_user)
) -> Response:
    await asyncio.to_thread(store.remove, user.id, workspace_id)
    return Response(status_code=204)


# ---------- members ----------

@router.post("/{workspace_id}/members", status_code=204)
async def add_member(
    workspace_id: Id, body: MemberAdd, user: User = Depends(get_current_user)
) -> Response:
    await asyncio.to_thread(store.add_member, user.id, workspace_id, body.email, body.role)
    return Response(status_code=204)


@router.patch("/{workspace_id}/members/{member_id}", status_code=204)
async def change_role(
    workspace_id: Id, member_id: Id, body: MemberUpdate,
    user: User = Depends(get_current_user),
) -> Response:
    await asyncio.to_thread(store.set_role, user.id, workspace_id, member_id, body.role)
    return Response(status_code=204)


@router.delete("/{workspace_id}/members/{member_id}", status_code=204)
async def remove_member(
    workspace_id: Id, member_id: Id, user: User = Depends(get_current_user)
) -> Response:
    await asyncio.to_thread(store.remove_member, user.id, workspace_id, member_id)
    return Response(status_code=204)


# ---------- items ----------

@router.post("/{workspace_id}/items", response_model=ItemInfo, status_code=201)
async def add_item(
    workspace_id: Id, body: ItemCreate, user: User = Depends(get_current_user)
) -> dict:
    return await asyncio.to_thread(
        store.add_typed_item, user.id, workspace_id, body.kind, body.title, body.text
    )


@router.put("/{workspace_id}/items/{item_id}", response_model=ItemInfo)
async def update_item(
    workspace_id: Id, item_id: Id, body: ItemUpdate,
    user: User = Depends(get_current_user),
) -> dict:
    return await asyncio.to_thread(
        store.update_item, user.id, workspace_id, item_id, body.title, body.text, body.version
    )


@router.delete("/{workspace_id}/items/{item_id}", status_code=204)
async def delete_item(
    workspace_id: Id, item_id: Id, user: User = Depends(get_current_user)
) -> Response:
    await asyncio.to_thread(store.delete_item, user.id, workspace_id, item_id)
    return Response(status_code=204)


@router.post("/{workspace_id}/workflows", response_model=ItemInfo, status_code=201)
async def share_workflow(
    workspace_id: Id, body: WorkflowShare, user: User = Depends(get_current_user)
) -> dict:
    """Put a copy of one of MY saved workflows into the workspace."""
    mine = await asyncio.to_thread(workflow_store.get_workflow, user.id, body.workflow_id)
    snapshot = {"description": mine["description"], "spec": mine["spec"]}
    return await asyncio.to_thread(
        store.add_item, user.id, workspace_id, "workflow", mine["name"], snapshot
    )


@router.post(
    "/{workspace_id}/items/{item_id}/copy-workflow",
    response_model=CopiedWorkflow,
    status_code=201,
)
async def copy_workflow(
    workspace_id: Id, item_id: Id, user: User = Depends(get_current_user)
) -> CopiedWorkflow:
    """Save a shared workflow into my own workflows. Nothing is run."""
    shared = await asyncio.to_thread(store.workflow_item, user.id, workspace_id, item_id)
    saved = await asyncio.to_thread(
        workflow_store.save_workflow,
        user.id, None, shared["name"], shared["description"], shared["spec"],
    )
    return CopiedWorkflow(workflow_id=saved["id"], name=saved["name"])