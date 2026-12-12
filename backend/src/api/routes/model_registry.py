"""Model Registry (Phase 34): versions and stages of exported DL Studio models."""

import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path, Response
from fastapi.responses import FileResponse

from src.api.deps import get_current_user
from src.model_registry.service import ModelRegistry, get_registry
from src.models.user import User
from src.schemas.model_registry import (
    ExportOption,
    ModelRead,
    ModelUpdate,
    RegisterRequest,
    StageUpdate,
    VerifyResult,
)

router = APIRouter(prefix="/models", tags=["Model Registry"])

ModelId = Annotated[int, Path(ge=1, le=2_147_483_647)]
VersionNo = Annotated[int, Path(ge=1, le=2_147_483_647)]


@router.get("", response_model=list[ModelRead])
async def list_models(
    user: User = Depends(get_current_user), registry: ModelRegistry = Depends(get_registry)
) -> list[dict]:
    return await asyncio.to_thread(registry.list_models, user.id)


@router.get("/exports", response_model=list[ExportOption])
async def list_exports(
    user: User = Depends(get_current_user), registry: ModelRegistry = Depends(get_registry)
) -> list[dict]:
    """My DL Studio exports: the things that can be registered."""
    return await asyncio.to_thread(registry.available_exports, user.id)


@router.post("/register", response_model=ModelRead, status_code=201)
async def register_model(
    body: RegisterRequest,
    user: User = Depends(get_current_user),
    registry: ModelRegistry = Depends(get_registry),
) -> dict:
    """A new name makes a new model; an existing name of mine gets a new version."""
    return await asyncio.to_thread(
        registry.register, user.id, body.job_id, body.name, body.description, body.note
    )


@router.get("/{model_id}", response_model=ModelRead)
async def get_model(
    model_id: ModelId,
    user: User = Depends(get_current_user),
    registry: ModelRegistry = Depends(get_registry),
) -> dict:
    return await asyncio.to_thread(registry.get_model, user.id, model_id)


@router.patch("/{model_id}", response_model=ModelRead)
async def update_model(
    model_id: ModelId,
    body: ModelUpdate,
    user: User = Depends(get_current_user),
    registry: ModelRegistry = Depends(get_registry),
) -> dict:
    return await asyncio.to_thread(registry.set_description, user.id, model_id, body.description)


@router.delete("/{model_id}", status_code=204)
async def delete_model(
    model_id: ModelId,
    user: User = Depends(get_current_user),
    registry: ModelRegistry = Depends(get_registry),
) -> Response:
    await asyncio.to_thread(registry.delete_model, user.id, model_id)
    return Response(status_code=204)


@router.patch("/{model_id}/versions/{version}", response_model=ModelRead)
async def set_stage(
    model_id: ModelId,
    version: VersionNo,
    body: StageUpdate,
    user: User = Depends(get_current_user),
    registry: ModelRegistry = Depends(get_registry),
) -> dict:
    return await asyncio.to_thread(registry.set_stage, user.id, model_id, version, body.stage)


@router.delete("/{model_id}/versions/{version}", status_code=204)
async def delete_version(
    model_id: ModelId,
    version: VersionNo,
    user: User = Depends(get_current_user),
    registry: ModelRegistry = Depends(get_registry),
) -> Response:
    await asyncio.to_thread(registry.delete_version, user.id, model_id, version)
    return Response(status_code=204)


@router.post("/{model_id}/versions/{version}/verify", response_model=VerifyResult)
async def verify_version(
    model_id: ModelId,
    version: VersionNo,
    user: User = Depends(get_current_user),
    registry: ModelRegistry = Depends(get_registry),
) -> dict:
    """Are the files still exactly the registered ones (SHA-256)?"""
    return await asyncio.to_thread(registry.verify, user.id, model_id, version)


@router.get("/{model_id}/versions/{version}/files/{kind}")
async def download_file(
    model_id: ModelId,
    version: VersionNo,
    kind: Literal["weights", "onnx", "meta"],
    user: User = Depends(get_current_user),
    registry: ModelRegistry = Depends(get_registry),
) -> FileResponse:
    path, media_type, filename = await asyncio.to_thread(
        registry.file, user.id, model_id, version, kind
    )
    return FileResponse(path, media_type=media_type, filename=filename)