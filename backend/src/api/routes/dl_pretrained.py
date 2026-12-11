"""Pretrained-model routes of the Deep Learning Studio (Phase 24F).

Local ONNX files only (see src/dl_studio/pretrained.py). Every route needs a login. The
registry looks at one fixed folder, so these routes never take a path from the caller, only a
file name that must match a file of that folder.
"""
import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Query

from src.api.deps import get_current_user

router = APIRouter(
    prefix="/dl/pretrained",
    tags=["Deep Learning Studio"],
    dependencies=[Depends(get_current_user)],
)

# Annotated (not a shared Path() object): each route parameter gets its own copy
NamePath = Annotated[str, Path(min_length=1, max_length=128)]


def get_registry() -> Any:
    """FastAPI dependency: the registry of local pretrained models (lazy import)."""
    from src.dl_studio.pretrained import get_pretrained_registry

    return get_pretrained_registry()


@router.get("")
async def list_models(registry: Any = Depends(get_registry)) -> dict:
    """The .onnx and .pt files that lie in the models folder. Only .onnx can be inspected."""
    return {"models": await asyncio.to_thread(registry.list)}


@router.get("/{name}")
async def inspect_model(name: NamePath, registry: Any = Depends(get_registry)) -> dict:
    """Inputs, outputs, operators and the number of weights of an ONNX model."""
    return await asyncio.to_thread(registry.inspect, name)


@router.post("/{name}/benchmark")
async def benchmark_model(
    name: NamePath,
    runs: int = Query(10, ge=1, le=50),
    registry: Any = Depends(get_registry),
) -> dict:
    """Speed, RAM and CPU of an ONNX model on this computer (zero tensors, batch size 1).
    One benchmark at a time: a second one gets 409."""
    return await asyncio.to_thread(registry.benchmark, name, runs)