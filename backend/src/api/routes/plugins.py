import asyncio
import time
from typing import Annotated

from fastapi import APIRouter, Depends, Path

from src.api.deps import get_current_user, require_role
from src.core.config import get_settings
from src.models.user import User
from src.plugins import service
from src.plugins.runtime import run_tool
from src.schemas.plugins import (
    DiscoveredPlugin,
    PluginActivity,
    PluginConfigRequest,
    PluginInstallRequest,
    PluginList,
    PluginRegisterRequest,
    PluginTestRequest,
    PluginTestResponse,
)
from src.security.tool_guard import screen_tool_output

router = APIRouter(
    prefix="/plugins", tags=["Plugins"], dependencies=[Depends(get_current_user)]
)

admin_only = require_role("admin")
PluginId = Annotated[str, Path(min_length=1, max_length=30)]


def _list(user: User) -> dict:
    is_admin = user.role == "admin"
    return {
        "is_admin": is_admin,
        "app_version": get_settings().app_version,
        "plugins": service.catalogue(is_admin),
    }


@router.get("", response_model=PluginList)
def list_plugins(current_user: User = Depends(get_current_user)) -> dict:
    """Admins: every registered plugin. Others: the active ones."""
    return _list(current_user)


@router.get("/discover", response_model=list[DiscoveredPlugin])
def discover_plugins(_: User = Depends(admin_only)) -> list[dict]:
    """Folders in the plugins folder. Nothing is executed."""
    return service.discover()


@router.get("/activity", response_model=list[PluginActivity])
def plugin_activity(_: User = Depends(admin_only)) -> list[dict]:
    return service.activity()


@router.post("/register", response_model=PluginList)
def register_plugin(
    request: PluginRegisterRequest, admin: User = Depends(admin_only)
) -> dict:
    service.register(admin.id, request.folder, request.manifest)
    return _list(admin)


@router.post("/{plugin_id}/install", response_model=PluginList)
def install_plugin(
    plugin_id: PluginId, request: PluginInstallRequest, admin: User = Depends(admin_only)
) -> dict:
    """Also upgrade and rollback. The plugin stays inactive until it is enabled."""
    service.install(admin.id, plugin_id, request.version, request.permissions)
    return _list(admin)


@router.post("/{plugin_id}/enable", response_model=PluginList)
def enable_plugin(plugin_id: PluginId, admin: User = Depends(admin_only)) -> dict:
    service.set_enabled(admin.id, plugin_id, True)
    return _list(admin)


@router.post("/{plugin_id}/disable", response_model=PluginList)
def disable_plugin(plugin_id: PluginId, admin: User = Depends(admin_only)) -> dict:
    service.set_enabled(admin.id, plugin_id, False)
    return _list(admin)


@router.put("/{plugin_id}/config", response_model=PluginList)
def configure_plugin(
    plugin_id: PluginId, request: PluginConfigRequest, admin: User = Depends(admin_only)
) -> dict:
    service.configure(admin.id, plugin_id, request.values)
    return _list(admin)


@router.delete("/{plugin_id}", response_model=PluginList)
def remove_plugin(plugin_id: PluginId, admin: User = Depends(admin_only)) -> dict:
    service.remove(admin.id, plugin_id)
    return _list(admin)


@router.post("/{plugin_id}/test", response_model=PluginTestResponse)
async def test_plugin(
    plugin_id: PluginId, request: PluginTestRequest, admin: User = Depends(admin_only)
) -> PluginTestResponse:
    """The admin runs one tool directly. This click is the human approval."""
    started = time.perf_counter()
    output = await run_tool(admin.id, plugin_id, request.tool, request.arguments)
    output = await asyncio.to_thread(screen_tool_output, output, admin.id)
    return PluginTestResponse(
        output=output, elapsed_ms=int((time.perf_counter() - started) * 1000)
    )