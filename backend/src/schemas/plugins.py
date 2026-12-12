from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class PluginRegisterRequest(BaseModel):
    # One of the two: a folder of the plugins folder, or an uploaded utcp_http manifest
    folder: str | None = Field(default=None, max_length=100)
    manifest: dict[str, Any] | None = None


class PluginInstallRequest(BaseModel):
    version: str = Field(min_length=1, max_length=20)
    permissions: list[str] = Field(min_length=1, max_length=4)


class PluginConfigRequest(BaseModel):
    values: dict[str, str | int | float | bool] = Field(min_length=1, max_length=10)


class PluginTestRequest(BaseModel):
    tool: str = Field(min_length=1, max_length=40)
    arguments: dict[str, Any] = Field(default_factory=dict, max_length=10)


class PluginTestResponse(BaseModel):
    output: str
    elapsed_ms: int


class PluginToolInfo(BaseModel):
    name: str
    description: str


class PluginInfo(BaseModel):
    id: str
    name: str
    description: str
    type: str
    version: str
    versions: list[str]
    permissions_by_version: dict[str, list[str]]
    installed_version: str | None
    enabled: bool
    tools: list[PluginToolInfo]
    config_fields: dict[str, dict[str, Any]]
    config: dict[str, Any]
    problem: str | None


class PluginList(BaseModel):
    is_admin: bool
    app_version: str
    plugins: list[PluginInfo]


class DiscoveredPlugin(BaseModel):
    folder: str
    manifest: dict[str, Any] | None
    error: str | None
    registered: bool


class PluginActivity(BaseModel):
    id: int
    user_id: int | None
    action: str
    target: str
    detail: str
    created_at: datetime