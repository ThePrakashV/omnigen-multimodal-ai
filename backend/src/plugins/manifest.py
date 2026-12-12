"""Plugin manifest (Phase 29): the only description of a plugin that OmniGen trusts.

A plugin is either
  mcp_local  a single Python file (server.py, an MCP stdio server) that the owner copied
             into the plugins folder. It can never be uploaded through the API.
  utcp_http  tools that run somewhere else and are called over HTTP (UTCP manual).

Permissions are a declaration that decides whether a call needs the user's approval. They
do not sandbox a local plugin.
"""

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Permission = Literal["compute", "network", "file_read", "file_write"]

# Only "compute" runs without asking. Everything else needs approval for every call.
SAFE_PERMISSIONS = frozenset({"compute"})

# No "_" or "-" in ids: the agent name plugin_<id>_<tool> must be unambiguous
ID_PATTERN = r"^[a-z][a-z0-9]{1,29}$"
NAME_PATTERN = r"^[a-z][a-z0-9_]{0,39}$"
VERSION_PATTERN = r"^\d{1,4}\.\d{1,4}\.\d{1,4}$"
ENTRY_FILE = "server.py"
MAX_TOOLS = 10
MAX_FIELDS = 10
MAX_CONFIG_TEXT = 500

FieldType = Literal["string", "integer", "number", "boolean"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FieldSpec(_Strict):
    type: FieldType
    description: str = Field(default="", max_length=200)


class InputSchema(_Strict):
    type: Literal["object"] = "object"
    properties: dict[str, FieldSpec] = Field(default_factory=dict, max_length=MAX_FIELDS)
    required: list[str] = Field(default_factory=list, max_length=MAX_FIELDS)


class ToolSpec(_Strict):
    name: str = Field(pattern=NAME_PATTERN)
    description: str = Field(min_length=1, max_length=300)
    input_schema: InputSchema = Field(default_factory=InputSchema)
    # Config keys that are added to the arguments of this tool (the model never sets them)
    config_keys: list[str] = Field(default_factory=list, max_length=MAX_FIELDS)


class ConfigField(_Strict):
    type: FieldType
    default: str | int | float | bool
    description: str = Field(default="", max_length=200)


class Compatibility(_Strict):
    min_version: str = Field(default="0.0.0", pattern=VERSION_PATTERN)
    max_version: str | None = Field(default=None, pattern=VERSION_PATTERN)


def value_matches(value: Any, field_type: str) -> bool:
    if field_type == "string":
        return isinstance(value, str)
    if field_type == "boolean":
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if field_type == "integer":
        return isinstance(value, int)
    return isinstance(value, (int, float))


class PluginManifest(_Strict):
    id: str = Field(pattern=ID_PATTERN)
    name: str = Field(min_length=1, max_length=60)
    version: str = Field(pattern=VERSION_PATTERN)
    description: str = Field(default="", max_length=500)
    type: Literal["mcp_local", "utcp_http"]
    omnigen: Compatibility = Field(default_factory=Compatibility)
    permissions: list[Permission] = Field(min_length=1, max_length=4)
    tools: list[ToolSpec] = Field(min_length=1, max_length=MAX_TOOLS)
    config: dict[str, ConfigField] = Field(default_factory=dict, max_length=MAX_FIELDS)
    manual_url: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _consistent(self) -> "PluginManifest":
        if len({t.name for t in self.tools}) != len(self.tools):
            raise ValueError("Tool names must be different")
        if len(set(self.permissions)) != len(self.permissions):
            raise ValueError("Permissions must not repeat")
        if self.type == "utcp_http":
            if not self.manual_url:
                raise ValueError("utcp_http needs manual_url")
            if "network" not in self.permissions:
                raise ValueError("utcp_http needs the 'network' permission")
        elif self.manual_url:
            raise ValueError("manual_url is only for utcp_http")
        for key, field in self.config.items():
            if not re.match(NAME_PATTERN, key):
                raise ValueError(f"Bad config name: {key}")
            if not value_matches(field.default, field.type):
                raise ValueError(f"Default of '{key}' is not a {field.type}")
        for tool in self.tools:
            names = set(tool.input_schema.properties)
            if any(not re.match(NAME_PATTERN, n) for n in names):
                raise ValueError(f"Bad argument name in {tool.name}")
            if set(tool.input_schema.required) - names:
                raise ValueError(f"'required' has an unknown argument in {tool.name}")
            if set(tool.config_keys) - set(self.config):
                raise ValueError(f"Unknown config key in {tool.name}")
            if set(tool.config_keys) & names:
                raise ValueError(f"A name is both argument and config in {tool.name}")
        return self

    @property
    def needs_approval(self) -> bool:
        return not set(self.permissions) <= SAFE_PERMISSIONS


def version_tuple(version: str) -> tuple[int, int, int]:
    major, minor, patch = (int(part) for part in version.split("."))
    return major, minor, patch


def incompatibility(manifest: PluginManifest, app_version: str) -> str | None:
    """None if the plugin runs on this OmniGen version, else a short reason."""
    current = version_tuple(app_version)
    if current < version_tuple(manifest.omnigen.min_version):
        return f"Needs OmniGen {manifest.omnigen.min_version} or newer"
    highest = manifest.omnigen.max_version
    if highest and current > version_tuple(highest):
        return f"Works only up to OmniGen {highest}"
    return None