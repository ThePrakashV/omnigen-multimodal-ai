"""Plugin lifecycle (Phase 29): discover, register, install, enable, configure, remove.

Sync code (same pattern as src/security/store.py); async callers use asyncio.to_thread.
Every change writes an audit row. Audit rows never contain plugin inputs or outputs.
"""

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from pydantic import ValidationError
from sqlalchemy import delete, select

from src.core.config import get_settings
from src.core.exceptions import BadRequestError, ConflictError, NotFoundError
from src.db import session as db_session
from src.models.plugins import PluginInstall, PluginPackage
from src.models.security import AuditLog
from src.plugins.manifest import (
    ENTRY_FILE,
    MAX_CONFIG_TEXT,
    PluginManifest,
    incompatibility,
    value_matches,
)
from src.security import store

logger = logging.getLogger("omnigen.plugins")

BACKEND_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_FILE = "plugin.json"
MAX_PACKAGE_FILES = 50
MAX_PACKAGE_BYTES = 1_000_000


def audit(user_id: int | None, action: str, target: str, detail: str = "") -> None:
    """A database problem must never break the action itself."""
    try:
        store.record_audit(user_id, f"plugin_{action}", target, detail)
    except Exception:
        logger.warning("Could not write plugin audit row: %s", action, exc_info=True)


def plugins_dir() -> Path:
    path = Path(get_settings().plugins_dir)
    return path if path.is_absolute() else BACKEND_ROOT / path


def parse_manifest(data) -> PluginManifest:
    try:
        return PluginManifest.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "manifest"
        raise BadRequestError(f"Invalid manifest: {where}: {first['msg']}")


def check_url(url: str) -> None:
    """Only http(s) to a host the owner listed in PLUGIN_ALLOWED_HOSTS."""
    parsed = urlparse(url)
    allowed = {
        h.strip().lower() for h in get_settings().plugin_allowed_hosts.split(",") if h.strip()
    }
    if (
        parsed.scheme not in ("http", "https")
        or (parsed.hostname or "").lower() not in allowed
        or parsed.username
        or parsed.password
    ):
        raise BadRequestError(
            f"Host '{parsed.hostname}' is not allowed. Add it to PLUGIN_ALLOWED_HOSTS in .env"
        )


def _folder_path(folder: str) -> Path:
    root = plugins_dir().resolve()
    if not folder or folder in (".", "..") or Path(folder).name != folder:
        raise BadRequestError("Bad plugin folder name")
    path = root / folder
    if path.is_symlink() or not path.is_dir() or path.resolve().parent != root:
        raise NotFoundError("Plugin folder not found")
    return path


def folder_hash(folder: str) -> str:
    """SHA-256 over every file of the folder. Any change gives another value."""
    path = _folder_path(folder)
    digest = hashlib.sha256()
    count = size = 0
    for item in sorted(path.rglob("*"), key=lambda p: p.relative_to(path).as_posix()):
        if "__pycache__" in item.parts:
            continue
        if item.is_symlink():
            raise BadRequestError("A plugin folder must not contain links")
        if not item.is_file():
            continue
        count += 1
        size += item.stat().st_size
        if count > MAX_PACKAGE_FILES or size > MAX_PACKAGE_BYTES:
            raise BadRequestError("Plugin folder is too large")
        data = item.read_bytes()
        digest.update(f"{item.relative_to(path).as_posix()}\0{len(data)}\0".encode())
        digest.update(data)
    return digest.hexdigest()


def read_folder(folder: str) -> tuple[PluginManifest, str]:
    path = _folder_path(folder)
    content_hash = folder_hash(folder)
    try:
        data = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise BadRequestError(f"{MANIFEST_FILE} is missing or not valid JSON")
    manifest = parse_manifest(data)
    if manifest.type == "mcp_local" and not (path / ENTRY_FILE).is_file():
        raise BadRequestError(f"{ENTRY_FILE} is missing")
    return manifest, content_hash


def manifest_hash(manifest: PluginManifest) -> str:
    text = json.dumps(manifest.model_dump(), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


# ---------- discovery and registration ----------

def discover() -> list[dict]:
    """Every folder in the plugins folder, valid or not. Nothing is executed."""
    root = plugins_dir()
    if not root.is_dir():
        return []
    with db_session.SessionLocal() as db:
        known = {
            (p.plugin_id, p.version): p.content_hash
            for p in db.scalars(select(PluginPackage)).all()
        }
    found = []
    for path in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        item = {"folder": path.name, "manifest": None, "error": None, "registered": False}
        try:
            manifest, content_hash = read_folder(path.name)
            item["manifest"] = manifest.model_dump()
            item["registered"] = known.get((manifest.id, manifest.version)) == content_hash
            item["error"] = incompatibility(manifest, get_settings().app_version)
        except (BadRequestError, NotFoundError) as exc:
            item["error"] = exc.message
        found.append(item)
    return found


def register(user_id: int, folder: str | None, manifest_data: dict | None) -> str:
    """Add one version to the catalogue. Returns the plugin id."""
    if bool(folder) == bool(manifest_data):
        raise BadRequestError("Send either a folder or a manifest")
    if folder:
        manifest, content_hash = read_folder(folder)
    else:
        manifest = parse_manifest(manifest_data)
        if manifest.type != "utcp_http":
            raise BadRequestError(
                "Code plugins cannot be uploaded. Copy the folder into the plugins folder"
            )
        content_hash = manifest_hash(manifest)
    reason = incompatibility(manifest, get_settings().app_version)
    if reason:
        raise BadRequestError(reason)
    if manifest.manual_url:
        check_url(manifest.manual_url)

    with db_session.SessionLocal() as db:
        row = db.scalar(
            select(PluginPackage).where(
                PluginPackage.plugin_id == manifest.id,
                PluginPackage.version == manifest.version,
            )
        )
        changed = row is not None and row.content_hash != content_hash
        if row is None:
            row = PluginPackage(plugin_id=manifest.id, version=manifest.version)
            db.add(row)
        row.manifest = manifest.model_dump()
        row.folder = folder or ""
        row.content_hash = content_hash
        if changed:
            # The code the admin agreed to is not the same any more: consent again
            db.execute(
                delete(PluginInstall).where(
                    PluginInstall.plugin_id == manifest.id,
                    PluginInstall.version == manifest.version,
                )
            )
        db.commit()
    audit(user_id, "register", manifest.id, f"version={manifest.version} changed={changed}")
    return manifest.id


# ---------- install and state ----------

def _package(db, plugin_id: str, version: str) -> PluginPackage:
    row = db.scalar(
        select(PluginPackage).where(
            PluginPackage.plugin_id == plugin_id, PluginPackage.version == version
        )
    )
    if row is None:
        raise NotFoundError("Plugin version is not registered")
    return row


def _install_row(db, plugin_id: str) -> PluginInstall:
    row = db.scalar(select(PluginInstall).where(PluginInstall.plugin_id == plugin_id))
    if row is None:
        raise NotFoundError("Plugin is not installed")
    return row


def problem_of(package: PluginPackage) -> str | None:
    """Why this package must not run now (changed files, wrong version, host). None = fine."""
    try:
        manifest = parse_manifest(package.manifest)
        reason = incompatibility(manifest, get_settings().app_version)
        if reason:
            return reason
        if manifest.type == "utcp_http":
            check_url(manifest.manual_url)
            current = manifest_hash(manifest)
        else:
            current = folder_hash(package.folder)
    except (BadRequestError, NotFoundError) as exc:
        return exc.message
    except OSError:
        return "Plugin files cannot be read"
    if current != package.content_hash:
        return "Plugin files changed after registration. Register and install again"
    return None


def install(user_id: int, plugin_id: str, version: str, permissions: list[str]) -> None:
    """Install, upgrade or roll back. The admin must confirm exactly the permissions."""
    with db_session.SessionLocal() as db:
        package = _package(db, plugin_id, version)
        problem = problem_of(package)
        if problem:
            raise BadRequestError(problem)
        needed = sorted(package.manifest["permissions"])
        if sorted(set(permissions)) != needed:
            raise BadRequestError(f"Approve exactly these permissions: {', '.join(needed)}")
        fields = package.manifest.get("config") or {}
        row = db.scalar(select(PluginInstall).where(PluginInstall.plugin_id == plugin_id))
        old = dict(row.config) if row else {}
        previous = row.version if row else "-"
        if row is None:
            row = PluginInstall(plugin_id=plugin_id)
            db.add(row)
        row.version = version
        row.permissions = needed
        # Keep old settings that still fit the new version
        row.config = {
            key: old[key]
            if key in old and value_matches(old[key], field["type"])
            else field["default"]
            for key, field in fields.items()
        }
        row.enabled = False
        row.installed_by = user_id
        row.updated_at = datetime.now(timezone.utc)
        db.commit()
    audit(user_id, "install", plugin_id,
          f"version={version} previous={previous} permissions={','.join(needed)}")


def set_enabled(user_id: int | None, plugin_id: str, enabled: bool, why: str = "") -> None:
    with db_session.SessionLocal() as db:
        row = _install_row(db, plugin_id)
        if enabled:
            problem = problem_of(_package(db, plugin_id, row.version))
            if problem:
                raise BadRequestError(problem)
        row.enabled = enabled
        row.updated_at = datetime.now(timezone.utc)
        db.commit()
    audit(user_id, "enable" if enabled else "disable", plugin_id, why)


def configure(user_id: int, plugin_id: str, values: dict) -> None:
    with db_session.SessionLocal() as db:
        row = _install_row(db, plugin_id)
        fields = _package(db, plugin_id, row.version).manifest.get("config") or {}
        merged = dict(row.config)
        for key, value in values.items():
            if key not in fields:
                raise BadRequestError(f"Unknown setting: {key}")
            if not value_matches(value, fields[key]["type"]):
                raise BadRequestError(f"'{key}' must be a {fields[key]['type']}")
            if isinstance(value, str) and len(value) > MAX_CONFIG_TEXT:
                raise BadRequestError(f"'{key}' is too long")
            merged[key] = value
        row.config = merged
        row.updated_at = datetime.now(timezone.utc)
        db.commit()
    audit(user_id, "config", plugin_id, f"keys={','.join(sorted(values))}")


def remove(user_id: int, plugin_id: str) -> None:
    """Uninstall and forget every registered version. Files in the folder stay."""
    with db_session.SessionLocal() as db:
        removed = db.execute(
            delete(PluginPackage).where(PluginPackage.plugin_id == plugin_id)
        ).rowcount
        db.execute(delete(PluginInstall).where(PluginInstall.plugin_id == plugin_id))
        db.commit()
    if not removed:
        raise NotFoundError("Plugin not found")
    audit(user_id, "uninstall", plugin_id)


# ---------- reading ----------

def enabled_plugin(plugin_id: str) -> tuple[PluginManifest, str, str, dict]:
    """(manifest, folder, content_hash, config) of a plugin that may run right now.

    A plugin whose files or compatibility no longer match is switched off here.
    """
    with db_session.SessionLocal() as db:
        row = _install_row(db, plugin_id)
        if not row.enabled:
            raise ConflictError("Plugin is not active")
        package = _package(db, plugin_id, row.version)
        problem = problem_of(package)
        result = (
            None if problem else parse_manifest(package.manifest),
            package.folder,
            package.content_hash,
            dict(row.config),
        )
    if problem:
        set_enabled(None, plugin_id, False, problem)
        raise ConflictError(problem)
    return result


def enabled_ids() -> list[str]:
    with db_session.SessionLocal() as db:
        return list(
            db.scalars(
                select(PluginInstall.plugin_id)
                .where(PluginInstall.enabled.is_(True))
                .order_by(PluginInstall.plugin_id)
            ).all()
        )


def catalogue(is_admin: bool) -> list[dict]:
    """Admins see everything registered; other users see only the active plugins."""
    with db_session.SessionLocal() as db:
        packages = db.scalars(select(PluginPackage).order_by(PluginPackage.plugin_id)).all()
        installs = {i.plugin_id: i for i in db.scalars(select(PluginInstall)).all()}
        grouped: dict[str, list[PluginPackage]] = {}
        for package in packages:
            grouped.setdefault(package.plugin_id, []).append(package)

        items = []
        for plugin_id, versions in grouped.items():
            row = installs.get(plugin_id)
            enabled = bool(row and row.enabled)
            if not is_admin and not enabled:
                continue
            versions.sort(key=lambda p: tuple(int(n) for n in p.version.split(".")))
            shown = next((p for p in versions if row and p.version == row.version), versions[-1])
            manifest = shown.manifest
            items.append(
                {
                    "id": plugin_id,
                    "name": manifest["name"],
                    "description": manifest["description"],
                    "type": manifest["type"],
                    "version": shown.version,
                    "versions": [p.version for p in versions] if is_admin else [shown.version],
                    "permissions_by_version": {
                        p.version: p.manifest["permissions"]
                        for p in versions
                        if is_admin or p is shown
                    },
                    "installed_version": row.version if row else None,
                    "enabled": enabled,
                    "tools": [
                        {"name": t["name"], "description": t["description"]}
                        for t in manifest["tools"]
                    ],
                    "config_fields": manifest.get("config", {}) if is_admin else {},
                    "config": dict(row.config) if row and is_admin else {},
                    "problem": problem_of(shown) if is_admin else None,
                }
            )
        return items


def activity(limit: int = 50) -> list[dict]:
    with db_session.SessionLocal() as db:
        rows = db.scalars(
            select(AuditLog)
            .where(AuditLog.action.startswith("plugin_"))
            .order_by(AuditLog.id.desc())
            .limit(limit)
        ).all()
        return [
            {
                "id": r.id,
                "user_id": r.user_id,
                "action": r.action,
                "target": r.target,
                "detail": r.detail,
                "created_at": r.created_at,
            }
            for r in rows
        ]