from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class PluginPackage(Base):
    """One registered version of a plugin."""

    __tablename__ = "plugin_packages"
    __table_args__ = (UniqueConstraint("plugin_id", "version", name="uq_plugin_version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    plugin_id: Mapped[str] = mapped_column(String(30), index=True)
    version: Mapped[str] = mapped_column(String(20))
    manifest: Mapped[dict] = mapped_column(JSON)
    # Folder name inside PLUGINS_DIR (mcp_local). Empty for uploaded utcp_http manifests.
    folder: Mapped[str] = mapped_column(String(100), default="")
    content_hash: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class PluginInstall(Base):
    """The installed version of a plugin and what the admin allowed it to do."""

    __tablename__ = "plugin_installs"

    id: Mapped[int] = mapped_column(primary_key=True)
    plugin_id: Mapped[str] = mapped_column(String(30), unique=True, index=True)
    version: Mapped[str] = mapped_column(String(20))
    permissions: Mapped[list] = mapped_column(JSON)
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    installed_by: Mapped[int] = mapped_column(Integer)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)