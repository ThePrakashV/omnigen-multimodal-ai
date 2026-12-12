"""Knowledge graph tables (Phase 32B).

Entities are the nodes, relations are the edges, sources say where an edge came from
(one saved memory or one document). Every row carries user_id.
"""

from datetime import datetime, timezone

from sqlalchemy import DateTime, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.db.base import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class KgEntity(Base):
    """One node: a person, place, project, technology ... of one user."""

    __tablename__ = "kg_entities"
    __table_args__ = (UniqueConstraint("user_id", "key", name="uq_kg_entity_user_key"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(100))
    # Lower-case form of the name, used to find the same entity again
    key: Mapped[str] = mapped_column(String(100))
    type: Mapped[str] = mapped_column(String(20), default="other")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class KgRelation(Base):
    """One edge: subject -> predicate -> object. status: pending, approved or rejected."""

    __tablename__ = "kg_relations"
    __table_args__ = (
        UniqueConstraint(
            "user_id", "subject_id", "predicate", "object_id", name="uq_kg_relation_triple"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    subject_id: Mapped[int] = mapped_column(
        ForeignKey("kg_entities.id", ondelete="CASCADE"), index=True
    )
    predicate: Mapped[str] = mapped_column(String(30))
    object_id: Mapped[int] = mapped_column(
        ForeignKey("kg_entities.id", ondelete="CASCADE"), index=True
    )
    status: Mapped[str] = mapped_column(String(10), default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class KgSource(Base):
    """Where a relation came from. A relation lives only while it has a source."""

    __tablename__ = "kg_sources"
    __table_args__ = (
        UniqueConstraint(
            "relation_id", "source_type", "source_id", name="uq_kg_source_once"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    relation_id: Mapped[int] = mapped_column(
        ForeignKey("kg_relations.id", ondelete="CASCADE"), index=True
    )
    source_type: Mapped[str] = mapped_column(String(10))
    source_id: Mapped[str] = mapped_column(String(40), index=True)
    snippet: Mapped[str] = mapped_column(String(300), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)