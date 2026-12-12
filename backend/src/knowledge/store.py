"""Database side of the knowledge graph (Phase 32B). Sync code, run with asyncio.to_thread.

Every read and write is scoped by user_id: one user never sees or changes another
user's facts.
"""

import threading
from datetime import datetime, timezone

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, aliased

from src.db import session as db_session
from src.knowledge.facts import Fact, name_key
from src.models.knowledge import KgEntity, KgRelation, KgSource
from src.models.memory import Memory
from src.rag import store as rag_store
from src.security.redaction import redact_text

STATUS_PENDING = "pending"
STATUS_APPROVED = "approved"
STATUS_REJECTED = "rejected"
STATUSES = (STATUS_PENDING, STATUS_APPROVED, STATUS_REJECTED)

SOURCE_MEMORY = "memory"
SOURCE_DOCUMENT = "document"

MAX_SNIPPET = 300

# Saving facts and removing a source must not happen at the same moment, otherwise a
# just-deleted memory or document could leave facts behind. One server process, so a
# thread lock is enough.
SOURCE_LOCK = threading.RLock()


def _source_exists(db: Session, user_id: int, source_type: str, source_id: str) -> bool:
    if source_type == SOURCE_MEMORY:
        found = db.scalar(
            select(Memory.id).where(
                Memory.id == int(source_id), Memory.user_id == user_id
            )
        )
        return found is not None
    try:
        rag_store.read_meta(user_id, source_id)
    except Exception:
        return False
    return True


def _entity(db: Session, user_id: int, name: str, kind: str) -> KgEntity:
    key = name_key(name)
    row = db.scalar(
        select(KgEntity).where(KgEntity.user_id == user_id, KgEntity.key == key)
    )
    if row is None:
        row = KgEntity(user_id=user_id, name=name, key=key, type=kind)
        db.add(row)
        db.flush()
    elif row.type == "other" and kind != "other":
        row.type = kind
    return row


def save_facts(
    user_id: int, source_type: str, source_id: str, text: str, facts: list[Fact]
) -> int:
    """Store facts as pending. Returns how many NEW relations were created.

    A fact that already exists only gets one more source; its status is not changed, so
    a rejected fact stays rejected.
    """
    if not facts:
        return 0
    snippet = redact_text(" ".join(text.split()), pii=True)[:MAX_SNIPPET]
    added = 0
    with SOURCE_LOCK, db_session.SessionLocal() as db:
        if not _source_exists(db, user_id, source_type, source_id):
            return 0
        for fact in facts:
            subject = _entity(db, user_id, fact.subject, fact.subject_type)
            obj = _entity(db, user_id, fact.object, fact.object_type)
            relation = db.scalar(
                select(KgRelation).where(
                    KgRelation.user_id == user_id,
                    KgRelation.subject_id == subject.id,
                    KgRelation.predicate == fact.predicate,
                    KgRelation.object_id == obj.id,
                )
            )
            if relation is None:
                relation = KgRelation(
                    user_id=user_id,
                    subject_id=subject.id,
                    predicate=fact.predicate,
                    object_id=obj.id,
                    status=STATUS_PENDING,
                )
                db.add(relation)
                db.flush()
                added += 1
            known = db.scalar(
                select(KgSource.id).where(
                    KgSource.relation_id == relation.id,
                    KgSource.source_type == source_type,
                    KgSource.source_id == source_id,
                )
            )
            if known is None:
                db.add(
                    KgSource(
                        user_id=user_id,
                        relation_id=relation.id,
                        source_type=source_type,
                        source_id=source_id,
                        snippet=snippet,
                    )
                )
                db.flush()
        db.commit()
    return added


def _relation_query(user_id: int):
    subject, obj = aliased(KgEntity), aliased(KgEntity)
    query = (
        select(KgRelation, subject, obj)
        .join(subject, subject.id == KgRelation.subject_id)
        .join(obj, obj.id == KgRelation.object_id)
        .where(
            KgRelation.user_id == user_id,
            subject.user_id == user_id,
            obj.user_id == user_id,
        )
    )
    return query


def _to_dicts(db: Session, user_id: int, rows) -> list[dict]:
    ids = [relation.id for relation, _, _ in rows]
    sources: dict[int, list[dict]] = {}
    if ids:
        found = db.scalars(
            select(KgSource)
            .where(KgSource.user_id == user_id, KgSource.relation_id.in_(ids))
            .order_by(KgSource.id)
        ).all()
        for source in found:
            sources.setdefault(source.relation_id, []).append(
                {
                    "source_type": source.source_type,
                    "source_id": source.source_id,
                    "snippet": source.snippet,
                }
            )
    return [
        {
            "id": relation.id,
            "subject": subject.name,
            "subject_type": subject.type,
            "predicate": relation.predicate,
            "object": obj.name,
            "object_type": obj.type,
            "status": relation.status,
            "created_at": relation.created_at,
            "sources": sources.get(relation.id, []),
        }
        for relation, subject, obj in rows
    ]


def list_facts(
    user_id: int, status: str | None = None, limit: int = 100, offset: int = 0
) -> tuple[list[dict], int]:
    count = select(func.count()).select_from(KgRelation).where(KgRelation.user_id == user_id)
    query = _relation_query(user_id)
    if status:
        count = count.where(KgRelation.status == status)
        query = query.where(KgRelation.status == status)
    with db_session.SessionLocal() as db:
        total = db.scalar(count) or 0
        rows = db.execute(
            query.order_by(KgRelation.id.desc()).limit(limit).offset(offset)
        ).all()
        return _to_dicts(db, user_id, rows), total


def set_status(user_id: int, relation_id: int, status: str) -> dict | None:
    """Approve or reject. None when the fact does not exist for this user."""
    if status not in STATUSES:
        raise ValueError(f"Unknown status: {status}")
    with db_session.SessionLocal() as db:
        row = db.execute(
            _relation_query(user_id).where(KgRelation.id == relation_id)
        ).first()
        if row is None:
            return None
        row[0].status = status
        row[0].updated_at = datetime.now(timezone.utc)
        db.commit()
        row = db.execute(
            _relation_query(user_id).where(KgRelation.id == relation_id)
        ).one()
        return _to_dicts(db, user_id, [row])[0]


def _remove_orphans(db: Session, user_id: int) -> None:
    """Delete relations without a source, then entities without a relation."""
    with_source = select(KgSource.relation_id).where(KgSource.user_id == user_id)
    db.execute(
        delete(KgRelation).where(
            KgRelation.user_id == user_id, KgRelation.id.not_in(with_source)
        )
    )
    subjects = select(KgRelation.subject_id).where(KgRelation.user_id == user_id)
    objects = select(KgRelation.object_id).where(KgRelation.user_id == user_id)
    db.execute(
        delete(KgEntity).where(
            KgEntity.user_id == user_id,
            KgEntity.id.not_in(subjects),
            KgEntity.id.not_in(objects),
        )
    )


def remove_source_in(db: Session, user_id: int, source_type: str, source_id: str) -> None:
    """Forget what came from one source, inside the caller's transaction (no commit).

    A fact that another source also states stays. Hold SOURCE_LOCK until the commit.
    """
    db.execute(
        delete(KgSource).where(
            KgSource.user_id == user_id,
            KgSource.source_type == source_type,
            KgSource.source_id == source_id,
        )
    )
    _remove_orphans(db, user_id)


def remove_source(user_id: int, source_type: str, source_id: str) -> None:
    with SOURCE_LOCK, db_session.SessionLocal() as db:
        remove_source_in(db, user_id, source_type, source_id)
        db.commit()


def delete_fact(user_id: int, relation_id: int) -> bool:
    with db_session.SessionLocal() as db:
        relation = db.scalar(
            select(KgRelation).where(
                KgRelation.id == relation_id, KgRelation.user_id == user_id
            )
        )
        if relation is None:
            return False
        db.execute(delete(KgSource).where(KgSource.relation_id == relation.id))
        db.delete(relation)
        db.flush()
        _remove_orphans(db, user_id)
        db.commit()
        return True