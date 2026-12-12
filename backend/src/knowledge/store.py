"""Database side of the knowledge graph (Phase 32B). Sync code, run with asyncio.to_thread.

Every read and write is scoped by user_id: one user never sees or changes another
user's facts.
"""

import threading
from collections.abc import Callable
from datetime import datetime, timezone

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session, aliased

from src.core.exceptions import BadRequestError
from src.db import session as db_session
from src.knowledge.facts import (
    ENTITY_TYPES,
    MAX_NAME,
    PREDICATES,
    SELF_KEY,
    SELF_WORDS,
    SINGLE_VALUE,
    Fact,
    clean_name,
    name_key,
)
from src.models.knowledge import KgEntity, KgRelation, KgSource
from src.models.memory import Memory
from src.rag import store as rag_store
from src.security.redaction import find_sensitive, redact_text

STATUS_PENDING = "pending"
STATUS_APPROVED = "approved"
STATUS_REJECTED = "rejected"
# The old value after a conflict was resolved: kept as history
STATUS_SUPERSEDED = "superseded"
STATUSES = (STATUS_PENDING, STATUS_APPROVED, STATUS_REJECTED, STATUS_SUPERSEDED)
# Facts that still claim to be true
LIVE_STATUSES = (STATUS_PENDING, STATUS_APPROVED)

MAX_EXPORT = 1000
MAX_EDGES = 100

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
    user_id: int,
    source_type: str,
    source_id: str,
    text: str,
    facts: list[Fact],
    cancelled: Callable[[], bool] | None = None,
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
        # Checked inside the lock: nothing is written after "delete my data"
        if cancelled and cancelled():
            return 0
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


# ---------- 32C: search, graph, corrections, conflicts, privacy ----------


def _entity_dict(row: KgEntity) -> dict:
    return {"id": row.id, "name": row.name, "type": row.type}


def search_entities(user_id: int, text: str, limit: int = 20) -> list[dict]:
    """Entities whose name contains the text. % and _ are treated as normal letters."""
    needle = name_key(text)
    if not needle:
        return []
    with db_session.SessionLocal() as db:
        rows = db.scalars(
            select(KgEntity)
            .where(
                KgEntity.user_id == user_id,
                KgEntity.key.contains(needle, autoescape=True),
            )
            .order_by(func.length(KgEntity.key), KgEntity.key)
            .limit(limit)
        ).all()
        return [_entity_dict(row) for row in rows]


def neighbourhood(user_id: int, entity_id: int, depth: int = 1) -> dict | None:
    """APPROVED facts around one entity. None when the entity is not this user's."""
    with db_session.SessionLocal() as db:
        center = db.scalar(
            select(KgEntity).where(
                KgEntity.id == entity_id, KgEntity.user_id == user_id
            )
        )
        if center is None:
            return None
        frontier, visited = {center.id}, {center.id}
        rows: dict[int, tuple] = {}
        truncated = False
        for _ in range(depth):
            if not frontier or truncated:
                break
            found = db.execute(
                _relation_query(user_id)
                .where(
                    KgRelation.status == STATUS_APPROVED,
                    or_(
                        KgRelation.subject_id.in_(frontier),
                        KgRelation.object_id.in_(frontier),
                    ),
                )
                .order_by(KgRelation.id)
                .limit(MAX_EDGES + 1)
            ).all()
            reached: set[int] = set()
            for row in found:
                if row[0].id in rows:
                    continue
                if len(rows) >= MAX_EDGES:
                    truncated = True
                    break
                rows[row[0].id] = row
                reached.update((row[0].subject_id, row[0].object_id))
            frontier = reached - visited
            visited |= reached
        nodes = {center.id: _entity_dict(center)}
        for _, subject, obj in rows.values():
            nodes[subject.id] = _entity_dict(subject)
            nodes[obj.id] = _entity_dict(obj)
        return {
            "center": _entity_dict(center),
            "nodes": list(nodes.values()),
            "edges": _to_dicts(db, user_id, list(rows.values())),
            "truncated": truncated,
        }


def list_conflicts(user_id: int) -> list[dict]:
    """Single-value predicates where one subject has two or more live values."""
    with db_session.SessionLocal() as db:
        rows = db.execute(
            _relation_query(user_id)
            .where(
                KgRelation.status.in_(LIVE_STATUSES),
                KgRelation.predicate.in_(SINGLE_VALUE),
            )
            .order_by(KgRelation.subject_id, KgRelation.predicate, KgRelation.id)
        ).all()
        groups: dict[tuple[int, str], list] = {}
        for row in rows:
            groups.setdefault((row[0].subject_id, row[0].predicate), []).append(row)
        return [
            {
                "subject": group[0][1].name,
                "predicate": predicate,
                "facts": _to_dicts(db, user_id, group),
            }
            for (_, predicate), group in groups.items()
            if len(group) > 1
        ]


def _fact(db: Session, user_id: int, relation_id: int) -> dict:
    row = db.execute(
        _relation_query(user_id).where(KgRelation.id == relation_id)
    ).one()
    return _to_dicts(db, user_id, [row])[0]


def resolve_conflict(user_id: int, keep_id: int) -> dict | None:
    """Approve one value; the other live values become history. None: no such fact."""
    with SOURCE_LOCK, db_session.SessionLocal() as db:
        keep = db.scalar(
            select(KgRelation).where(
                KgRelation.id == keep_id, KgRelation.user_id == user_id
            )
        )
        if keep is None:
            return None
        if keep.predicate not in SINGLE_VALUE:
            raise BadRequestError(f"'{keep.predicate}' can have many values")
        others = db.scalars(
            select(KgRelation).where(
                KgRelation.user_id == user_id,
                KgRelation.subject_id == keep.subject_id,
                KgRelation.predicate == keep.predicate,
                KgRelation.id != keep.id,
                KgRelation.status.in_(LIVE_STATUSES),
            )
        ).all()
        now = datetime.now(timezone.utc)
        keep.status, keep.updated_at = STATUS_APPROVED, now
        for other in others:
            other.status, other.updated_at = STATUS_SUPERSEDED, now
        superseded = [other.id for other in others]
        db.commit()
        return {"kept": _fact(db, user_id, keep_id), "superseded": superseded}


def _checked_name(value: str) -> tuple[str, str | None]:
    """A name typed by the user. Returns (name, forced type)."""
    name = clean_name(value)
    if name.casefold() in SELF_WORDS:
        return SELF_KEY, "person"
    if not name or len(name) > MAX_NAME:
        raise BadRequestError(f"A name must be 1 to {MAX_NAME} characters")
    if find_sensitive(name):
        raise BadRequestError("Secrets and personal numbers are not stored in the graph")
    return name, None


def correct_fact(
    user_id: int,
    relation_id: int,
    subject: str | None = None,
    predicate: str | None = None,
    obj: str | None = None,
    object_type: str | None = None,
) -> dict | None:
    """The user fixes a wrong fact. None when the fact does not exist for this user.

    The corrected fact is approved and takes over the sources. The wrong one stays as
    'rejected', so the next extraction does not bring it back as pending.
    """
    if predicate is not None and predicate not in PREDICATES:
        raise BadRequestError("Unknown predicate")
    if object_type is not None and object_type not in ENTITY_TYPES:
        raise BadRequestError("Unknown entity type")
    with SOURCE_LOCK, db_session.SessionLocal() as db:
        row = db.execute(
            _relation_query(user_id).where(KgRelation.id == relation_id)
        ).first()
        if row is None:
            return None
        old, old_subject, old_object = row

        if subject is None:
            new_subject = old_subject
        else:
            name, kind = _checked_name(subject)
            new_subject = _entity(db, user_id, name, kind or "other")
        if obj is None:
            new_object = old_object
        else:
            name, kind = _checked_name(obj)
            new_object = _entity(db, user_id, name, kind or object_type or "other")
        if object_type is not None:
            new_object.type = object_type
        new_predicate = predicate or old.predicate
        if new_subject.id == new_object.id:
            raise BadRequestError("Subject and object must be different")

        now = datetime.now(timezone.utc)
        target = db.scalar(
            select(KgRelation).where(
                KgRelation.user_id == user_id,
                KgRelation.subject_id == new_subject.id,
                KgRelation.predicate == new_predicate,
                KgRelation.object_id == new_object.id,
            )
        )
        if target is None:
            target = KgRelation(
                user_id=user_id,
                subject_id=new_subject.id,
                predicate=new_predicate,
                object_id=new_object.id,
            )
            db.add(target)
        target.status, target.updated_at = STATUS_APPROVED, now
        db.flush()

        if target.id != old.id:
            have = {
                (s.source_type, s.source_id)
                for s in db.scalars(
                    select(KgSource).where(KgSource.relation_id == target.id)
                )
            }
            for source in db.scalars(
                select(KgSource).where(KgSource.relation_id == old.id)
            ).all():
                if (source.source_type, source.source_id) not in have:
                    db.add(
                        KgSource(
                            user_id=user_id,
                            relation_id=target.id,
                            source_type=source.source_type,
                            source_id=source.source_id,
                            snippet=source.snippet,
                        )
                    )
            old.status, old.updated_at = STATUS_REJECTED, now
        db.commit()
        return _fact(db, user_id, target.id)


def export_all(user_id: int) -> list[dict]:
    """All facts of one user, newest first, for the privacy export (capped)."""
    return list_facts(user_id, limit=MAX_EXPORT)[0]


def delete_all(user_id: int) -> int:
    """Delete the whole graph of one user. Returns how many facts were removed.

    Memories and documents are not touched.
    """
    with SOURCE_LOCK, db_session.SessionLocal() as db:
        db.execute(delete(KgSource).where(KgSource.user_id == user_id))
        removed = db.execute(
            delete(KgRelation).where(KgRelation.user_id == user_id)
        ).rowcount
        db.execute(delete(KgEntity).where(KgEntity.user_id == user_id))
        db.commit()
        return removed