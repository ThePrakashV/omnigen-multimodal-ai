"""Database side of the security features (Phase 26D-1). Sync code: same pattern as
src/memory/long_term.py. Async callers use asyncio.to_thread.

Tables: security_events (findings), audit_logs (what people did), consent_records.

Rules:
  * every read and write is scoped by user_id: one user never sees another user's rows;
  * text is redacted and clipped before it is stored;
  * audit_logs are append-only: there is no update and no delete for a single row. Only
    the retention cleanup (purge_old) removes old rows. "Delete my data" removes a user's
    events and consents, and leaves the audit trail (plus one row that says it happened).
"""

import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, func, select

from src.db import session as db_session
from src.models.security import AuditLog, ConsentRecord, SecurityEvent, VoiceProfile
from src.models.user import User
from src.security import events
from src.security.redaction import redact_text

logger = logging.getLogger("omnigen.security.store")

EVENT_RETENTION_DAYS = 90
AUDIT_RETENTION_DAYS = 365
MAX_PAGE = 200
MAX_EXPORT = 1000
VOICE_PURPOSE = "voice_biometrics"
CONSENT_PURPOSES = (VOICE_PURPOSE,)


def _clip(text, limit: int) -> str:
    text = "" if text is None else str(text)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _clean(text, limit: int) -> str:
    return _clip(redact_text(_clip(text, limit * 2)), limit)


def _page(limit: int) -> int:
    return max(1, min(int(limit), MAX_PAGE))


def _event_dict(row: SecurityEvent) -> dict:
    return {
        "id": row.id,
        "user_id": row.user_id,
        "kind": row.kind,
        "action": row.action,
        "detail": row.detail,
        "created_at": row.created_at,
    }


def _audit_dict(row: AuditLog) -> dict:
    return {
        "id": row.id,
        "user_id": row.user_id,
        "action": row.action,
        "target": row.target,
        "detail": row.detail,
        "created_at": row.created_at,
    }


# ---------- events ----------

def record_event(user_id: int | None, kind: str, action: str, detail: str = "") -> None:
    with db_session.SessionLocal() as db:
        db.add(
            SecurityEvent(
                user_id=user_id,
                kind=_clip(kind, 40),
                action=_clip(action, 30),
                detail=_clean(detail, 200),
            )
        )
        db.commit()


def list_events(user_id: int | None, limit: int = 50, offset: int = 0) -> list[dict]:
    """Newest first. ``user_id=None`` means every user (admin view only)."""
    query = select(SecurityEvent).order_by(SecurityEvent.id.desc())
    if user_id is not None:
        query = query.where(SecurityEvent.user_id == user_id)
    with db_session.SessionLocal() as db:
        rows = db.scalars(query.limit(_page(limit)).offset(max(0, int(offset)))).all()
        return [_event_dict(row) for row in rows]


def count_events(user_id: int | None) -> int:
    query = select(func.count()).select_from(SecurityEvent)
    if user_id is not None:
        query = query.where(SecurityEvent.user_id == user_id)
    with db_session.SessionLocal() as db:
        return db.scalar(query) or 0


# ---------- audit ----------

def _audit_row(user_id: int | None, action: str, target: str, detail: str) -> AuditLog:
    return AuditLog(
        user_id=user_id,
        action=_clip(action, 60),
        target=_clean(target, 100),
        detail=_clean(detail, 300),
    )


def record_audit(user_id: int | None, action: str, target: str = "", detail: str = "") -> None:
    with db_session.SessionLocal() as db:
        db.add(_audit_row(user_id, action, target, detail))
        db.commit()


def list_audit(user_id: int | None, limit: int = 50, offset: int = 0) -> list[dict]:
    query = select(AuditLog).order_by(AuditLog.id.desc())
    if user_id is not None:
        query = query.where(AuditLog.user_id == user_id)
    with db_session.SessionLocal() as db:
        rows = db.scalars(query.limit(_page(limit)).offset(max(0, int(offset)))).all()
        return [_audit_dict(row) for row in rows]


# ---------- consent ----------

def get_consents(user_id: int) -> dict[str, bool]:
    with db_session.SessionLocal() as db:
        rows = db.scalars(select(ConsentRecord).where(ConsentRecord.user_id == user_id)).all()
    given = {row.purpose: bool(row.granted) for row in rows}
    return {purpose: given.get(purpose, False) for purpose in CONSENT_PURPOSES}


def has_consent(user_id: int, purpose: str) -> bool:
    return get_consents(user_id).get(purpose, False)


def set_consent(user_id: int, purpose: str, granted: bool) -> None:
    if purpose not in CONSENT_PURPOSES:
        raise ValueError(f"Unknown consent purpose: {purpose}")
    with db_session.SessionLocal() as db:
        row = db.scalar(
            select(ConsentRecord).where(
                ConsentRecord.user_id == user_id, ConsentRecord.purpose == purpose
            )
        )
        if row is None:
            db.add(ConsentRecord(user_id=user_id, purpose=purpose, granted=granted))
        else:
            row.granted = granted
            row.updated_at = datetime.now(timezone.utc)
        detail = ""
        if purpose == VOICE_PURPOSE and not granted:
            # Withdrawing consent removes the voiceprint in the SAME transaction
            removed = db.execute(
                delete(VoiceProfile).where(VoiceProfile.user_id == user_id)
            ).rowcount
            detail = "voice profile deleted" if removed else ""
        db.add(
            _audit_row(
                user_id,
                "consent_granted" if granted else "consent_revoked",
                purpose,
                detail,
            )
        )
        db.commit()


# ---------- privacy: export and delete ----------

def export_user_data(user_id: int) -> dict:
    """Everything the security module stores about this user (newest first, capped)."""
    return {
        "events": list_events(user_id, MAX_EXPORT),
        "audit": list_audit(user_id, MAX_EXPORT),
        "consents": get_consents(user_id),
    }


def delete_user_data(user_id: int) -> dict[str, int]:
    """Delete this user's events, consents and voiceprint. The audit trail stays (plus one row)."""
    with db_session.SessionLocal() as db:
        events_deleted = db.execute(
            delete(SecurityEvent).where(SecurityEvent.user_id == user_id)
        ).rowcount
        consents_deleted = db.execute(
            delete(ConsentRecord).where(ConsentRecord.user_id == user_id)
        ).rowcount
        voice_deleted = db.execute(
            delete(VoiceProfile).where(VoiceProfile.user_id == user_id)
        ).rowcount
        db.add(
            _audit_row(
                user_id,
                "privacy_delete",
                "security_data",
                f"events={events_deleted} consents={consents_deleted} voice={voice_deleted}",
            )
        )
        db.commit()
    return {"events": events_deleted, "consents": consents_deleted}


# ---------- retention and helpers ----------

def purge_old(
    event_days: int = EVENT_RETENTION_DAYS, audit_days: int = AUDIT_RETENTION_DAYS
) -> dict[str, int]:
    now = datetime.now(timezone.utc)
    with db_session.SessionLocal() as db:
        removed_events = db.execute(
            delete(SecurityEvent).where(
                SecurityEvent.created_at < now - timedelta(days=event_days)
            )
        ).rowcount
        removed_audit = db.execute(
            delete(AuditLog).where(AuditLog.created_at < now - timedelta(days=audit_days))
        ).rowcount
        db.commit()
    return {"events": removed_events, "audit": removed_audit}


def user_is_active(user_id: int) -> bool:
    """Does this user still exist and is active? (a JWT stays valid until it expires)"""
    with db_session.SessionLocal() as db:
        user = db.get(User, user_id)
        return bool(user is not None and user.is_active)


# ---------- application startup / shutdown ----------

def _write_event(event: events.SecurityEventData) -> None:
    record_event(event.user_id, event.kind, event.action, event.detail)


def start_event_recording() -> None:
    """Install the database sink and remove events older than the retention time."""
    events.set_sink(events.ThreadedSink(_write_event))
    try:
        removed = purge_old()
        if removed["events"] or removed["audit"]:
            logger.info("Security retention cleanup: %s", removed)
    except Exception:
        logger.warning("Security retention cleanup failed", exc_info=True)


def stop_event_recording() -> None:
    sink = events.get_sink()
    events.set_sink(None)
    if isinstance(sink, events.ThreadedSink):
        sink.shutdown()