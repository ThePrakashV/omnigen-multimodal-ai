from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.db import session as db_session
from src.models.security import AuditLog, ConsentRecord, SecurityEvent, VoiceProfile
from src.models.user import User
from src.security import store, voice_store


@pytest.fixture
def db(monkeypatch):
    """A throw-away in-memory SQLite database with only the tables these tests need."""
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    for model in (SecurityEvent, AuditLog, ConsentRecord, VoiceProfile, User):
        model.__table__.create(bind=engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    monkeypatch.setattr(db_session, "SessionLocal", factory)
    yield factory
    engine.dispose()


def test_events_are_listed_newest_first_and_only_for_their_user(db):
    store.record_event(7, "injection", "blocked", "ignore_previous")
    store.record_event(8, "rate_limited", "blocked", "")
    store.record_event(7, "tool_approval", "flagged", "write_file")
    mine = store.list_events(7)
    assert [e["kind"] for e in mine] == ["tool_approval", "injection"]
    assert {e["user_id"] for e in mine} == {7}
    assert store.count_events(7) == 2 and store.count_events(None) == 3


def test_event_detail_is_redacted_and_clipped(db):
    store.record_event(7, "x" * 100, "y" * 100, "token=supersecretvalue123 " + "z" * 500)
    row = store.list_events(7)[0]
    assert "supersecretvalue123" not in row["detail"]
    assert len(row["detail"]) <= 200 and len(row["kind"]) <= 40 and len(row["action"]) <= 30


def test_paging_limit_and_offset(db):
    for index in range(5):
        store.record_event(7, f"k{index}", "a", "")
    assert [e["kind"] for e in store.list_events(7, limit=2)] == ["k4", "k3"]
    assert [e["kind"] for e in store.list_events(7, limit=2, offset=2)] == ["k2", "k1"]
    assert len(store.list_events(7, limit=10_000)) == 5  # the page size is capped, not an error
    assert len(store.list_events(7, limit=0)) == 1  # at least one row


def test_audit_rows_are_listed_for_their_user_only(db):
    store.record_audit(7, "tool_approved", "write_file", "token=abc123456789")
    store.record_audit(8, "tool_denied", "write_file")
    mine = store.list_audit(7)
    assert [a["action"] for a in mine] == ["tool_approved"]
    assert "abc123456789" not in mine[0]["detail"] + mine[0]["target"]


def test_consent_is_off_until_given_and_can_be_revoked(db):
    assert store.get_consents(7) == {"voice_biometrics": False}
    assert store.has_consent(7, "voice_biometrics") is False
    store.set_consent(7, "voice_biometrics", True)
    assert store.has_consent(7, "voice_biometrics") is True
    assert store.has_consent(8, "voice_biometrics") is False
    store.set_consent(7, "voice_biometrics", False)
    assert store.has_consent(7, "voice_biometrics") is False


def test_consent_keeps_one_row_per_purpose_and_writes_audit_rows(db):
    store.set_consent(7, "voice_biometrics", True)
    store.set_consent(7, "voice_biometrics", False)
    with db() as session:
        assert session.query(ConsentRecord).count() == 1
    assert [a["action"] for a in store.list_audit(7)] == ["consent_revoked", "consent_granted"]


def test_unknown_consent_purpose_is_refused(db):
    with pytest.raises(ValueError):
        store.set_consent(7, "mind_reading", True)


def test_export_contains_only_my_data(db):
    store.record_event(7, "injection", "blocked", "")
    store.record_event(8, "injection", "blocked", "")
    store.record_audit(7, "tool_approved", "write_file")
    store.set_consent(7, "voice_biometrics", True)
    data = store.export_user_data(7)
    assert len(data["events"]) == 1 and {e["user_id"] for e in data["events"]} == {7}
    assert {a["user_id"] for a in data["audit"]} == {7}
    assert data["consents"] == {"voice_biometrics": True}


def test_delete_my_data_removes_my_events_and_consents_but_keeps_the_audit_trail(db):
    store.record_event(7, "injection", "blocked", "")
    store.record_event(8, "injection", "blocked", "")
    store.set_consent(7, "voice_biometrics", True)
    result = store.delete_user_data(7)
    assert result == {"events": 1, "consents": 1}
    assert store.list_events(7) == []
    assert store.has_consent(7, "voice_biometrics") is False
    assert len(store.list_events(8)) == 1  # somebody else's data is untouched
    actions = [a["action"] for a in store.list_audit(7)]
    assert "privacy_delete" in actions and "consent_granted" in actions


def test_purge_old_removes_only_rows_past_their_retention_time(db):
    old = datetime.now(timezone.utc) - timedelta(days=100)
    with db() as session:
        session.add(SecurityEvent(user_id=7, kind="old", action="a", detail="", created_at=old))
        session.add(AuditLog(user_id=7, action="old_audit", created_at=old))
        session.commit()
    store.record_event(7, "fresh", "a", "")
    removed = store.purge_old(event_days=90, audit_days=365)
    assert removed == {"events": 1, "audit": 0}  # 100 days is still inside the audit time
    assert [e["kind"] for e in store.list_events(7)] == ["fresh"]
    assert store.purge_old(event_days=90, audit_days=50)["audit"] == 1


def test_user_is_active_follows_the_users_table(db):
    with db() as session:
        session.add(User(id=1, email="a@b.com", full_name="A", hashed_password="x", is_active=True))
        session.add(User(id=2, email="c@d.com", full_name="C", hashed_password="x", is_active=False))
        session.commit()
    assert store.user_is_active(1) is True
    assert store.user_is_active(2) is False
    assert store.user_is_active(99) is False


def test_withdrawing_voice_consent_deletes_the_voiceprint_at_once(db):
    store.set_consent(7, "voice_biometrics", True)
    voice_store.save_profile(7, [1.0, 0.0], 3, "mfcc-v1")
    voice_store.save_profile(8, [0.0, 1.0], 3, "mfcc-v1")
    store.set_consent(7, "voice_biometrics", True)  # granting again keeps the profile
    assert voice_store.has_profile(7) is True
    store.set_consent(7, "voice_biometrics", False)
    assert voice_store.has_profile(7) is False
    assert voice_store.has_profile(8) is True  # somebody else's profile is untouched
    assert store.list_audit(7)[0]["detail"] == "voice profile deleted"


def test_delete_my_data_also_deletes_my_voiceprint(db):
    voice_store.save_profile(7, [1.0, 0.0], 3, "mfcc-v1")
    voice_store.save_profile(8, [0.0, 1.0], 3, "mfcc-v1")
    assert store.delete_user_data(7) == {"events": 0, "consents": 0}
    assert voice_store.has_profile(7) is False and voice_store.has_profile(8) is True
    assert "voice=1" in store.list_audit(7)[0]["detail"]