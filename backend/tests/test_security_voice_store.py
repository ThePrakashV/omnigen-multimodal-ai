import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.db import session as db_session
from src.models.security import VoiceProfile
from src.security import voice_store


@pytest.fixture
def db(monkeypatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    VoiceProfile.__table__.create(bind=engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    monkeypatch.setattr(db_session, "SessionLocal", factory)
    yield factory
    engine.dispose()


def test_a_profile_can_be_saved_and_read_back_exactly(db):
    vector = [0.1, -0.25, 3.0e-5, 1.0]
    voice_store.save_profile(7, vector, 3, "mfcc-v1")
    profile = voice_store.get_profile(7)
    assert profile["embedding"] == vector
    assert profile["sample_count"] == 3 and profile["backend"] == "mfcc-v1"


def test_saving_again_replaces_the_profile_and_keeps_one_row(db):
    voice_store.save_profile(7, [1.0, 0.0], 3, "mfcc-v1")
    voice_store.save_profile(7, [0.0, 1.0], 5, "mfcc-v1")
    assert voice_store.get_profile(7)["embedding"] == [0.0, 1.0]
    assert voice_store.get_profile(7)["sample_count"] == 5
    with db() as session:
        assert session.query(VoiceProfile).count() == 1


def test_a_profile_belongs_to_its_user_only(db):
    voice_store.save_profile(7, [1.0, 0.0], 3, "mfcc-v1")
    assert voice_store.get_profile(8) is None
    assert voice_store.has_profile(7) is True and voice_store.has_profile(8) is False


def test_delete_removes_only_that_users_profile(db):
    voice_store.save_profile(7, [1.0, 0.0], 3, "mfcc-v1")
    voice_store.save_profile(8, [0.0, 1.0], 3, "mfcc-v1")
    assert voice_store.delete_profile(7) is True
    assert voice_store.get_profile(7) is None
    assert voice_store.get_profile(8) is not None


def test_deleting_a_missing_profile_returns_false(db):
    assert voice_store.delete_profile(99) is False


def test_the_backend_name_is_clipped_to_the_column_size(db):
    voice_store.save_profile(7, [1.0], 3, "x" * 100)
    assert len(voice_store.get_profile(7)["backend"]) == 20