"""Database side of the voiceprint (Phase 26F). Sync code, scoped by user_id.

Only the embedding (a list of 40 numbers) is stored, never audio. A profile exists only
while the user consents: withdrawing consent and "delete my data" both remove it (the
routes and store.delete_user_data call ``delete_profile``).
"""

from datetime import datetime, timezone

from sqlalchemy import delete, select

from src.db import session as db_session
from src.models.security import VoiceProfile


def save_profile(user_id: int, embedding: list[float], sample_count: int, backend: str) -> None:
    """Create the profile, or replace the existing one (one profile per user)."""
    with db_session.SessionLocal() as db:
        row = db.scalar(select(VoiceProfile).where(VoiceProfile.user_id == user_id))
        now = datetime.now(timezone.utc)
        if row is None:
            db.add(
                VoiceProfile(
                    user_id=user_id,
                    embedding=list(embedding),
                    sample_count=sample_count,
                    backend=backend[:20],
                )
            )
        else:
            row.embedding = list(embedding)
            row.sample_count = sample_count
            row.backend = backend[:20]
            row.updated_at = now
        db.commit()


def get_profile(user_id: int) -> dict | None:
    with db_session.SessionLocal() as db:
        row = db.scalar(select(VoiceProfile).where(VoiceProfile.user_id == user_id))
        if row is None:
            return None
        return {
            "embedding": list(row.embedding),
            "sample_count": row.sample_count,
            "backend": row.backend,
            "updated_at": row.updated_at,
        }


def has_profile(user_id: int) -> bool:
    return get_profile(user_id) is not None


def delete_profile(user_id: int) -> bool:
    """True if a profile existed and is now gone."""
    with db_session.SessionLocal() as db:
        removed = db.execute(
            delete(VoiceProfile).where(VoiceProfile.user_id == user_id)
        ).rowcount
        db.commit()
    return bool(removed)