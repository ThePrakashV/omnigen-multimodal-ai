import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.deps import get_current_user
from src.api.routes import security as security_route
from src.core.exceptions import register_exception_handlers
from src.db import session as db_session
from src.models.assistant import AssistantTask
from src.models.knowledge import KgEntity, KgRelation, KgSource
from src.models.model_registry import ModelVersion, RegisteredModel
from src.models.security import AuditLog, ConsentRecord, SecurityEvent, VoiceProfile
from src.models.simulation import SimulationRun
from src.models.task import TaskRun
from src.models.workflow import Workflow, WorkflowRun
from src.models.workspace import (
    Workspace,
    WorkspaceActivity,
    WorkspaceItem,
    WorkspaceMember,
)
from src.security import store, voice_store
from src.security import voiceprint as vp
from src.security.ratelimit import SlidingWindowLimiter


def voice(f0, formants, seconds=3.0, seed=0, noise=0.01) -> np.ndarray:
    """A synthetic 'speaker': harmonics of f0 shaped by formants, with a little vibrato."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * vp.SAMPLE_RATE)) / vp.SAMPLE_RATE
    pitch = f0 * (1 + 0.02 * np.sin(2 * np.pi * 3 * t + rng.uniform(0, 6)))
    phase = 2 * np.pi * np.cumsum(pitch) / vp.SAMPLE_RATE
    signal = np.zeros_like(t)
    for harmonic in range(1, 40):
        freq = f0 * harmonic
        if freq > 7500:
            break
        gain = sum(np.exp(-0.5 * ((freq - fc) / 150.0) ** 2) for fc in formants) + 0.05
        signal += gain * np.sin(harmonic * phase + rng.uniform(0, 6))
    signal = signal / np.max(np.abs(signal)) * 0.3
    envelope = 0.6 + 0.4 * np.sin(2 * np.pi * 2 * t + rng.uniform(0, 6)) ** 2
    return (signal * envelope + rng.normal(0, noise, len(t))).astype(np.float32)


ALICE = (120, (700, 1200, 2600))
BOB = (210, (400, 2200, 3000))


def wav_bytes(samples: np.ndarray, channels=1) -> bytes:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(pcm)
    return buffer.getvalue()


def upload(name: str, data: bytes):
    return ("files", (name, data, "audio/wav"))


def alice_files(seeds=(1, 2, 3)):
    return [upload(f"a{s}.wav", wav_bytes(voice(*ALICE, seed=s))) for s in seeds]


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    for model in (
        SecurityEvent, AuditLog, ConsentRecord, VoiceProfile, KgEntity, KgRelation, KgSource,
        AssistantTask, RegisteredModel, ModelVersion, Workflow, WorkflowRun, TaskRun, SimulationRun,
        Workspace, WorkspaceMember, WorkspaceItem, WorkspaceActivity,
    ):
        model.__table__.create(bind=engine)
    monkeypatch.setattr(
        db_session, "SessionLocal", sessionmaker(bind=engine, autoflush=False, autocommit=False)
    )
    monkeypatch.setattr(security_route, "_verify_limiter", SlidingWindowLimiter(10, 60.0))
    yield
    engine.dispose()


def make_client(user_id=7) -> TestClient:
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(security_route.router)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=user_id, role="user")
    return TestClient(app)


def give_consent(client: TestClient) -> None:
    response = client.put("/security/consents/voice_biometrics", json={"granted": True})
    assert response.status_code == 200


def enroll(client: TestClient):
    return client.post("/security/voice/enroll", files=alice_files())


def verify_with(client: TestClient, samples: np.ndarray):
    return client.post(
        "/security/voice/verify", files={"file": ("v.wav", wav_bytes(samples), "audio/wav")}
    )


def test_status_before_anything_is_off_and_marked_experimental():
    body = make_client().get("/security/voice/status").json()
    assert body["consent"] is False and body["enrolled"] is False
    assert body["sample_count"] == 0 and body["backend"] is None
    assert body["min_samples"] == 3 and body["max_samples"] == 5
    assert body["experimental"] is True


def test_enrolling_without_consent_is_forbidden_and_stores_nothing():
    client = make_client()
    response = enroll(client)
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"
    assert voice_store.has_profile(7) is False


def test_enrolling_with_consent_stores_a_voiceprint_and_an_audit_row():
    client = make_client()
    give_consent(client)
    response = enroll(client)
    assert response.status_code == 200
    body = response.json()
    assert body["consent"] is True and body["enrolled"] is True
    assert body["sample_count"] == 3 and body["backend"] == "mfcc-v1"
    profile = voice_store.get_profile(7)
    assert len(profile["embedding"]) == vp.EMBEDDING_SIZE
    audit = store.list_audit(7)[0]
    assert (audit["action"], audit["detail"]) == ("voice_enrolled", "samples=3")


def test_enrollment_needs_between_three_and_five_recordings():
    client = make_client()
    give_consent(client)
    for seeds in ((1, 2), (1, 2, 3, 4, 5, 6)):
        response = client.post("/security/voice/enroll", files=alice_files(seeds))
        assert response.status_code == 400
        assert response.json()["error"]["details"]["code"] == "wrong_number_of_files"
    assert voice_store.has_profile(7) is False


def test_a_wrong_format_recording_is_named_by_its_position():
    client = make_client()
    give_consent(client)
    files = alice_files((1, 2)) + [upload("stereo.wav", wav_bytes(voice(*ALICE), channels=2))]
    response = client.post("/security/voice/enroll", files=files)
    assert response.status_code == 400
    details = response.json()["error"]["details"]
    assert details["code"] == "bad_audio" and details["file"] == 3


def test_a_recording_that_is_too_short_is_refused():
    client = make_client()
    give_consent(client)
    files = alice_files((1, 2)) + [upload("short.wav", wav_bytes(voice(*ALICE, seconds=1.0)))]
    response = client.post("/security/voice/enroll", files=files)
    assert response.status_code == 400
    assert response.json()["error"]["details"] == {"code": "too_short", "file": 3}


def test_the_same_speaker_matches():
    client = make_client()
    give_consent(client)
    enroll(client)
    body = verify_with(client, voice(*ALICE, seed=9)).json()
    assert body["match"] is True and body["score"] > 0.99
    assert body["experimental"] is True and body["threshold"] == vp.DEFAULT_THRESHOLD
    assert store.list_audit(7)[0]["detail"] == "match"


def test_another_speaker_does_not_match():
    client = make_client()
    give_consent(client)
    enroll(client)
    body = verify_with(client, voice(*BOB, seed=9)).json()
    assert body["match"] is False and body["score"] < vp.DEFAULT_THRESHOLD
    assert store.list_audit(7)[0]["detail"] == "no_match"


def test_verifying_needs_consent_and_a_profile():
    client = make_client()
    assert verify_with(client, voice(*ALICE)).status_code == 403
    give_consent(client)
    response = verify_with(client, voice(*ALICE))
    assert response.status_code == 404 and response.json()["error"]["code"] == "not_found"


def test_a_bad_recording_is_refused_when_verifying():
    client = make_client()
    give_consent(client)
    enroll(client)
    response = client.post(
        "/security/voice/verify", files={"file": ("v.wav", b"junk", "audio/wav")}
    )
    assert response.status_code == 400
    assert response.json()["error"]["details"]["code"] == "bad_audio"


def test_verification_attempts_are_limited(monkeypatch):
    monkeypatch.setattr(security_route, "_verify_limiter", SlidingWindowLimiter(1, 60.0))
    client = make_client()
    give_consent(client)
    enroll(client)
    assert verify_with(client, voice(*ALICE, seed=9)).status_code == 200
    second = verify_with(client, voice(*ALICE, seed=10))
    assert second.status_code == 400
    assert second.json()["error"]["details"]["reason"] == "rate_limited"


def test_withdrawing_consent_deletes_the_voiceprint():
    client = make_client()
    give_consent(client)
    enroll(client)
    off = client.put("/security/consents/voice_biometrics", json={"granted": False})
    assert off.status_code == 200
    body = client.get("/security/voice/status").json()
    assert body["consent"] is False and body["enrolled"] is False
    assert voice_store.has_profile(7) is False


def test_the_profile_can_be_deleted_on_its_own():
    client = make_client()
    give_consent(client)
    enroll(client)
    assert client.delete("/security/voice/profile").json() == {"deleted": True}
    assert client.delete("/security/voice/profile").json() == {"deleted": False}
    actions = [row["action"] for row in store.list_audit(7)]
    assert actions.count("voice_profile_deleted") == 1
    assert client.get("/security/voice/status").json()["consent"] is True  # consent is kept


def test_delete_my_data_removes_the_voiceprint_too():
    client = make_client()
    give_consent(client)
    enroll(client)
    assert client.delete("/security/privacy/data").status_code == 200
    body = client.get("/security/voice/status").json()
    assert body["enrolled"] is False and body["consent"] is False


def test_another_users_voiceprint_is_never_used():
    voice_store.save_profile(8, [1.0] * vp.EMBEDDING_SIZE, 3, "mfcc-v1")
    client = make_client(user_id=7)
    give_consent(client)
    assert verify_with(client, voice(*ALICE)).status_code == 404
    assert voice_store.has_profile(8) is True