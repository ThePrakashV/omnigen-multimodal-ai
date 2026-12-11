import pytest

from src.api.routes.nlp import get_engine
from src.core.exceptions import ServiceUnavailableError
from src.main import app
from src.nlp.engine import Analysis, Entity, NlpEngine, SpacyEngine
from src.schemas.nlp import MAX_TEXT_CHARS


# ---------- test doubles and helpers ----------

class FakeEngine(NlpEngine):
    """Returns a fixed analysis, so tests do not need spaCy or the model."""

    def __init__(self, error=None):
        self.error = error
        self.last_text = None

    def analyze(self, text):
        self.last_text = text
        if self.error is not None:
            raise self.error
        return Analysis(
            token_count=7,
            sentences=["Ravi lives in Chennai.", "He works at Zoho."],
            entities=[
                Entity("Ravi", "PERSON", 0, 4),
                Entity("Chennai", "GPE", 14, 21),
                Entity("Zoho", "ORG", 36, 40),
            ],
        )

    def describe(self) -> dict:
        return {"model": "fake", "installed": True, "loaded": True}


@pytest.fixture()
def nlp_client(client):
    fake = FakeEngine()
    app.dependency_overrides[get_engine] = lambda: fake
    return client, fake


def _auth_headers(client, email: str = "nlp@example.com") -> dict:
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "full_name": "Nlp Tester", "password": "StrongPass123"},
    )
    response = client.post(
        "/api/v1/auth/login", data={"username": email, "password": "StrongPass123"}
    )
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _analyze(client, headers, text):
    return client.post("/api/v1/nlp/analyze", json={"text": text}, headers=headers)


# ---------- endpoints ----------

def test_nlp_requires_login(client):
    response = client.post("/api/v1/nlp/analyze", json={"text": "hello"})
    assert response.status_code == 401


def test_status(nlp_client):
    client, _ = nlp_client
    response = client.get("/api/v1/nlp/status", headers=_auth_headers(client))
    assert response.status_code == 200
    assert response.json() == {"model": "fake", "installed": True, "loaded": True}


def test_analyze_success(nlp_client):
    client, fake = nlp_client
    response = _analyze(client, _auth_headers(client), "  Ravi lives in Chennai.  ")
    assert response.status_code == 200
    body = response.json()
    assert fake.last_text == "Ravi lives in Chennai."
    assert body["char_count"] == len("Ravi lives in Chennai.")
    assert body["token_count"] == 7
    assert body["sentence_count"] == 2
    assert body["entity_counts"] == {"PERSON": 1, "GPE": 1, "ORG": 1}
    assert body["entities"][0] == {"text": "Ravi", "label": "PERSON", "start": 0, "end": 4}


def test_analyze_rejects_empty_text(nlp_client):
    client, _ = nlp_client
    assert _analyze(client, _auth_headers(client), "").status_code == 422


def test_analyze_rejects_blank_text(nlp_client):
    client, _ = nlp_client
    assert _analyze(client, _auth_headers(client), "   \n  ").status_code == 422


def test_analyze_rejects_too_long_text(nlp_client):
    client, _ = nlp_client
    response = _analyze(client, _auth_headers(client), "a" * (MAX_TEXT_CHARS + 1))
    assert response.status_code == 422


def test_analyze_requires_text_field(nlp_client):
    client, _ = nlp_client
    response = client.post("/api/v1/nlp/analyze", json={}, headers=_auth_headers(client))
    assert response.status_code == 422


def test_analyze_engine_failure_returns_503(client):
    app.dependency_overrides[get_engine] = lambda: FakeEngine(
        error=ServiceUnavailableError("NLP model could not be loaded")
    )
    response = _analyze(client, _auth_headers(client), "Hello world")
    assert response.status_code == 503


# ---------- units ----------

def test_spacy_engine_missing_model():
    engine = SpacyEngine("model_that_does_not_exist")
    assert engine.describe() == {
        "model": "model_that_does_not_exist",
        "installed": False,
        "loaded": False,
    }
    with pytest.raises(ServiceUnavailableError):
        engine.analyze("Hello world")


def test_spacy_engine_real_model_finds_date():
    pytest.importorskip("en_core_web_sm")
    engine = SpacyEngine()
    assert engine.describe()["loaded"] is False
    analysis = engine.analyze("Sundar Pichai visited Chennai on 5 March 2026. It rained.")
    assert engine.describe()["loaded"] is True
    assert len(analysis.sentences) == 2
    assert ("5 March 2026", "DATE") in [(e.text, e.label) for e in analysis.entities]