"""Phase 32B: a job stopped by an Ollama error must not lose the unread passages."""

from src.core.exceptions import ServiceUnavailableError
from src.knowledge import service
from tests.test_knowledge_api import extract, extractor, login, remember  # noqa: F401


def test_stopped_job_continues_from_the_failed_passage(client, extractor, monkeypatch):
    monkeypatch.setattr(service, "MAX_PASSAGES", 3)
    alice = login(client, "alice@example.com")
    for word in ("Python", "Django", "Redis", "Docker", "Linux"):
        remember(client, alice, f"I like {word}")

    real_extract = extractor.extract

    async def fail_on_second(text, allow_self):
        if text.endswith("Django"):
            raise ServiceUnavailableError("Ollama took too long to respond")
        return await real_extract(text, allow_self)

    extractor.extract = fail_on_second
    job = extract(client, alice)
    assert (job["status"], job["done"], job["next_offset"]) == ("failed", 1, 1)

    extractor.extract = real_extract
    assert extract(client, alice, offset=1)["added"] == 3
    assert extract(client, alice, offset=4)["added"] == 1