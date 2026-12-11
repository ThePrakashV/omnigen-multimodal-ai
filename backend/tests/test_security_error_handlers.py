import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.exceptions import BadRequestError, register_exception_handlers
from src.schemas.chat import ChatRequest


def make_client() -> TestClient:
    app = FastAPI()
    register_exception_handlers(app)

    @app.post("/chat-check")
    async def chat_check(request: ChatRequest) -> dict:
        return {"ok": True}

    @app.get("/fail")
    async def fail() -> dict:
        raise BadRequestError("bad token=abcdef123456 given")

    return TestClient(app)


def bad_body() -> dict:
    # "model" is limited to 100 characters, so this body fails validation
    return {
        "messages": [{"role": "user", "content": "hi"}],
        "model": "SECRETMARK-" + "x" * 120,
    }


def test_validation_error_does_not_send_the_value_back():
    response = make_client().post("/chat-check", json=bad_body())
    assert response.status_code == 422
    assert "SECRETMARK" not in response.text


def test_validation_error_keeps_location_message_and_type():
    response = make_client().post("/chat-check", json=bad_body())
    body = response.json()["error"]
    assert body["code"] == "validation_error"
    first = body["details"][0]
    assert first["loc"][-1] == "model"
    assert "msg" in first and "type" in first
    assert "input" not in first


def test_error_log_hides_secret_but_the_response_keeps_the_message():
    logger = logging.getLogger("omnigen.errors")
    seen: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: seen.append(record.getMessage())  # type: ignore[method-assign]
    old_level = logger.level
    logger.setLevel(logging.WARNING)
    logger.addHandler(handler)
    try:
        response = make_client().get("/fail")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
    assert response.status_code == 400
    assert "abcdef123456" in response.json()["error"]["message"]
    assert seen, "the error handler wrote no log line"
    assert all("abcdef123456" not in line for line in seen)