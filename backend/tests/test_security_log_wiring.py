import logging
import sys

import pytest

from src.core import logging_config
from src.core.logging_config import setup_logging
from src.security.redaction import RedactingFilter

FAKE_JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abcdefghij1234567890"


@pytest.fixture
def isolated_logging(tmp_path, monkeypatch):
    """setup_logging replaces the root handlers: put everything back afterwards."""
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    monkeypatch.setattr(logging_config, "LOG_DIR", tmp_path / "logs")
    yield tmp_path / "logs" / "omnigen.log"
    for handler in list(root.handlers):
        if handler not in saved_handlers:
            handler.close()
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)


def read_log(path) -> str:
    for handler in logging.getLogger().handlers:
        handler.flush()
    return path.read_text(encoding="utf-8")


def test_every_root_handler_has_the_redaction_filter(isolated_logging):
    setup_logging("INFO")
    handlers = logging.getLogger().handlers
    assert len(handlers) == 2  # console + file, as before
    for handler in handlers:
        assert any(isinstance(item, RedactingFilter) for item in handler.filters)


def test_calling_setup_twice_does_not_stack_filters(isolated_logging):
    setup_logging("INFO")
    setup_logging("INFO")
    for handler in logging.getLogger().handlers:
        count = sum(isinstance(item, RedactingFilter) for item in handler.filters)
        assert count == 1


def test_secrets_never_reach_the_log_file(isolated_logging):
    setup_logging("INFO")
    # 1. an application log line with a JWT
    logging.getLogger("omnigen.test").warning("login by %s", FAKE_JWT)
    # 2. uvicorn's access log: the WebSocket URL carries the token
    logging.getLogger("uvicorn.access").info(
        '%s - "%s %s HTTP/%s" %d',
        "127.0.0.1:5000",
        "GET",
        "/api/v1/ws?token=supersecretvalue123",
        "1.1",
        101,
    )
    # 3. a traceback that contains a password
    try:
        raise ValueError("bad password=hunter2xyz")
    except ValueError:
        logging.getLogger("omnigen.test").exception("failed")
    text = read_log(isolated_logging)
    assert "login by" in text and "failed" in text  # the lines were written
    assert FAKE_JWT not in text
    assert "supersecretvalue123" not in text
    assert "hunter2xyz" not in text
    assert "[REDACTED]" in text


def test_normal_log_lines_are_written_unchanged(isolated_logging):
    setup_logging("INFO")
    logging.getLogger("omnigen.ws").info("Heartbeat timeout: user=%s", 7)
    logging.getLogger("omnigen.security").warning(
        "Security finding: user=%s kind=%s action=%s rules=%s",
        7, "injection", "blocked", "ignore_previous,reveal_prompt",
    )
    text = read_log(isolated_logging)
    assert "Heartbeat timeout: user=7" in text
    assert "kind=injection action=blocked rules=ignore_previous,reveal_prompt" in text