import logging

from src.security.redaction import (
    REDACTED,
    RedactingFilter,
    find_sensitive,
    install_log_filter,
    redact_text,
    redact_value,
)

FAKE_JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abcdefghij1234567890"


def test_plain_text_is_unchanged():
    text = "What is the capital of France? Version 3.8.18 on 2026-12-01."
    assert redact_text(text) == text
    assert redact_text(text, pii=True) == text


def test_jwt_is_hidden():
    out = redact_text(f"user sent {FAKE_JWT} today")
    assert FAKE_JWT not in out
    assert REDACTED in out


def test_bearer_header_is_hidden():
    out = redact_text("Authorization: Bearer abcdef1234567890xyz")
    assert "abcdef1234567890xyz" not in out


def test_token_in_url_query_is_hidden():
    out = redact_text("GET /api/v1/ws?token=supersecretvalue123 HTTP/1.1")
    assert "supersecretvalue123" not in out
    assert "token=" in out


def test_database_url_password_is_hidden_but_host_stays():
    out = redact_text("postgresql+psycopg://omnigen:hunter2pass@127.0.0.1:5432/omnigen")
    assert "hunter2pass" not in out
    assert "127.0.0.1:5432" in out


def test_provider_api_keys_are_hidden():
    for key in ("sk-abcdefghijklmnop1234", "AIzaSyA1234567890abcdefghijklmn"):
        out = redact_text(f"key is {key} ok")
        assert key not in out


def test_password_in_json_is_hidden():
    out = redact_text('{"email": "a@b.com", "password": "my pass 123"}')
    assert "my pass 123" not in out


def test_pii_is_hidden_only_when_asked():
    text = "mail me at ravi.kumar@example.com or call +91 98765 43210"
    assert redact_text(text) == text
    out = redact_text(text, pii=True)
    assert "ravi.kumar@example.com" not in out
    assert "98765 43210" not in out


def test_card_number_needs_a_valid_checksum():
    good = redact_text("card 4111 1111 1111 1111 ok", pii=True)
    assert "4111" not in good
    bad = redact_text("number 1234 5678 9012 3456 ok", pii=True)
    assert "1234 5678 9012 3456" in bad


def test_find_sensitive_returns_kinds_not_values():
    kinds = find_sensitive(f"{FAKE_JWT} and ravi@example.com")
    assert "jwt" in kinds
    assert "email" in kinds
    assert FAKE_JWT not in " ".join(kinds)
    assert find_sensitive("nothing secret here") == []


def test_redact_value_walks_dicts_and_lists():
    data = {
        "user": "ravi",
        "password": "plain-password",
        "items": [f"jwt {FAKE_JWT}", {"api_key": "zzz", "note": "ok"}],
    }
    out = redact_value(data)
    assert out["password"] == REDACTED
    assert FAKE_JWT not in str(out)
    assert out["items"][1]["api_key"] == REDACTED
    assert out["items"][1]["note"] == "ok"
    assert data["password"] == "plain-password"  # the input is not changed


def test_redact_value_is_depth_limited():
    nested: dict = {}
    cursor = nested
    for _ in range(20):
        cursor["x"] = {}
        cursor = cursor["x"]
    assert "[TRUNCATED]" in str(redact_value(nested))


def _record(message: str, *args, exc_info=None) -> logging.LogRecord:
    return logging.LogRecord("t", logging.INFO, __file__, 1, message, args, exc_info)


def test_filter_hides_secret_in_message_and_args():
    record = _record("login failed for %s", f"token={FAKE_JWT}")
    assert RedactingFilter().filter(record) is True
    assert FAKE_JWT not in record.getMessage()


def test_filter_hides_secret_in_traceback():
    try:
        raise ValueError("bad password=hunter2xyz")
    except ValueError:
        import sys

        record = _record("failed", exc_info=sys.exc_info())
    RedactingFilter().filter(record)
    formatted = logging.Formatter("%(message)s").format(record)
    assert "hunter2xyz" not in formatted


def test_filter_never_raises_on_bad_record():
    record = _record("value %d", "not-a-number")  # getMessage() would raise
    assert RedactingFilter().filter(record) is True


def test_install_log_filter_is_idempotent_and_covers_child_loggers():
    logger = logging.getLogger("omnigen.test.redaction.parent")
    logger.propagate = False
    handler = logging.Handler()
    seen: list[str] = []
    handler.emit = lambda record: seen.append(record.getMessage())  # type: ignore[method-assign]
    logger.addHandler(handler)
    try:
        assert install_log_filter(logger=logger) == 1
        assert install_log_filter(logger=logger) == 0
        child = logging.getLogger(logger.name + ".child")
        child.warning("api_key=%s", "abcdef123456")
        assert seen and "abcdef123456" not in seen[0]
    finally:
        logger.removeHandler(handler)