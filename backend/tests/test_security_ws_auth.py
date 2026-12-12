import asyncio
from types import SimpleNamespace

import pytest

from src.monitoring.metrics import REGISTRY
from src.security import events, ws_auth


def use(monkeypatch, mode: str) -> None:
    settings = SimpleNamespace(security_mode=mode, security_max_total_chars=32_000)
    monkeypatch.setattr(ws_auth, "get_settings", lambda: settings)


def count() -> float:
    value = REGISTRY.get_sample_value(
        "omnigen_security_findings_total", {"kind": "inactive_user", "action": "blocked"}
    )
    return value or 0.0


def never_called(user_id: int) -> bool:
    raise AssertionError("the database must not be asked in this mode")


@pytest.fixture(autouse=True)
def clean_sink():
    events.set_sink(None)
    yield
    events.set_sink(None)


def verify(user_id, lookup) -> bool:
    return asyncio.run(ws_auth.verify_active_user(user_id, lookup=lookup))


def test_flag_and_off_mode_never_touch_the_database(monkeypatch):
    for mode in ("flag", "off"):
        use(monkeypatch, mode)
        assert verify("7", never_called) is True
        assert verify("not-a-number", never_called) is True


def test_block_mode_lets_an_active_user_in(monkeypatch):
    use(monkeypatch, "block")
    asked: list[int] = []

    def lookup(user_id: int) -> bool:
        asked.append(user_id)
        return True

    assert verify("7", lookup) is True
    assert asked == [7]


def test_block_mode_refuses_an_inactive_or_deleted_user(monkeypatch):
    use(monkeypatch, "block")
    before = count()
    assert verify("7", lambda user_id: False) is False
    assert count() == before + 1


def test_block_mode_refuses_a_token_without_a_numeric_user(monkeypatch):
    use(monkeypatch, "block")
    assert verify("guest", never_called) is False


def test_block_mode_fails_closed_when_the_database_is_down(monkeypatch):
    use(monkeypatch, "block")

    def broken(user_id: int) -> bool:
        raise RuntimeError("database is down")

    assert verify("7", broken) is False


def test_a_refusal_creates_a_security_event_without_secrets(monkeypatch):
    use(monkeypatch, "block")
    seen: list[events.SecurityEventData] = []
    events.set_sink(seen.append)
    verify("7", lambda user_id: False)
    assert [(e.user_id, e.kind, e.action, e.detail) for e in seen] == [
        (7, "inactive_user", "blocked", "inactive_or_deleted")
    ]


def test_the_lookup_runs_outside_the_event_loop_thread(monkeypatch):
    import threading

    use(monkeypatch, "block")
    seen: list[int] = []

    def lookup(user_id: int) -> bool:
        seen.append(threading.get_ident())
        return True

    asyncio.run(ws_auth.verify_active_user("7", lookup=lookup))
    assert seen and seen[0] != threading.get_ident()