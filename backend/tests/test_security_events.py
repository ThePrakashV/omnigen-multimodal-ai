import threading
import time

import pytest

from src.security import events
from src.security.events import SecurityEventData, ThreadedSink


@pytest.fixture(autouse=True)
def clean_sink():
    events.set_sink(None)
    yield
    events.set_sink(None)


def test_emit_without_a_sink_does_nothing():
    events.emit(7, "injection", "blocked", "ignore_previous")  # must not raise


def test_emit_passes_a_clean_event_to_the_sink():
    seen: list[SecurityEventData] = []
    events.set_sink(seen.append)
    events.emit("7", "injection", "blocked", "ignore_previous,reveal_prompt")
    assert seen == [SecurityEventData(7, "injection", "blocked", "ignore_previous,reveal_prompt")]


def test_a_non_numeric_user_becomes_none():
    seen: list[SecurityEventData] = []
    events.set_sink(seen.append)
    events.emit("anonymous", "rate_limited", "blocked")
    events.emit(None, "rate_limited", "blocked")
    assert [e.user_id for e in seen] == [None, None]


def test_long_values_are_clipped():
    seen: list[SecurityEventData] = []
    events.set_sink(seen.append)
    events.emit(1, "k" * 100, "a" * 100, "d" * 1000)
    assert len(seen[0].kind) == 40 and len(seen[0].action) == 30
    assert len(seen[0].detail) == 200


def test_a_failing_sink_never_breaks_the_caller():
    def broken(event):
        raise RuntimeError("database is down")

    events.set_sink(broken)
    events.emit(7, "injection", "blocked")  # must not raise


def test_set_sink_none_stops_delivery():
    seen: list[SecurityEventData] = []
    events.set_sink(seen.append)
    events.set_sink(None)
    events.emit(7, "injection", "blocked")
    assert seen == [] and events.get_sink() is None


def test_threaded_sink_writes_in_the_background():
    written: list[SecurityEventData] = []
    done = threading.Event()

    def write(event):
        written.append(event)
        done.set()

    sink = ThreadedSink(write)
    sink(SecurityEventData(7, "injection", "blocked", "x"))
    assert done.wait(2.0)
    sink.shutdown()
    assert written[0].kind == "injection"


def test_threaded_sink_drops_events_when_the_backlog_is_full():
    gate = threading.Event()
    written: list[str] = []

    def write(event):
        gate.wait(2.0)
        written.append(event.kind)

    sink = ThreadedSink(write, max_pending=1)
    sink(SecurityEventData(1, "first", "a", ""))
    sink(SecurityEventData(1, "second", "a", ""))  # the first one is still waiting
    assert sink.dropped == 1
    gate.set()
    sink.shutdown()
    assert written == ["first"]


def test_threaded_sink_shutdown_waits_for_queued_events():
    written: list[str] = []

    def write(event):
        time.sleep(0.05)
        written.append(event.kind)

    sink = ThreadedSink(write)
    sink(SecurityEventData(1, "one", "a", ""))
    sink(SecurityEventData(1, "two", "a", ""))
    sink.shutdown()
    assert written == ["one", "two"]


def test_threaded_sink_survives_a_failing_write():
    written: list[str] = []

    def write(event):
        if event.kind == "bad":
            raise RuntimeError("insert failed")
        written.append(event.kind)

    sink = ThreadedSink(write)
    sink(SecurityEventData(1, "bad", "a", ""))
    sink(SecurityEventData(1, "good", "a", ""))
    sink.shutdown()
    assert written == ["good"]


def test_threaded_sink_rejects_a_zero_backlog():
    with pytest.raises(ValueError):
        ThreadedSink(lambda event: None, max_pending=0)