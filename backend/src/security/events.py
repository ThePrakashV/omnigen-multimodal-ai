"""Security event recording hook (Phase 26D-1). Pure Python, no database import.

The guards (guard.py, tool_guard.py) call ``emit`` for every finding. ``emit`` hands the
event to a *sink*. With no sink it does nothing, so unit tests never touch a database. The
application installs a sink at startup (store.start_event_recording): a ThreadedSink that
writes events to the database in ONE background thread, so a request never waits for the
database and an event burst cannot pile up without limit (extra events are dropped and
counted).

Nothing here keeps or returns the text of a user message: only kind, action and a short
detail such as rule ids or a tool name.
"""

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

logger = logging.getLogger("omnigen.security.events")

MAX_KIND_CHARS = 40
MAX_ACTION_CHARS = 30
MAX_DETAIL_CHARS = 200


@dataclass(frozen=True)
class SecurityEventData:
    user_id: int | None
    kind: str
    action: str
    detail: str


Sink = Callable[[SecurityEventData], None]

_sink: Sink | None = None


def set_sink(sink: Sink | None) -> None:
    global _sink
    _sink = sink


def get_sink() -> Sink | None:
    return _sink


def emit(who, kind: str, action: str, detail: str = "-") -> None:
    """Record one finding. Never raises."""
    sink = _sink
    if sink is None:
        return
    try:
        user_id = int(who)
    except (TypeError, ValueError):
        user_id = None
    try:
        sink(
            SecurityEventData(
                user_id,
                str(kind)[:MAX_KIND_CHARS],
                str(action)[:MAX_ACTION_CHARS],
                str(detail)[:MAX_DETAIL_CHARS],
            )
        )
    except Exception:
        logger.debug("Security event sink failed", exc_info=True)


class ThreadedSink:
    """Runs ``write`` for every event in one background thread, with a bounded backlog."""

    def __init__(self, write: Callable[[SecurityEventData], None], max_pending: int = 500):
        if max_pending < 1:
            raise ValueError("max_pending must be at least 1")
        self._write = write
        self._max_pending = max_pending
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sec-events")
        self._lock = threading.Lock()
        self._pending = 0
        self.dropped = 0

    def __call__(self, event: SecurityEventData) -> None:
        with self._lock:
            if self._pending >= self._max_pending:
                self.dropped += 1
                return
            self._pending += 1
        self._pool.submit(self._run, event)

    def _run(self, event: SecurityEventData) -> None:
        try:
            self._write(event)
        except Exception:
            logger.debug("Could not store a security event", exc_info=True)
        finally:
            with self._lock:
                self._pending -= 1

    def shutdown(self) -> None:
        """Wait until the events that are already queued are written."""
        self._pool.shutdown(wait=True)