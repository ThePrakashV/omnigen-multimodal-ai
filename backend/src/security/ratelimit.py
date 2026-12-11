"""Per-key sliding-window rate limiter (Phase 26B).

In memory and per process, which matches OmniGen today (one server process, in-memory
WebSocket manager). Memory is bounded: at most ``max_events`` timestamps per key and at
most ``max_keys`` keys. If you ever run several workers, replace this with a Redis
version behind the same ``allow`` method.
"""

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    retry_after_seconds: int
    remaining: int


class SlidingWindowLimiter:
    """Allow at most ``max_events`` calls per ``window_seconds`` for each key."""

    def __init__(
        self,
        max_events: int,
        window_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 10_000,
    ) -> None:
        if max_events < 1:
            raise ValueError("max_events must be at least 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than 0")
        if max_keys < 1:
            raise ValueError("max_keys must be at least 1")
        self._max = max_events
        self._window = float(window_seconds)
        self._clock = clock
        self._max_keys = max_keys
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> RateDecision:
        """Record one call for ``key`` if allowed. A refused call is not recorded."""
        now = self._clock()
        with self._lock:
            queue = self._events.get(key)
            if queue is None:
                if len(self._events) >= self._max_keys:
                    self._evict(now)
                queue = deque()
                self._events[key] = queue
            cutoff = now - self._window
            while queue and queue[0] <= cutoff:
                queue.popleft()
            if len(queue) >= self._max:
                retry = max(1, math.ceil(queue[0] + self._window - now))
                return RateDecision(False, retry, 0)
            queue.append(now)
            return RateDecision(True, 0, self._max - len(queue))

    def reset(self, key: str | None = None) -> None:
        """Forget one key, or all keys (used by tests)."""
        with self._lock:
            if key is None:
                self._events.clear()
            else:
                self._events.pop(key, None)

    def tracked_keys(self) -> int:
        with self._lock:
            return len(self._events)

    def _evict(self, now: float) -> None:
        """Make room: drop keys with no recent calls, else the least recently used one."""
        cutoff = now - self._window
        for key in [k for k, q in self._events.items() if not q or q[-1] <= cutoff]:
            del self._events[key]
        if len(self._events) >= self._max_keys:
            oldest = min(self._events, key=lambda k: self._events[k][-1])
            del self._events[oldest]