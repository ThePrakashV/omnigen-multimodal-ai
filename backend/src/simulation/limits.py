"""Limits of one run (Phase 35B). The simulations call tick() on every step.

Honest note: these are checks inside the program, not operating system limits. They stop a
simulation between steps, which is enough for the small simulations here.
"""

import threading
import time

from src.simulation.spec import Limits

try:
    import psutil
except ImportError:  # without psutil there is no memory check; sizes are still capped
    psutil = None

CHECK_EVERY = 256
MB = 1024 * 1024


class Stopped(Exception):
    pass


def _rss() -> int | None:
    try:
        return psutil.Process().memory_info().rss if psutil else None
    except Exception:
        return None


class Budget:
    """Create it in the thread that runs the simulation: CPU time is per thread."""

    def __init__(self, limits: Limits, cancel: threading.Event) -> None:
        self.limits = limits
        self.cancel = cancel
        self.steps = 0
        self._wall = time.monotonic()
        self._cpu = time.thread_time()
        self._memory = _rss()

    def tick(self) -> None:
        self.steps += 1
        if self.steps > self.limits.max_steps:
            raise Stopped("Step limit reached")
        if self.steps % CHECK_EVERY == 0:
            self.check()

    def check(self) -> None:
        if self.cancel.is_set():
            raise Stopped("Cancelled by the user")
        if time.monotonic() - self._wall > self.limits.max_seconds:
            raise Stopped("Time limit reached")
        if time.thread_time() - self._cpu > self.limits.max_cpu_seconds:
            raise Stopped("CPU time limit reached")
        now = _rss()
        # Growth of the whole server process since the run started
        if (now is not None and self._memory is not None
                and now - self._memory > self.limits.max_memory_mb * MB):
            raise Stopped("Memory limit reached")