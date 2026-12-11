import pytest

from src.security.ratelimit import SlidingWindowLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make(max_events=3, window=10.0, max_keys=100):
    clock = FakeClock()
    return SlidingWindowLimiter(max_events, window, clock=clock, max_keys=max_keys), clock


def test_allows_up_to_the_limit_then_refuses():
    limiter, _ = make()
    results = [limiter.allow("u1") for _ in range(4)]
    assert [r.allowed for r in results] == [True, True, True, False]
    assert results[0].remaining == 2
    assert results[2].remaining == 0
    assert results[3].remaining == 0


def test_retry_after_counts_down_to_the_oldest_event():
    limiter, clock = make()
    for _ in range(3):
        limiter.allow("u1")
    clock.now += 4
    refused = limiter.allow("u1")
    assert refused.allowed is False
    assert refused.retry_after_seconds == 6


def test_window_slides_and_frees_a_slot():
    limiter, clock = make()
    for _ in range(3):
        limiter.allow("u1")
    assert limiter.allow("u1").allowed is False
    clock.now += 10.5
    assert limiter.allow("u1").allowed is True


def test_refused_calls_are_not_recorded():
    limiter, clock = make()
    for _ in range(3):
        limiter.allow("u1")
    for _ in range(50):
        limiter.allow("u1")
    clock.now += 10.5
    assert [limiter.allow("u1").allowed for _ in range(3)] == [True, True, True]


def test_keys_are_independent():
    limiter, _ = make(max_events=1)
    assert limiter.allow("u1").allowed is True
    assert limiter.allow("u1").allowed is False
    assert limiter.allow("u2").allowed is True


def test_reset_one_key_and_all_keys():
    limiter, _ = make(max_events=1)
    limiter.allow("u1")
    limiter.allow("u2")
    limiter.reset("u1")
    assert limiter.allow("u1").allowed is True
    assert limiter.allow("u2").allowed is False
    limiter.reset()
    assert limiter.tracked_keys() == 0


def test_memory_is_bounded_by_max_keys():
    limiter, _ = make(max_events=1, max_keys=5)
    for index in range(50):
        limiter.allow(f"user-{index}")
    assert limiter.tracked_keys() <= 5


def test_expired_keys_are_evicted_first():
    limiter, clock = make(max_events=1, window=10.0, max_keys=2)
    limiter.allow("old")
    clock.now += 20
    limiter.allow("recent")
    clock.now += 1
    limiter.allow("new")  # table is full: "old" has expired and goes first
    assert limiter.allow("recent").allowed is False  # still tracked
    assert limiter.tracked_keys() == 2


def test_invalid_settings_are_refused():
    with pytest.raises(ValueError):
        SlidingWindowLimiter(0, 10)
    with pytest.raises(ValueError):
        SlidingWindowLimiter(1, 10, max_keys=0)
    with pytest.raises(ValueError):
        SlidingWindowLimiter(1, 0)