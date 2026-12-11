import asyncio

import pytest

from src.security.approvals import (
    KEEP_DECIDED_SECONDS,
    PREVIEW_CHARS,
    STATUS_APPROVED,
    STATUS_DENIED,
    STATUS_EXPIRED,
    STATUS_PENDING,
    ApprovalLimitError,
    ApprovalStore,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make(timeout=60.0, per_user=5, max_total=1000):
    clock = FakeClock()
    store = ApprovalStore(timeout, per_user, clock=clock, max_total=max_total)
    return store, clock


def test_request_creates_a_pending_approval_with_a_random_id():
    store, _ = make()
    first = store.request(7, "write_file", "notes.txt")
    second = store.request(7, "write_file", "notes.txt")
    assert first.status == STATUS_PENDING
    assert first.user_id == "7"
    assert len(first.id) >= 12 and first.id != second.id


def test_preview_is_redacted_and_clipped():
    store, _ = make()
    secret = store.request(1, "send_email", "to bob token=supersecretvalue123")
    assert "supersecretvalue123" not in secret.preview
    long_one = store.request(1, "send_email", "x" * 1000)
    assert len(long_one.preview) <= PREVIEW_CHARS


def test_list_pending_shows_only_my_approvals():
    store, _ = make()
    mine = store.request(1, "a", "x")
    store.request(2, "b", "y")
    assert [a.id for a in store.list_pending(1)] == [mine.id]
    assert [a.tool for a in store.list_pending("2")] == ["b"]  # int and str ids match


def test_someone_elses_approval_is_not_found():
    store, _ = make()
    approval = store.request(1, "a", "x")
    assert store.get(2, approval.id) is None
    assert store.decide(2, approval.id, True) is None
    assert store.get(1, approval.id).status == STATUS_PENDING  # untouched


def test_approve_and_deny():
    store, _ = make()
    one = store.request(1, "a", "x")
    two = store.request(1, "b", "y")
    assert store.decide(1, one.id, True).status == STATUS_APPROVED
    assert store.decide(1, two.id, False).status == STATUS_DENIED
    assert store.list_pending(1) == []


def test_an_approval_cannot_be_decided_twice():
    store, _ = make()
    approval = store.request(1, "a", "x")
    assert store.decide(1, approval.id, False) is not None
    assert store.decide(1, approval.id, True) is None
    assert store.get(1, approval.id).status == STATUS_DENIED


def test_unknown_id_is_not_found():
    store, _ = make()
    assert store.get(1, "nope") is None
    assert store.decide(1, "nope", True) is None


def test_expired_approval_disappears_and_cannot_be_approved():
    store, clock = make(timeout=60.0)
    approval = store.request(1, "a", "x")
    clock.now += 61
    assert store.list_pending(1) == []
    assert store.decide(1, approval.id, True) is None
    assert store.get(1, approval.id).status == STATUS_EXPIRED


def test_per_user_pending_limit_and_it_frees_after_a_decision():
    store, _ = make(per_user=2)
    first = store.request(1, "a", "x")
    store.request(1, "a", "x")
    with pytest.raises(ApprovalLimitError):
        store.request(1, "a", "x")
    store.request(2, "a", "x")  # another user is not affected
    store.decide(1, first.id, False)
    assert store.request(1, "a", "x").status == STATUS_PENDING


def test_total_limit_drops_old_decided_items_but_never_pending_ones():
    store, _ = make(per_user=10, max_total=2)
    first = store.request(1, "a", "x")
    store.request(1, "a", "x")
    with pytest.raises(ApprovalLimitError):
        store.request(1, "a", "x")  # both slots hold pending approvals
    store.decide(1, first.id, True)
    store.request(1, "a", "x")  # the decided one made room
    assert store.get(1, first.id) is None


def test_decided_items_are_forgotten_after_a_while():
    store, clock = make(timeout=60.0)
    approval = store.request(1, "a", "x")
    store.decide(1, approval.id, True)
    clock.now += 60.0 + KEEP_DECIDED_SECONDS + 1
    assert store.get(1, approval.id) is None


def test_wait_returns_approved_when_the_user_decides():
    async def scenario() -> str:
        store, _ = make()
        approval = store.request(1, "write_file", "x")
        waiter = asyncio.create_task(store.wait(1, approval.id))
        await asyncio.sleep(0)
        store.decide(1, approval.id, True)
        return await waiter

    assert asyncio.run(scenario()) == STATUS_APPROVED


def test_wait_returns_denied_when_the_user_denies():
    async def scenario() -> str:
        store, _ = make()
        approval = store.request(1, "write_file", "x")
        waiter = asyncio.create_task(store.wait(1, approval.id))
        await asyncio.sleep(0)
        store.decide(1, approval.id, False)
        return await waiter

    assert asyncio.run(scenario()) == STATUS_DENIED


def test_wait_times_out_as_expired():
    store = ApprovalStore(timeout_seconds=0.05, max_pending_per_user=2)
    approval = store.request(1, "write_file", "x")
    assert asyncio.run(store.wait(1, approval.id)) == STATUS_EXPIRED
    assert store.decide(1, approval.id, True) is None


def test_wait_for_unknown_or_foreign_approval_is_denied_at_once():
    async def scenario() -> list[str]:
        store, _ = make()
        approval = store.request(1, "a", "x")
        return [await store.wait(1, "nope"), await store.wait(2, approval.id)]

    assert asyncio.run(scenario()) == [STATUS_DENIED, STATUS_DENIED]


def test_public_view_has_no_user_id_and_counts_down():
    store, clock = make(timeout=60.0)
    approval = store.request(1, "write_file", "notes.txt")
    clock.now += 20
    view = store.public(approval)
    assert "user_id" not in view
    assert view["tool"] == "write_file" and view["status"] == STATUS_PENDING
    assert view["seconds_left"] == 40
    store.decide(1, approval.id, True)
    assert store.public(approval)["seconds_left"] == 0


def test_invalid_settings_are_refused():
    with pytest.raises(ValueError):
        ApprovalStore(0, 1)
    with pytest.raises(ValueError):
        ApprovalStore(10, 0)
    with pytest.raises(ValueError):
        ApprovalStore(10, 1, max_total=0)