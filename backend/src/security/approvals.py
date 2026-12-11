"""In-memory approvals for sensitive tool calls (Phase 26C-A).

Flow: the agent wants to run a sensitive tool -> ``request`` creates a pending approval
-> the agent waits (``wait``) -> the user sees it on the Security page and approves or
denies (``decide``) -> the agent continues or refuses. No answer in time = denied.

In memory on purpose (decision 12): a server restart clears everything, which is the safe
failure. Single process, one event loop (like the rest of OmniGen). Memory is bounded: a
per-user limit on pending approvals, a total limit, and decided items are dropped later.

One user never sees another user's approval: every lookup checks the owner and answers
"not found" (None) for someone else's id.
"""

import asyncio
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass

from src.security.redaction import redact_text

STATUS_PENDING = "pending"
STATUS_APPROVED = "approved"
STATUS_DENIED = "denied"
STATUS_EXPIRED = "expired"

PREVIEW_CHARS = 200
KEEP_DECIDED_SECONDS = 600.0


class ApprovalLimitError(Exception):
    """Too many pending approvals (per user or in total)."""


@dataclass
class Approval:
    id: str
    user_id: str
    tool: str
    preview: str
    created_at: float
    expires_at: float
    status: str = STATUS_PENDING


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


class ApprovalStore:
    def __init__(
        self,
        timeout_seconds: float = 60.0,
        max_pending_per_user: int = 5,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_total: int = 1000,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than 0")
        if max_pending_per_user < 1:
            raise ValueError("max_pending_per_user must be at least 1")
        if max_total < 1:
            raise ValueError("max_total must be at least 1")
        self._timeout = float(timeout_seconds)
        self._max_pending = max_pending_per_user
        self._max_total = max_total
        self._clock = clock
        self._items: dict[str, Approval] = {}
        self._events: dict[str, asyncio.Event] = {}

    # ---------- housekeeping ----------

    def _finish(self, approval: Approval, status: str) -> None:
        approval.status = status
        event = self._events.get(approval.id)
        if event is not None:
            event.set()

    def _refresh(self, now: float) -> None:
        """Expire late pending items and drop old decided ones."""
        for approval in list(self._items.values()):
            if approval.status == STATUS_PENDING and now >= approval.expires_at:
                self._finish(approval, STATUS_EXPIRED)
            elif (
                approval.status != STATUS_PENDING
                and now >= approval.expires_at + KEEP_DECIDED_SECONDS
            ):
                self._drop(approval.id)

    def _drop(self, approval_id: str) -> None:
        self._items.pop(approval_id, None)
        self._events.pop(approval_id, None)

    def _make_room(self) -> None:
        """At the total limit: drop the oldest decided item, if there is one."""
        if len(self._items) < self._max_total:
            return
        decided = [a for a in self._items.values() if a.status != STATUS_PENDING]
        if decided:
            self._drop(min(decided, key=lambda a: a.created_at).id)

    # ---------- public API ----------

    def request(self, user_id, tool: str, input_text: str) -> Approval:
        now = self._clock()
        self._refresh(now)
        owner = str(user_id)
        pending = sum(
            1 for a in self._items.values()
            if a.user_id == owner and a.status == STATUS_PENDING
        )
        if pending >= self._max_pending:
            raise ApprovalLimitError("Too many approvals are waiting. Decide them first.")
        self._make_room()
        if len(self._items) >= self._max_total:
            raise ApprovalLimitError("Too many approvals are waiting on this server.")
        approval = Approval(
            id=secrets.token_urlsafe(12),
            user_id=owner,
            tool=_clip(str(tool), 100),
            preview=_clip(redact_text(str(input_text)), PREVIEW_CHARS),
            created_at=now,
            expires_at=now + self._timeout,
        )
        self._items[approval.id] = approval
        self._events[approval.id] = asyncio.Event()
        return approval

    def get(self, user_id, approval_id: str) -> Approval | None:
        self._refresh(self._clock())
        approval = self._items.get(approval_id)
        if approval is None or approval.user_id != str(user_id):
            return None  # not found, also for someone else's id
        return approval

    def list_pending(self, user_id) -> list[Approval]:
        self._refresh(self._clock())
        owner = str(user_id)
        found = [
            a for a in self._items.values()
            if a.user_id == owner and a.status == STATUS_PENDING
        ]
        return sorted(found, key=lambda a: a.created_at)

    def decide(self, user_id, approval_id: str, approve: bool) -> Approval | None:
        """Approve or deny. None if it does not exist, is not yours or is already decided."""
        approval = self.get(user_id, approval_id)
        if approval is None or approval.status != STATUS_PENDING:
            return None
        self._finish(approval, STATUS_APPROVED if approve else STATUS_DENIED)
        return approval

    async def wait(self, user_id, approval_id: str) -> str:
        """Wait until the approval is decided or expires. Returns the final status."""
        approval = self.get(user_id, approval_id)
        if approval is None:
            return STATUS_DENIED
        if approval.status != STATUS_PENDING:
            return approval.status
        event = self._events.get(approval_id)
        remaining = max(0.0, approval.expires_at - self._clock())
        if event is not None:
            try:
                await asyncio.wait_for(event.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                pass
        if approval.status == STATUS_PENDING:
            self._finish(approval, STATUS_EXPIRED)
        return approval.status

    def public(self, approval: Approval) -> dict:
        """What the API may show. No user id."""
        left = max(0, int(approval.expires_at - self._clock()))
        return {
            "id": approval.id,
            "tool": approval.tool,
            "preview": approval.preview,
            "status": approval.status,
            "seconds_left": left if approval.status == STATUS_PENDING else 0,
        }