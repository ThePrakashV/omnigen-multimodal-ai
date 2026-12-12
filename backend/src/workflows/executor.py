"""The stable execution interface (Phase 30C).

Routes only use WorkflowExecutor: start, cancel, is_active. LocalExecutor runs the workflow
as a background task in this process, one run at a time. Phase 33 (Task Execution Engine)
can replace it through get_executor() without touching the routes, the format or the page.
"""

import asyncio
import copy
import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Protocol

from src.core.exceptions import ConflictError
from src.workflows import store
from src.workflows.engine import NodeFailed, RunContext, execute_workflow
from src.workflows.spec import WorkflowSpec

logger = logging.getLogger("omnigen.workflows")

RUN_TIMEOUT_SECONDS = 600
PREVIEW_CHARS = 2000  # node output kept in the run (final outputs are kept whole)

Emit = Callable[[dict], Awaitable[None]]


class WorkflowExecutor(Protocol):
    async def start(self, spec: WorkflowSpec, ctx: RunContext, workflow_id: int | None,
                    emit: Emit) -> dict: ...

    async def cancel(self, user_id: int, run_id: str) -> dict: ...

    def is_active(self, run_id: str) -> bool: ...


class LocalExecutor:
    def __init__(self, timeout_seconds: float = RUN_TIMEOUT_SECONDS) -> None:
        self.timeout_seconds = timeout_seconds
        self._tasks: dict[str, asyncio.Task] = {}

    def is_active(self, run_id: str) -> bool:
        return run_id in self._tasks

    async def start(self, spec: WorkflowSpec, ctx: RunContext, workflow_id: int | None,
                    emit: Emit) -> dict:
        if self._tasks:
            raise ConflictError("Another workflow is running. Wait for it or cancel it")
        run_id = uuid.uuid4().hex
        nodes = {n.id: {"state": "pending", "output": ""} for n in spec.nodes}
        # Reserve the slot before the first await, so two requests cannot both start
        self._tasks[run_id] = None  # type: ignore[assignment]
        try:
            run = await asyncio.to_thread(
                store.create_run, ctx.user_id, run_id, workflow_id, nodes
            )
        except BaseException:
            del self._tasks[run_id]
            raise
        task = asyncio.create_task(self._run(run_id, spec, ctx, copy.deepcopy(nodes), emit))
        self._tasks[run_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(run_id, None))
        return run

    async def _run(self, run_id: str, spec: WorkflowSpec, ctx: RunContext, nodes: dict,
                   emit: Emit) -> None:
        async def push(node_id: str, state: str, message: str) -> None:
            try:
                await emit({"type": "workflow_status", "run_id": run_id, "node_id": node_id,
                            "state": state, "message": message[:200]})
            except Exception:
                logger.warning("Workflow status push failed", exc_info=True)

        async def notify(node_id: str, state: str, message: str) -> None:
            if node_id:
                keep = message if state in ("done", "error") else ""
                nodes[node_id] = {"state": state, "output": keep[:PREVIEW_CHARS]}
                # A short write on the event loop on purpose: parallel nodes cannot overlap,
                # and no late thread can overwrite the final state after a cancel
                store.update_run(run_id, nodes=copy.deepcopy(nodes))
            await push(node_id, state, message)

        status, outputs, error = "failed", {}, ""
        try:
            outputs = await asyncio.wait_for(
                execute_workflow(spec, ctx, notify), timeout=self.timeout_seconds
            )
            status = "done"
        except NodeFailed as exc:
            error = f"{exc.node_id}: {exc.message}"
        except asyncio.TimeoutError:
            error = "The workflow took too long and was stopped"
        except asyncio.CancelledError:
            status, error = "cancelled", "Stopped by the user"
        except Exception:
            logger.exception("Workflow run failed: %s", run_id)
            error = "The workflow failed unexpectedly"
        for item in nodes.values():
            if item["state"] in ("pending", "running"):
                item["state"] = "skipped"
        store.update_run(run_id, nodes=nodes, status=status, outputs=outputs, error=error)
        await push("", status, error)

    async def cancel(self, user_id: int, run_id: str) -> dict:
        run = await asyncio.to_thread(store.get_run, user_id, run_id)  # owner check
        task = self._tasks.get(run_id)
        if task is None:
            return run
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        run = await asyncio.to_thread(store.get_run, user_id, run_id)
        if run["status"] == "running":  # cancelled before it could start
            store.update_run(run_id, status="cancelled", error="Stopped by the user")
            run = await asyncio.to_thread(store.get_run, user_id, run_id)
        return run


_executor: LocalExecutor | None = None


def get_executor() -> WorkflowExecutor:
    """FastAPI dependency."""
    global _executor
    if _executor is None:
        _executor = LocalExecutor()
    return _executor