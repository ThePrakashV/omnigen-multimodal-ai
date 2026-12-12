"""Task Execution Center API (Phase 33)."""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Response

from src.agents.graph import AgentEngine, get_agent_engine
from src.api.deps import get_current_user
from src.core.exceptions import BadRequestError, ConflictError
from src.llm.registry import get_provider
from src.mcp_tools.registry import mcp_tools_dependency
from src.models.user import User
from src.rag.embedder import Embedder, get_embedder
from src.schemas.chat import ChatMessage
from src.schemas.tasks import (
    ModelChoice,
    PlanUpdate,
    TaskCatalog,
    TaskDraft,
    TaskInfo,
)
from src.security.guard import screen_chat
from src.tasks import planner, store
from src.tasks.engine import (
    TaskContext,
    TaskExecutor,
    audit,
    get_task_executor,
    needs_approval,
)
from src.tasks.spec import MAX_STEPS, TaskPlan
from src.tasks.validate import validate
from src.workflows import store as workflow_store

router = APIRouter(prefix="/tasks", tags=["Tasks"], dependencies=[Depends(get_current_user)])

# Refreshes the MCP / UTCP / plugin tools of the agent engine, like /agents does
with_tools = [Depends(mcp_tools_dependency)]
TaskId = Annotated[str, Path(min_length=1, max_length=32)]


def _screen(texts: list[str], user_id: int) -> list[str]:
    """Phase 26: the same rate limit, size limit and injection check as the chat."""
    messages = [ChatMessage(role="user", content=t) for t in texts]
    return [m.content for m in screen_chat(messages, user_id)] if messages else []


def _settle(task: dict, executor: TaskExecutor, user_id: int) -> dict:
    """A task that says "running" but has no runner was cut off by a server restart."""
    if task["status"] != "running" or executor.is_active(task["id"]):
        return task
    fresh = store.get(user_id, task["id"])
    if fresh["status"] != "running":
        return fresh
    steps = {
        k: {**v, "state": "skipped", "approval_id": ""}
        if v.get("state") in ("pending", "running", "waiting_approval")
        else v
        for k, v in fresh["steps"].items()
    }
    store.update(task["id"], status="interrupted", steps=steps,
                 error="The server restarted during this task. Press Run to resume")
    return store.get(user_id, task["id"])


def _editable(user_id: int, task_id: str, executor: TaskExecutor) -> dict:
    task = store.get(user_id, task_id)  # owner check
    if executor.is_active(task_id):
        raise ConflictError("Cancel the task first")
    return task


@router.get("/catalog", response_model=TaskCatalog, dependencies=with_tools)
async def catalog(
    user: User = Depends(get_current_user),
    engine: AgentEngine = Depends(get_agent_engine),
) -> dict:
    workflows = await asyncio.to_thread(workflow_store.list_workflows, user.id)
    return {
        "tools": [
            {"name": t.name, "description": t.description,
             "needs_approval": needs_approval(t.name)}
            for t in engine.tools.values()
        ],
        "workflows": [{"id": w["id"], "name": w["name"]} for w in workflows],
        "max_steps": MAX_STEPS,
    }


@router.get("", response_model=list[TaskInfo])
async def list_tasks(
    user: User = Depends(get_current_user),
    executor: TaskExecutor = Depends(get_task_executor),
) -> list[dict]:
    tasks = await asyncio.to_thread(store.list_all, user.id)
    return [_settle(t, executor, user.id) for t in tasks]


@router.post("", response_model=TaskInfo, status_code=201)
async def create_task(body: TaskDraft, user: User = Depends(get_current_user)) -> dict:
    return await asyncio.to_thread(store.create, user.id, body.goal, body.plan.model_dump())


@router.get("/{task_id}", response_model=TaskInfo)
async def get_task(
    task_id: TaskId,
    user: User = Depends(get_current_user),
    executor: TaskExecutor = Depends(get_task_executor),
) -> dict:
    task = await asyncio.to_thread(store.get, user.id, task_id)
    return _settle(task, executor, user.id)


@router.put("/{task_id}/plan", response_model=TaskInfo)
async def save_plan(
    task_id: TaskId,
    body: PlanUpdate,
    user: User = Depends(get_current_user),
    executor: TaskExecutor = Depends(get_task_executor),
) -> dict:
    """Save a draft. It may be unfinished; it is checked when it runs."""
    _editable(user.id, task_id, executor)
    return store.set_plan(user.id, task_id, body.plan.model_dump())


@router.post("/{task_id}/plan/generate", response_model=TaskInfo, dependencies=with_tools)
async def generate_plan(
    task_id: TaskId,
    body: ModelChoice,
    user: User = Depends(get_current_user),
    engine: AgentEngine = Depends(get_agent_engine),
    executor: TaskExecutor = Depends(get_task_executor),
) -> dict:
    task = _editable(user.id, task_id, executor)
    goal = _screen([task["goal"]], user.id)[0]
    plan = await planner.make_plan(goal, dict(engine.tools), get_provider(body.provider))
    _editable(user.id, task_id, executor)  # it may have been started meanwhile
    return store.set_plan(user.id, task_id, plan.model_dump())


@router.post("/{task_id}/run", response_model=TaskInfo, status_code=202,
             dependencies=with_tools)
async def run_task(
    task_id: TaskId,
    body: ModelChoice,
    user: User = Depends(get_current_user),
    engine: AgentEngine = Depends(get_agent_engine),
    embedder: Embedder = Depends(get_embedder),
    executor: TaskExecutor = Depends(get_task_executor),
) -> dict:
    """Run is the user's approval of the plan. A failed task resumes after its done steps."""
    task = _editable(user.id, task_id, executor)
    if task["status"] == "done":
        raise ConflictError("This task is done. Save the plan again to run it again")
    plan = TaskPlan.model_validate(task["plan"])
    problems = validate(plan, set(engine.tools))
    if problems:
        raise BadRequestError("The plan is not valid", details=problems)
    # Only texts that reach a model are screened; a calculator input is not a prompt
    _screen([s.input for s in plan.steps if s.kind in ("llm", "agent") and s.input.strip()],
            user.id)
    if body.provider:
        get_provider(body.provider)  # fail now, not in the background
    ctx = TaskContext(user.id, engine, embedder, dict(engine.tools), body.provider)
    await executor.start(task_id, plan, task["steps"], ctx)
    return store.get(user.id, task_id)


@router.post("/{task_id}/cancel", response_model=TaskInfo)
async def cancel_task(
    task_id: TaskId,
    user: User = Depends(get_current_user),
    executor: TaskExecutor = Depends(get_task_executor),
) -> dict:
    store.get(user.id, task_id)  # owner check
    if executor.is_active(task_id):
        await executor.cancel(task_id)
        task = store.get(user.id, task_id)
        if task["status"] == "running":  # cancelled before it could start
            store.update(task_id, status="cancelled", error="Stopped by the user")
    return store.get(user.id, task_id)


@router.delete("/{task_id}", status_code=204)
async def delete_task(
    task_id: TaskId,
    user: User = Depends(get_current_user),
    executor: TaskExecutor = Depends(get_task_executor),
) -> Response:
    _editable(user.id, task_id, executor)
    await asyncio.to_thread(store.remove, user.id, task_id)
    audit(user.id, "task_deleted", task_id)
    return Response(status_code=204)