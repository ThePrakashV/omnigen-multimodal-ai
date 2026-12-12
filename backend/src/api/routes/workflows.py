"""Visual Workflow Builder API (Phase 30)."""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Response

from src.agents.graph import AgentEngine, get_agent_engine
from src.api.deps import get_current_user
from src.core.exceptions import BadRequestError, ConflictError
from src.mcp_tools.registry import mcp_tools_dependency
from src.models.user import User
from src.rag.embedder import Embedder, get_embedder
from src.realtime.manager import manager
from src.schemas.chat import ChatMessage
from src.schemas.workflows import (
    Catalog,
    RunInfo,
    RunRequest,
    ValidateRequest,
    ValidateResponse,
    WorkflowInfo,
    WorkflowSaveRequest,
)
from src.security.guard import screen_chat
from src.workflows import store
from src.workflows.engine import RunContext
from src.workflows.executor import RUN_TIMEOUT_SECONDS, WorkflowExecutor, get_executor
from src.workflows.spec import MAX_NODES, WorkflowSpec
from src.workflows.templates import TEMPLATES
from src.workflows.validate import OPERATORS, validate

MAX_INPUT_CHARS = 4000

router = APIRouter(
    prefix="/workflows",
    tags=["Workflows"],
    dependencies=[Depends(get_current_user)],
)

# Refreshes the MCP / UTCP / plugin tools of the agent engine, like /agents does
with_tools = [Depends(mcp_tools_dependency)]
RunId = Annotated[str, Path(min_length=1, max_length=32)]


@router.get("/catalog", response_model=Catalog, dependencies=with_tools)
async def catalog(engine: AgentEngine = Depends(get_agent_engine)) -> dict:
    return {
        "tools": engine.describe()["tools"],
        "operators": list(OPERATORS),
        "templates": TEMPLATES,
        "max_nodes": MAX_NODES,
        "timeout_seconds": RUN_TIMEOUT_SECONDS,
    }


@router.post("/validate", response_model=ValidateResponse, dependencies=with_tools)
async def validate_workflow(
    request: ValidateRequest, engine: AgentEngine = Depends(get_agent_engine)
) -> dict:
    problems = validate(request.spec, set(engine.tools))
    return {"valid": not problems, "problems": [p.public() for p in problems]}


def _screen(spec: WorkflowSpec, inputs: dict[str, str], user_id: int) -> dict[str, str]:
    """Phase 26: the same rate limit, size limit and injection check as the chat."""
    texts = [
        str(node.config[key])
        for node in spec.nodes
        for key in ("default", "prompt", "system", "template")
        if str(node.config.get(key, "")).strip()
    ]
    named = [(name, value) for name, value in inputs.items() if value.strip()]
    messages = [ChatMessage(role="user", content=t) for t in texts + [v for _, v in named]]
    if not messages:
        return inputs
    screened = screen_chat(messages, user_id)
    return {**inputs, **{name: m.content for (name, _), m in zip(named, screened[len(texts):])}}


@router.post("/runs", response_model=RunInfo, status_code=202, dependencies=with_tools)
async def start_run(
    request: RunRequest,
    current_user: User = Depends(get_current_user),
    engine: AgentEngine = Depends(get_agent_engine),
    embedder: Embedder = Depends(get_embedder),
    executor: WorkflowExecutor = Depends(get_executor),
) -> dict:
    """Validate, then run in the background. Progress goes to the WebSocket."""
    problems = validate(request.spec, set(engine.tools))
    if problems:
        raise BadRequestError(
            "The workflow is not valid", details=[p.public() for p in problems]
        )
    known = {str(n.config["name"]).strip() for n in request.spec.nodes if n.type == "input"}
    for name, value in request.inputs.items():
        if name not in known:
            raise BadRequestError(f"Unknown input: {name[:60]}")
        if len(value) > MAX_INPUT_CHARS:
            raise BadRequestError(f"Input '{name}' is too long (max {MAX_INPUT_CHARS})")
    inputs = _screen(request.spec, request.inputs, current_user.id)

    async def emit(frame: dict) -> None:
        await manager.send_to_user(str(current_user.id), frame)

    ctx = RunContext(
        user_id=current_user.id, agent_engine=engine, embedder=embedder,
        inputs=inputs, tools=dict(engine.tools),
    )
    return await executor.start(request.spec, ctx, request.workflow_id, emit)


def _settle(run: dict, executor: WorkflowExecutor, user_id: int) -> dict:
    """A run that says "running" but has no task was cut off by a server restart."""
    if run["status"] != "running" or executor.is_active(run["id"]):
        return run
    fresh = store.get_run(user_id, run["id"])
    if fresh["status"] != "running":
        return fresh
    store.update_run(run["id"], status="failed", error="The server restarted during this run")
    return store.get_run(user_id, run["id"])


@router.get("/runs", response_model=list[RunInfo])
async def list_runs(
    current_user: User = Depends(get_current_user),
    executor: WorkflowExecutor = Depends(get_executor),
) -> list[dict]:
    runs = await asyncio.to_thread(store.list_runs, current_user.id)
    return [_settle(r, executor, current_user.id) for r in runs]


@router.get("/runs/{run_id}", response_model=RunInfo)
async def get_run(
    run_id: RunId,
    current_user: User = Depends(get_current_user),
    executor: WorkflowExecutor = Depends(get_executor),
) -> dict:
    run = await asyncio.to_thread(store.get_run, current_user.id, run_id)
    return _settle(run, executor, current_user.id)


@router.post("/runs/{run_id}/cancel", response_model=RunInfo)
async def cancel_run(
    run_id: RunId,
    current_user: User = Depends(get_current_user),
    executor: WorkflowExecutor = Depends(get_executor),
) -> dict:
    return await executor.cancel(current_user.id, run_id)


@router.delete("/runs/{run_id}", status_code=204)
async def delete_run(
    run_id: RunId,
    current_user: User = Depends(get_current_user),
    executor: WorkflowExecutor = Depends(get_executor),
) -> Response:
    if executor.is_active(run_id):
        raise ConflictError("Cancel the run before deleting it")
    await asyncio.to_thread(store.delete_run, current_user.id, run_id)
    return Response(status_code=204)


@router.get("", response_model=list[WorkflowInfo])
def list_workflows(current_user: User = Depends(get_current_user)) -> list[dict]:
    return store.list_workflows(current_user.id)


@router.post("", response_model=WorkflowInfo, status_code=201)
def create_workflow(
    request: WorkflowSaveRequest, current_user: User = Depends(get_current_user)
) -> dict:
    return store.save_workflow(current_user.id, None, request.name, request.description,
                               request.spec.model_dump())


@router.get("/{workflow_id}", response_model=WorkflowInfo)
def get_workflow(workflow_id: int, current_user: User = Depends(get_current_user)) -> dict:
    return store.get_workflow(current_user.id, workflow_id)


@router.put("/{workflow_id}", response_model=WorkflowInfo)
def update_workflow(
    workflow_id: int,
    request: WorkflowSaveRequest,
    current_user: User = Depends(get_current_user),
) -> dict:
    return store.save_workflow(current_user.id, workflow_id, request.name, request.description,
                               request.spec.model_dump())


@router.delete("/{workflow_id}", status_code=204)
def delete_workflow(workflow_id: int, current_user: User = Depends(get_current_user)) -> Response:
    store.delete_workflow(current_user.id, workflow_id)
    return Response(status_code=204)