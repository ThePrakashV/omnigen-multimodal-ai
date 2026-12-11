import asyncio

from fastapi import APIRouter, Depends

from src.api.deps import get_current_user
from src.core.exceptions import BadRequestError
from src.llm.registry import get_provider
from src.reasoning import service
from src.reasoning.errors import ReasoningInputError
from src.reasoning.solver import solve
from src.schemas.reasoning import (
    DecideRequest,
    DecideResponse,
    PlanRequest,
    PlanResponse,
    ReasoningStatus,
    RulesRunRequest,
    RulesRunResponse,
    ScheduleRequest,
    ScheduleResponse,
    SolveRequest,
    SolveResponse,
)

router = APIRouter(
    prefix="/reasoning",
    tags=["Reasoning"],
    dependencies=[Depends(get_current_user)],
)


async def _run(function, request):
    """Run a pure engine in a worker thread; bad input becomes a clean 400."""
    try:
        return await asyncio.to_thread(function, request)
    except ReasoningInputError as exc:
        raise BadRequestError(str(exc)) from exc


@router.get("/status", response_model=ReasoningStatus)
async def reasoning_status() -> ReasoningStatus:
    """Engines and limits. Loads nothing."""
    return service.status()


@router.post("/rules/run", response_model=RulesRunResponse)
async def rules_run(request: RulesRunRequest) -> RulesRunResponse:
    """Forward chaining over IF-THEN rules, with optional 'why' chains."""
    return await _run(service.run_rules, request)


@router.post("/plan", response_model=PlanResponse)
async def make_plan(request: PlanRequest) -> PlanResponse:
    """Shortest list of actions that reaches the goal."""
    return await _run(service.run_plan, request)


@router.post("/schedule", response_model=ScheduleResponse)
async def make_schedule(request: ScheduleRequest) -> ScheduleResponse:
    """Start times, total time and critical path for dependent tasks."""
    return await _run(service.run_schedule, request)


@router.post("/decide", response_model=DecideResponse)
async def make_decision(request: DecideRequest) -> DecideResponse:
    """Weighted scoring of options with a per-criterion breakdown."""
    return await _run(service.run_decide, request)


@router.post("/solve", response_model=SolveResponse)
async def solve_question(request: SolveRequest) -> SolveResponse:
    """The model structures the question, an engine solves it."""
    question = request.question.strip()
    if not question:
        raise BadRequestError("Question is empty")
    provider = get_provider(request.provider)
    return await solve(question, provider, request.model)