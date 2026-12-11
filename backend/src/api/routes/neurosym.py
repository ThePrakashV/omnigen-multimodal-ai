import asyncio

from fastapi import APIRouter, Depends

from src.api.deps import get_current_user
from src.core.exceptions import BadRequestError
from src.llm.registry import get_provider
from src.neurosym import service
from src.neurosym.errors import NeuroSymInputError
from src.neurosym.solver import generate_hypotheses, solve
from src.schemas.neurosym import (
    BayesCompareRequest,
    BayesCompareResponse,
    BayesQueryRequest,
    BayesQueryResponse,
    BeliefUpdateRequest,
    BeliefUpdateResponse,
    BootstrapRequest,
    CausalAnalyzeRequest,
    CausalAnalyzeResponse,
    DiscoverRequest,
    DiscoverResponse,
    HypothesesEvaluateRequest,
    HypothesesEvaluateResponse,
    HypothesesGenerateRequest,
    HypothesesGenerateResponse,
    IntervalResponse,
    NeuroSolveRequest,
    NeuroSolveResponse,
    NeuroSymStatus,
    ProbDecideRequest,
    ProbDecideResponse,
    RateRequest,
    RulesConfidenceRequest,
    RulesConfidenceResponse,
    UtilityRequest,
    UtilityResponse,
)

router = APIRouter(
    prefix="/neurosym",
    tags=["Neuro-Symbolic"],
    dependencies=[Depends(get_current_user)],
)


async def _run(function, request):
    """Run a pure engine in a worker thread; bad input becomes a clean 400."""
    try:
        return await asyncio.to_thread(function, request)
    except NeuroSymInputError as exc:
        raise BadRequestError(str(exc)) from exc


@router.get("/status", response_model=NeuroSymStatus)
async def neurosym_status() -> NeuroSymStatus:
    """Engines, evidence levels and limits. Loads nothing."""
    return service.status()


@router.post("/causal/analyze", response_model=CausalAnalyzeResponse)
async def causal_analyze(request: CausalAnalyzeRequest) -> CausalAnalyzeResponse:
    """Confounders, mediators, adjustment set and independence checks for a causal graph."""
    return await _run(service.run_causal, request)


@router.post("/bayes/query", response_model=BayesQueryResponse)
async def bayes_query(request: BayesQueryRequest) -> BayesQueryResponse:
    """Exact probabilities in a small Bayesian network (see vs set)."""
    return await _run(service.run_bayes_query, request)


@router.post("/bayes/compare", response_model=BayesCompareResponse)
async def bayes_compare(request: BayesCompareRequest) -> BayesCompareResponse:
    """Seeing X versus setting X: the gap is the confounding."""
    return await _run(service.run_bayes_compare, request)


@router.post("/uncertainty/bootstrap", response_model=IntervalResponse)
async def uncertainty_bootstrap(request: BootstrapRequest) -> IntervalResponse:
    """Bootstrap interval for the mean or median."""
    return await _run(service.run_bootstrap, request)


@router.post("/uncertainty/rate", response_model=IntervalResponse)
async def uncertainty_rate(request: RateRequest) -> IntervalResponse:
    """Credible interval for a rate (successes out of trials)."""
    return await _run(service.run_rate, request)


@router.post("/evidence/update", response_model=BeliefUpdateResponse)
async def evidence_update(request: BeliefUpdateRequest) -> BeliefUpdateResponse:
    """Update a belief with likelihood ratios."""
    return await _run(service.run_belief, request)


@router.post("/evidence/decide", response_model=UtilityResponse)
async def evidence_decide(request: UtilityRequest) -> UtilityResponse:
    """Rank options by expected utility."""
    return await _run(service.run_utility, request)


@router.post("/discover", response_model=DiscoverResponse)
async def discover(request: DiscoverRequest) -> DiscoverResponse:
    """Candidate causal relationships found in numeric data (not proof)."""
    return await _run(service.run_discover, request)


@router.post("/hypotheses/evaluate", response_model=HypothesesEvaluateResponse)
async def hypotheses_evaluate(request: HypothesesEvaluateRequest) -> HypothesesEvaluateResponse:
    """Test your own cause -> effect hypotheses against data and/or a graph."""
    return await _run(service.run_hypotheses_evaluate, request)


@router.post("/hypotheses/generate", response_model=HypothesesGenerateResponse)
async def hypotheses_generate(request: HypothesesGenerateRequest) -> HypothesesGenerateResponse:
    """The model proposes hypotheses; the engines test them."""
    provider = get_provider(request.provider)
    return await generate_hypotheses(
        request.variables,
        request.context.strip(),
        request.max_hypotheses,
        request.columns,
        [(e.cause, e.effect) for e in request.edges],
        request.alpha,
        provider,
        request.model,
    )


@router.post("/bridge/rules-confidence", response_model=RulesConfidenceResponse)
async def bridge_rules_confidence(request: RulesConfidenceRequest) -> RulesConfidenceResponse:
    """Phase 20 rules plus a confidence for every derived fact."""
    return await _run(service.run_rules_confidence, request)


@router.post("/bridge/decide", response_model=ProbDecideResponse)
async def bridge_decide(request: ProbDecideRequest) -> ProbDecideResponse:
    """Phase 20 decision engine with probabilistic outcomes and a stability check."""
    return await _run(service.run_prob_decide, request)


@router.post("/solve", response_model=NeuroSolveResponse)
async def solve_question(request: NeuroSolveRequest) -> NeuroSolveResponse:
    """The model structures the question, an engine solves it."""
    question = request.question.strip()
    if not question:
        raise BadRequestError("Question is empty")
    provider = get_provider(request.provider)
    return await solve(question, provider, request.model)