from typing import Any, Literal

from pydantic import BaseModel, Field

from src.schemas.reasoning import CriterionIn, OptionScoreOut

EvidenceLevel = Literal["association_only", "causal_hypothesis", "adjusted_observational", "experimental"]


class ConfidenceOut(BaseModel):
    score: float
    label: str
    evidence_level: EvidenceLevel
    cap: float
    statement: str
    caveats: list[str]


# --------------------------------------------------------------- causal graph
class EdgeIn(BaseModel):
    cause: str = Field(min_length=1, max_length=60)
    effect: str = Field(min_length=1, max_length=60)


class IndependenceQueryIn(BaseModel):
    x: str = Field(min_length=1, max_length=60)
    y: str = Field(min_length=1, max_length=60)
    given: list[str] = Field(default_factory=list, max_length=10)


class IndependenceOut(BaseModel):
    x: str
    y: str
    given: list[str]
    separated: bool


class CausalAnalyzeRequest(BaseModel):
    edges: list[EdgeIn] = Field(min_length=1, max_length=100)
    nodes: list[str] = Field(default_factory=list, max_length=30)
    treatment: str = Field(min_length=1, max_length=60)
    outcome: str = Field(min_length=1, max_length=60)
    independence: list[IndependenceQueryIn] = Field(default_factory=list, max_length=10)


class CausalAnalyzeResponse(BaseModel):
    treatment: str
    outcome: str
    effect_possible: bool
    adjustment_set: list[str]
    valid: bool
    confounders: list[str]
    mediators: list[str]
    assumptions: list[str]
    notes: list[str]
    independence: list[IndependenceOut]
    confidence: ConfidenceOut
    statement: str


# ------------------------------------------------------------ Bayesian network
class CptRowIn(BaseModel):
    given: list[str] = Field(default_factory=list, max_length=5)
    probs: list[float] = Field(min_length=2, max_length=5)


class BayesNodeIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    states: list[str] = Field(min_length=2, max_length=5)
    parents: list[str] = Field(default_factory=list, max_length=5)
    cpt: list[CptRowIn] = Field(min_length=1, max_length=3125)


class BayesQueryRequest(BaseModel):
    nodes: list[BayesNodeIn] = Field(min_length=1, max_length=20)
    target: str = Field(min_length=1, max_length=60)
    evidence: dict[str, str] = Field(default_factory=dict, max_length=20)
    do: dict[str, str] = Field(default_factory=dict, max_length=20)


class BayesQueryResponse(BaseModel):
    target: str
    distribution: dict[str, float]
    evidence: dict[str, str]
    do: dict[str, str]
    statement: str


class BayesCompareRequest(BaseModel):
    nodes: list[BayesNodeIn] = Field(min_length=1, max_length=20)
    target: str = Field(min_length=1, max_length=60)
    treatment: str = Field(min_length=1, max_length=60)
    state: str = Field(min_length=1, max_length=60)
    evidence: dict[str, str] = Field(default_factory=dict, max_length=20)


class BayesCompareResponse(BaseModel):
    target: str
    treatment: str
    state: str
    observe: dict[str, float]
    do: dict[str, float]
    gap: float
    differs: bool
    statement: str


# ---------------------------------------------------------------- uncertainty
class BootstrapRequest(BaseModel):
    values: list[float] = Field(min_length=2, max_length=20000)
    statistic: Literal["mean", "median"] = "mean"
    level: float = Field(default=0.95, gt=0.5, lt=1.0)
    n_boot: int = Field(default=1000, ge=100, le=5000)
    seed: int = Field(default=0, ge=0, le=2147483647)


class RateRequest(BaseModel):
    successes: int = Field(ge=0, le=1000000000)
    trials: int = Field(ge=1, le=1000000000)
    level: float = Field(default=0.95, gt=0.5, lt=1.0)
    seed: int = Field(default=0, ge=0, le=2147483647)


class IntervalResponse(BaseModel):
    kind: Literal["bootstrap_mean", "bootstrap_median", "rate"]
    estimate: float
    low: float
    high: float
    width: float
    level: float
    n: int
    statement: str


# ------------------------------------------------------------------- evidence
class EvidenceItemIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    likelihood_ratio: float | None = Field(default=None, gt=0)
    sensitivity: float | None = Field(default=None, gt=0, lt=1)
    specificity: float | None = Field(default=None, gt=0, lt=1)
    positive: bool = True


class BeliefUpdateRequest(BaseModel):
    prior: float = Field(gt=0, lt=1)
    items: list[EvidenceItemIn] = Field(min_length=1, max_length=20)


class BeliefStepOut(BaseModel):
    evidence: str
    likelihood_ratio: float
    probability_after: float


class BeliefUpdateResponse(BaseModel):
    prior: float
    posterior: float
    steps: list[BeliefStepOut]
    assumptions: list[str]
    statement: str


class OutcomeIn(BaseModel):
    probability: float = Field(ge=0, le=1)
    utility: float


class UtilityRequest(BaseModel):
    options: dict[str, list[OutcomeIn]] = Field(min_length=1, max_length=20)


class RankedOut(BaseModel):
    name: str
    expected_utility: float


class UtilityResponse(BaseModel):
    ranking: list[RankedOut]
    best: str
    margin: float | None
    tie: bool
    statement: str


# ------------------------------------------------------------------ discovery
class DiscoverRequest(BaseModel):
    columns: dict[str, list[float]] = Field(min_length=2, max_length=20)
    alpha: float = Field(default=0.01, ge=0.0001, le=0.2)
    max_conditioning: int = Field(default=2, ge=0, le=3)


class DiscoveredEdgeOut(BaseModel):
    a: str
    b: str
    directed: bool
    correlation: float
    evidence_level: EvidenceLevel
    note: str


class DiscoverResponse(BaseModel):
    variables: list[str]
    edges: list[DiscoveredEdgeOut]
    n_rows: int
    alpha: float
    tests_run: int
    limit_reached: bool
    conflicts: int
    assumptions: list[str]
    warnings: list[str]
    confidence: ConfidenceOut
    statement: str


# --------------------------------------------------------------- hypotheses
class HypothesisIn(BaseModel):
    cause: str = Field(min_length=1, max_length=60)
    effect: str = Field(min_length=1, max_length=60)
    mechanism: str = Field(default="", max_length=200)


class HypothesesEvaluateRequest(BaseModel):
    hypotheses: list[HypothesisIn] = Field(min_length=1, max_length=20)
    columns: dict[str, list[float]] | None = None
    edges: list[EdgeIn] = Field(default_factory=list, max_length=100)
    alpha: float = Field(default=0.05, ge=0.001, le=0.2)


class HypothesisOut(BaseModel):
    cause: str
    effect: str
    mechanism: str
    verdict: Literal["untested", "association_found", "no_association", "contradicts_graph"]
    correlation: float | None
    ci_low: float | None
    ci_high: float | None
    p_value: float | None
    adjustment_set: list[str]
    adjusted_correlation: float | None
    adjusted_p_value: float | None
    evidence_level: EvidenceLevel
    confidence: ConfidenceOut
    notes: list[str]


class HypothesesEvaluateResponse(BaseModel):
    results: list[HypothesisOut]
    statement: str


class HypothesesGenerateRequest(BaseModel):
    variables: list[str] = Field(min_length=2, max_length=20)
    context: str = Field(default="", max_length=1000)
    max_hypotheses: int = Field(default=5, ge=1, le=10)
    columns: dict[str, list[float]] | None = None
    edges: list[EdgeIn] = Field(default_factory=list, max_length=100)
    alpha: float = Field(default=0.05, ge=0.001, le=0.2)
    provider: str | None = None
    model: str | None = Field(default=None, max_length=100)


class HypothesesGenerateResponse(BaseModel):
    proposed: int
    dropped: list[str]
    results: list[HypothesisOut]
    statement: str
    provider: str
    attempts: int
    elapsed_ms: int


# ------------------------------------------------------- Phase 20 bridge
class FactConfIn(BaseModel):
    fact: str = Field(min_length=1, max_length=200)
    confidence: float = Field(default=1.0, gt=0, le=1)


class RuleConfIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    if_all: list[str] = Field(min_length=1, max_length=10)
    then: str = Field(min_length=1, max_length=200)
    confidence: float = Field(default=1.0, gt=0, le=1)


class RulesConfidenceRequest(BaseModel):
    rules: list[RuleConfIn] = Field(min_length=1, max_length=200)
    facts: list[FactConfIn] = Field(default_factory=list, max_length=500)


class DerivedFactOut(BaseModel):
    fact: str
    confidence: float
    rules: list[str]


class RulesConfidenceResponse(BaseModel):
    given: dict[str, float]
    derived: list[DerivedFactOut]
    assumptions: list[str]
    statement: str


class ProbOutcomeIn(BaseModel):
    probability: float = Field(ge=0, le=1)
    value: float


class ProbDecideRequest(BaseModel):
    options: dict[str, dict[str, list[ProbOutcomeIn]]] = Field(min_length=1, max_length=20)
    criteria: list[CriterionIn] = Field(min_length=1, max_length=10)
    draws: int = Field(default=300, ge=100, le=1000)
    seed: int = Field(default=0, ge=0, le=2147483647)


class ProbDecideResponse(BaseModel):
    ranking: list[OptionScoreOut]
    best: str
    margin: float | None
    tie: bool
    win_share: dict[str, float]
    best_stable: bool
    draws: int
    statement: str


# ---------------------------------------------------------------------- solve
class NeuroSolveRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    provider: str | None = None
    model: str | None = Field(default=None, max_length=100)


class NeuroSolveResponse(BaseModel):
    kind: Literal["causal", "bayes", "belief", "utility"]
    problem: dict[str, Any]
    result: dict[str, Any]
    summary: str
    caveat: str
    provider: str
    attempts: int
    elapsed_ms: int


class NeuroSymStatus(BaseModel):
    engines: list[str]
    solver_kinds: list[str]
    evidence_levels: list[str]
    limits: dict[str, int]