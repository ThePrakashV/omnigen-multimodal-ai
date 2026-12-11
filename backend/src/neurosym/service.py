"""Glue between the API schemas and the pure Phase 21 engines. No HTTP, no model.

These functions raise NeuroSymInputError for unusable input. The route turns
that into HTTP 400; the solver uses it as feedback for the model.
Every statement is built from engine output, never written by the model.
"""

from __future__ import annotations

from src.neurosym import bayes, bridge, causal, discovery, evidence, hypotheses, uncertainty
from src.neurosym.confidence import LEVELS, score_confidence
from src.neurosym.errors import NeuroSymInputError
from src.reasoning import decision
from src.schemas.neurosym import (
    BayesCompareRequest,
    BayesCompareResponse,
    BayesNodeIn,
    BayesQueryRequest,
    BayesQueryResponse,
    BeliefStepOut,
    BeliefUpdateRequest,
    BeliefUpdateResponse,
    BootstrapRequest,
    CausalAnalyzeRequest,
    CausalAnalyzeResponse,
    ConfidenceOut,
    DerivedFactOut,
    DiscoveredEdgeOut,
    DiscoverRequest,
    DiscoverResponse,
    HypothesesEvaluateRequest,
    HypothesesEvaluateResponse,
    HypothesisOut,
    IndependenceOut,
    IntervalResponse,
    NeuroSymStatus,
    ProbDecideRequest,
    ProbDecideResponse,
    RankedOut,
    RateRequest,
    RulesConfidenceRequest,
    RulesConfidenceResponse,
    UtilityRequest,
    UtilityResponse,
)
from src.schemas.reasoning import OptionScoreOut

CAUSAL_STATEMENT = (
    "This follows from the graph you gave. It is only as true as the graph: "
    "the arrows are assumptions, not something this calculation proves."
)
DISCOVERY_STATEMENT = (
    "These are candidate relationships found from correlations. They are not proven causes: "
    "a line may come from a hidden common cause, and an undirected line has no known direction."
)
HYPOTHESES_STATEMENT = (
    "Hypotheses are proposals to test, not facts. A match with data is association; "
    "causal wording needs the listed assumptions or an experiment."
)


def r4(value: float | None) -> float | None:
    return None if value is None else round(float(value), 4)


def _confidence_out(data: dict) -> ConfidenceOut:
    return ConfidenceOut(**data)


# ---------------------------------------------------------------------- causal
def run_causal(request: CausalAnalyzeRequest) -> CausalAnalyzeResponse:
    graph = causal.make_graph([(e.cause, e.effect) for e in request.edges], nodes=request.nodes)
    found = causal.backdoor_adjustment(graph, request.treatment, request.outcome)
    queries = [
        IndependenceOut(
            x=q.x,
            y=q.y,
            given=list(q.given),
            separated=causal.d_separated(graph, q.x, q.y, q.given),
        )
        for q in request.independence
    ]
    confidence = score_confidence("causal_hypothesis", assumptions=len(found["assumptions"]))
    return CausalAnalyzeResponse(
        treatment=found["treatment"],
        outcome=found["outcome"],
        effect_possible=found["effect_possible"],
        adjustment_set=found["adjustment_set"],
        valid=found["valid"],
        confounders=found["confounders"],
        mediators=found["mediators"],
        assumptions=found["assumptions"],
        notes=found["notes"],
        independence=queries,
        confidence=_confidence_out(confidence),
        statement=CAUSAL_STATEMENT,
    )


# ----------------------------------------------------------------------- bayes
def _build_net(nodes: list[BayesNodeIn]) -> bayes.BayesNet:
    built: list[bayes.Node] = []
    for node in nodes:
        table = {tuple(row.given): tuple(row.probs) for row in node.cpt}
        if len(table) != len(node.cpt):
            raise NeuroSymInputError(f"{node.name}: a combination of parent states is listed twice.")
        built.append(bayes.make_node(node.name, node.states, node.parents, table))
    return bayes.make_network(built)


def _round_distribution(values: dict[str, float]) -> dict[str, float]:
    return {state: round(float(p), 4) for state, p in values.items()}


def run_bayes_query(request: BayesQueryRequest) -> BayesQueryResponse:
    net = _build_net(request.nodes)
    distribution = bayes.query(net, request.target, request.evidence, request.do)
    return BayesQueryResponse(
        target=request.target,
        distribution=_round_distribution(distribution),
        evidence=dict(request.evidence),
        do=dict(request.do),
        statement=(
            "Exact answer for the network you gave. 'evidence' means we SEE a value; "
            "'do' means we SET it. The answer is only as good as the probabilities and arrows you entered."
        ),
    )


def run_bayes_compare(request: BayesCompareRequest) -> BayesCompareResponse:
    net = _build_net(request.nodes)
    found = bayes.observe_vs_do(net, request.target, request.treatment, request.state, request.evidence)
    gap = round(found["gap"], 4)
    differs = found["gap"] > 0.05
    if differs:
        statement = (
            f"Seeing {request.treatment}={request.state} and setting it give different answers "
            f"(largest gap {gap}). The association is not the causal effect: part of it travels "
            "through other paths (confounding)."
        )
    else:
        statement = (
            f"Seeing and setting {request.treatment}={request.state} agree (gap {gap}), "
            "so this network shows little confounding for this question."
        )
    return BayesCompareResponse(
        target=request.target,
        treatment=request.treatment,
        state=request.state,
        observe=_round_distribution(found["observe"]),
        do=_round_distribution(found["do"]),
        gap=gap,
        differs=differs,
        statement=statement,
    )


# ----------------------------------------------------------------- uncertainty
def run_bootstrap(request: BootstrapRequest) -> IntervalResponse:
    found = uncertainty.bootstrap_ci(
        request.values, request.statistic, request.n_boot, request.level, request.seed
    )
    percent = round(request.level * 100)
    return IntervalResponse(
        kind="bootstrap_mean" if request.statistic == "mean" else "bootstrap_median",
        estimate=round(found["estimate"], 6),
        low=round(found["low"], 6),
        high=round(found["high"], 6),
        width=round(found["width"], 6),
        level=request.level,
        n=found["n"],
        statement=(
            f"{percent}% bootstrap interval for the {request.statistic}. "
            "It shows how unsure the number is, not whether any cause is real."
        ),
    )


def run_rate(request: RateRequest) -> IntervalResponse:
    found = uncertainty.beta_interval(
        request.successes, request.trials, request.level, seed=request.seed
    )
    percent = round(request.level * 100)
    return IntervalResponse(
        kind="rate",
        estimate=round(found["mean"], 6),
        low=round(found["low"], 6),
        high=round(found["high"], 6),
        width=round(found["width"], 6),
        level=request.level,
        n=request.trials,
        statement=(
            f"{percent}% credible interval for the rate (Beta prior with no opinion). "
            "A small number of trials gives a wide interval."
        ),
    )


# -------------------------------------------------------------------- evidence
def run_belief(request: BeliefUpdateRequest) -> BeliefUpdateResponse:
    items: list[tuple[str, float]] = []
    for item in request.items:
        if item.likelihood_ratio is not None:
            ratio = item.likelihood_ratio
        elif item.sensitivity is not None and item.specificity is not None:
            ratio = evidence.likelihood_ratio(item.sensitivity, item.specificity, item.positive)
        else:
            raise NeuroSymInputError(
                f"{item.name}: give a likelihood_ratio, or both sensitivity and specificity."
            )
        items.append((item.name, ratio))
    found = evidence.update_belief(request.prior, items)
    return BeliefUpdateResponse(
        prior=found["prior"],
        posterior=round(found["posterior"], 4),
        steps=[
            BeliefStepOut(
                evidence=s["evidence"],
                likelihood_ratio=round(s["likelihood_ratio"], 4),
                probability_after=round(s["probability_after"], 4),
            )
            for s in found["steps"]
        ],
        assumptions=found["assumptions"],
        statement=(
            f"Belief moved from {found['prior']} to {round(found['posterior'], 4)}. "
            "This depends on the prior and the likelihood ratios you gave."
        ),
    )


def run_utility(request: UtilityRequest) -> UtilityResponse:
    options = {
        name: [(o.probability, o.utility) for o in outcomes] for name, outcomes in request.options.items()
    }
    found = evidence.expected_utility(options)
    best = found["ranking"][0]
    statement = f"Best option by expected utility: {found['best']} ({best['expected_utility']})."
    if found["tie"]:
        statement += " It is tied with the next option."
    elif found["margin"] is not None:
        statement += f" Lead over the next option: {found['margin']}."
    return UtilityResponse(
        ranking=[RankedOut(name=r["name"], expected_utility=r["expected_utility"]) for r in found["ranking"]],
        best=found["best"],
        margin=found["margin"],
        tie=found["tie"],
        statement=statement,
    )


# ------------------------------------------------------------------- discovery
def run_discover(request: DiscoverRequest) -> DiscoverResponse:
    found = discovery.discover(request.columns, request.alpha, request.max_conditioning)
    edges = [
        DiscoveredEdgeOut(
            a=e.a,
            b=e.b,
            directed=e.directed,
            correlation=round(e.correlation, 4),
            evidence_level="causal_hypothesis" if e.directed else "association_only",
            note=(
                "Direction suggested by a collider pattern; it holds only under the listed assumptions."
                if e.directed
                else "Connected, but the data cannot tell which variable is the cause."
            ),
        )
        for e in found.edges
    ]
    level = "causal_hypothesis" if any(e.directed for e in found.edges) else "association_only"
    confidence = score_confidence(
        level,
        sample_size=found.n_rows,
        assumptions=len(found.assumptions),
        conflicts=1 if found.conflicts else 0,
    )
    return DiscoverResponse(
        variables=list(found.variables),
        edges=edges,
        n_rows=found.n_rows,
        alpha=found.alpha,
        tests_run=found.tests_run,
        limit_reached=found.limit_reached,
        conflicts=found.conflicts,
        assumptions=list(found.assumptions),
        warnings=list(found.warnings),
        confidence=_confidence_out(confidence),
        statement=DISCOVERY_STATEMENT,
    )


# ------------------------------------------------------------------ hypotheses
def _hypothesis_out(data: dict) -> HypothesisOut:
    return HypothesisOut(
        cause=data["cause"],
        effect=data["effect"],
        mechanism=data["mechanism"],
        verdict=data["verdict"],
        correlation=r4(data["correlation"]),
        ci_low=r4(data["ci_low"]),
        ci_high=r4(data["ci_high"]),
        p_value=r4(data["p_value"]),
        adjustment_set=list(data["adjustment_set"]),
        adjusted_correlation=r4(data["adjusted_correlation"]),
        adjusted_p_value=r4(data["adjusted_p_value"]),
        evidence_level=data["evidence_level"],
        confidence=_confidence_out(data["confidence"]),
        notes=list(data["notes"]),
    )


def evaluate_hypotheses(
    items: list[tuple[str, str, str]],
    columns: dict[str, list[float]] | None,
    edges: list[tuple[str, str]],
    alpha: float,
) -> list[HypothesisOut]:
    found = hypotheses.evaluate(items, columns=columns or None, edges=edges or None, alpha=alpha)
    return [_hypothesis_out(f) for f in found]


def run_hypotheses_evaluate(request: HypothesesEvaluateRequest) -> HypothesesEvaluateResponse:
    results = evaluate_hypotheses(
        [(h.cause, h.effect, h.mechanism) for h in request.hypotheses],
        request.columns,
        [(e.cause, e.effect) for e in request.edges],
        request.alpha,
    )
    return HypothesesEvaluateResponse(results=results, statement=HYPOTHESES_STATEMENT)


# ---------------------------------------------------------------------- bridge
def run_rules_confidence(request: RulesConfidenceRequest) -> RulesConfidenceResponse:
    found = bridge.propagate_confidence(
        [(r.name, r.if_all, r.then, r.confidence) for r in request.rules],
        {f.fact: f.confidence for f in request.facts},
    )
    derived = [
        DerivedFactOut(fact=d["fact"], confidence=round(d["confidence"], 4), rules=d["rules"])
        for d in found["derived"]
    ]
    if derived:
        statement = (
            f"{len(derived)} fact(s) follow, with confidence from "
            f"{min(d.confidence for d in derived)} to {max(d.confidence for d in derived)}."
        )
    else:
        statement = "No new facts follow from the given facts."
    return RulesConfidenceResponse(
        given={k: round(v, 4) for k, v in found["given"].items()},
        derived=derived,
        assumptions=found["assumptions"],
        statement=statement,
    )


def run_prob_decide(request: ProbDecideRequest) -> ProbDecideResponse:
    criteria = [decision.Criterion(c.name, c.weight, c.higher_is_better) for c in request.criteria]
    options = {
        option: {
            criterion: [(o.probability, o.value) for o in outcomes] for criterion, outcomes in row.items()
        }
        for option, row in request.options.items()
    }
    found = bridge.decide_with_probabilities(options, criteria, request.draws, request.seed)
    best_share = round(found["win_share"][found["best"]] * 100)
    if found["best_stable"]:
        statement = (
            f"Best by expected value: {found['best']}. It also wins in {best_share}% of "
            f"{found['draws']} simulated outcomes, so the choice is fairly stable."
        )
    else:
        statement = (
            f"Best by expected value: {found['best']}, but it wins only {best_share}% of "
            f"{found['draws']} simulated outcomes. The result is uncertain."
        )
    return ProbDecideResponse(
        ranking=[
            OptionScoreOut(name=r["name"], score=r["score"], breakdown=r["breakdown"])
            for r in found["ranking"]
        ],
        best=found["best"],
        margin=found["margin"],
        tie=found["tie"],
        win_share={k: round(v, 4) for k, v in found["win_share"].items()},
        best_stable=found["best_stable"],
        draws=found["draws"],
        statement=statement,
    )


# ---------------------------------------------------------------------- solver
def summarize(kind: str, result: object) -> str:
    """One plain sentence about a result. Built from the engine output, not by the model."""
    if kind == "causal" and isinstance(result, CausalAnalyzeResponse):
        if not result.effect_possible:
            return "In this graph the treatment has no path to the outcome, so no causal effect is possible."
        if result.adjustment_set:
            return (
                "To estimate the effect without confounding, adjust for: "
                + ", ".join(result.adjustment_set)
                + ". This holds only if the graph is right."
            )
        return "No adjustment is needed in this graph (if the graph is right)."
    if kind == "bayes" and isinstance(result, BayesCompareResponse):
        return result.statement
    if kind == "belief" and isinstance(result, BeliefUpdateResponse):
        return result.statement
    if kind == "utility" and isinstance(result, UtilityResponse):
        return result.statement
    return ""


def status() -> NeuroSymStatus:
    return NeuroSymStatus(
        engines=[
            "causal",
            "bayes",
            "uncertainty",
            "evidence",
            "discovery",
            "hypotheses",
            "bridge",
        ],
        solver_kinds=["causal", "bayes", "belief", "utility"],
        evidence_levels=list(LEVELS),
        limits={
            "max_graph_nodes": causal.MAX_NODES,
            "max_graph_edges": causal.MAX_EDGES,
            "max_bayes_nodes": bayes.MAX_NODES,
            "max_bayes_states": bayes.MAX_STATES,
            "max_discovery_variables": discovery.MAX_VARS,
            "max_discovery_rows": discovery.MAX_ROWS,
            "max_hypotheses": hypotheses.MAX_HYPOTHESES,
            "max_bootstrap_values": uncertainty.MAX_VALUES,
        },
    )