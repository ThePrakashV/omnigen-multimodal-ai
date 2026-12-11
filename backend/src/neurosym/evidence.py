"""Evidence-based decisions: Bayesian belief update and expected utility.

Pure Python. A posterior probability is only as good as the prior and the
likelihood ratios that were fed in. Nothing here makes a claim "proven".
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

from src.neurosym.errors import NeuroSymInputError

MAX_EVIDENCE = 20
MAX_OPTIONS = 20
MAX_OUTCOMES = 10
MAX_NAME = 100
MIN_LR = 0.001
MAX_LR = 1000.0
SUM_TOLERANCE = 1e-6

UPDATE_ASSUMPTIONS = [
    "The evidence items are independent of each other once the hypothesis is given.",
    "The prior and every likelihood ratio are correct; they are inputs, not results.",
]


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise NeuroSymInputError(f"{label} must be a finite number.")
    return float(value)


def _name(text: object, label: str) -> str:
    if not isinstance(text, str):
        raise NeuroSymInputError(f"{label} must be text.")
    value = " ".join(text.split())
    if not value:
        raise NeuroSymInputError(f"{label} must not be empty.")
    if len(value) > MAX_NAME:
        raise NeuroSymInputError(f"{label} is longer than {MAX_NAME} characters.")
    return value


def likelihood_ratio(sensitivity: float, specificity: float, positive: bool = True) -> float:
    """Strength of a test result: LR+ = sens / (1 - spec), LR- = (1 - sens) / spec."""
    sens = _number(sensitivity, "sensitivity")
    spec = _number(specificity, "specificity")
    if not (0 < sens < 1 and 0 < spec < 1):
        raise NeuroSymInputError("sensitivity and specificity must be above 0 and below 1.")
    return sens / (1 - spec) if positive else (1 - sens) / spec


def update_belief(prior: float, items: Iterable[tuple[str, float]]) -> dict:
    """Update P(hypothesis) with likelihood ratios (odds form of Bayes' rule).

    A ratio above 1 supports the hypothesis, below 1 weakens it, 1 changes nothing.
    """
    start = _number(prior, "The prior")
    if not 0 < start < 1:
        raise NeuroSymInputError("The prior must be above 0 and below 1.")
    evidence = list(items)
    if len(evidence) > MAX_EVIDENCE:
        raise NeuroSymInputError(f"At most {MAX_EVIDENCE} evidence items are allowed.")

    odds = start / (1 - start)
    steps: list[dict] = []
    for label, ratio in evidence:
        name = _name(label, "An evidence name")
        lr = _number(ratio, f"{name}: likelihood ratio")
        if not MIN_LR <= lr <= MAX_LR:
            raise NeuroSymInputError(f"{name}: the likelihood ratio must be between {MIN_LR} and {MAX_LR}.")
        odds *= lr
        steps.append({"evidence": name, "likelihood_ratio": lr, "probability_after": odds / (1 + odds)})
    posterior = odds / (1 + odds)
    return {
        "prior": start,
        "posterior": posterior,
        "steps": steps,
        "assumptions": list(UPDATE_ASSUMPTIONS),
    }


def expected_utility(options: Mapping[str, Sequence[tuple[float, float]]]) -> dict:
    """Rank options by expected utility. Each option is a list of (probability, utility)."""
    if not options:
        raise NeuroSymInputError("Give at least one option.")
    if len(options) > MAX_OPTIONS:
        raise NeuroSymInputError(f"At most {MAX_OPTIONS} options are allowed.")

    scored: list[dict] = []
    for raw_name, outcomes in options.items():
        name = _name(raw_name, "An option name")
        rows = list(outcomes)
        if not 1 <= len(rows) <= MAX_OUTCOMES:
            raise NeuroSymInputError(f"{name}: give 1 to {MAX_OUTCOMES} outcomes.")
        total = 0.0
        value = 0.0
        for probability, utility in rows:
            p = _number(probability, f"{name}: probability")
            u = _number(utility, f"{name}: utility")
            if not 0 <= p <= 1:
                raise NeuroSymInputError(f"{name}: a probability must be from 0 to 1.")
            total += p
            value += p * u
        if abs(total - 1.0) > SUM_TOLERANCE:
            raise NeuroSymInputError(f"{name}: the outcome probabilities must add up to 1.")
        scored.append({"name": name, "expected_utility": value})

    scored.sort(key=lambda item: (-item["expected_utility"], item["name"]))
    margin = None
    tie = False
    if len(scored) > 1:
        gap = scored[0]["expected_utility"] - scored[1]["expected_utility"]
        margin = round(gap, 4)
        tie = gap < 1e-9
    ranking = [{"name": s["name"], "expected_utility": round(s["expected_utility"], 4)} for s in scored]
    return {"ranking": ranking, "best": ranking[0]["name"], "margin": margin, "tie": tie}