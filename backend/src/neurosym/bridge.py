"""Bridge between Phase 21 (probability) and Phase 20 (symbolic reasoning engines).

1. `propagate_confidence`: Phase 20 `rules.infer` decides WHICH facts follow;
   this module adds HOW SURE we are about each one (rules and facts carry a
   confidence between 0 and 1).
2. `decide_with_probabilities`: outcomes with probabilities are turned into
   expected values, then the Phase 20 `decision.decide` ranks the options. A
   Monte Carlo run shows how often each option really wins.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from src.neurosym.errors import NeuroSymInputError
from src.reasoning import decision, rules
from src.reasoning.errors import ReasoningInputError

MAX_NAME = 200
MIN_DRAWS = 100
MAX_DRAWS = 1000
MAX_OUTCOMES = 10
SUM_TOLERANCE = 1e-6

CONFIDENCE_ASSUMPTIONS = [
    "Facts and rules are treated as independent: confidences are multiplied along a rule.",
    "When several rules support one fact, their confidences are combined with noisy-OR.",
    "A confidence is a rule of thumb about the inputs, not a measured probability of truth.",
]


def _confidence(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise NeuroSymInputError(f"{label} must be a number.")
    if not 0 < value <= 1:
        raise NeuroSymInputError(f"{label} must be above 0 and at most 1.")
    return float(value)


def propagate_confidence(
    rule_specs: Sequence[tuple[str, Sequence[str], str, float]],
    fact_confidence: Mapping[str, float],
) -> dict:
    """rule_specs: (name, if_all, then, confidence). fact_confidence: fact -> confidence."""
    try:
        rule_list = [rules.make_rule(name, if_all, then) for name, if_all, then, _ in rule_specs]
        rule_conf = {
            rule.name: _confidence(spec[3], f"The confidence of rule '{rule.name}'")
            for rule, spec in zip(rule_list, rule_specs)
        }
        given: dict[str, float] = {}
        for raw_fact, value in fact_confidence.items():
            fact = " ".join(str(raw_fact).split())
            given[fact] = _confidence(value, f"The confidence of fact '{fact}'")
        result = rules.infer(rule_list, list(given))
    except ReasoningInputError as exc:
        raise NeuroSymInputError(str(exc)) from exc

    known: dict[str, float] = dict(given)
    derived: list[dict] = []
    for fact in result.derived:
        supporting: list[tuple[str, float]] = []
        for rule in rule_list:
            if rule.then != fact or not all(c in known for c in rule.if_all):
                continue
            strength = rule_conf[rule.name]
            for condition in rule.if_all:
                strength *= known[condition]
            supporting.append((rule.name, strength))
        miss = 1.0
        for _, strength in supporting:
            miss *= 1.0 - strength
        known[fact] = 1.0 - miss
        derived.append(
            {
                "fact": fact,
                "confidence": known[fact],
                "rules": [name for name, _ in supporting],
            }
        )
    return {"given": given, "derived": derived, "assumptions": list(CONFIDENCE_ASSUMPTIONS)}


def _expected(outcomes: Sequence[tuple[float, float]], label: str) -> tuple[list[float], list[float], float]:
    if not 1 <= len(outcomes) <= MAX_OUTCOMES:
        raise NeuroSymInputError(f"{label}: give 1 to {MAX_OUTCOMES} outcomes.")
    probabilities: list[float] = []
    values: list[float] = []
    for probability, value in outcomes:
        for number, kind in ((probability, "probability"), (value, "value")):
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
                raise NeuroSymInputError(f"{label}: every {kind} must be a finite number.")
        if not 0 <= probability <= 1:
            raise NeuroSymInputError(f"{label}: a probability must be from 0 to 1.")
        probabilities.append(float(probability))
        values.append(float(value))
    if abs(sum(probabilities) - 1.0) > SUM_TOLERANCE:
        raise NeuroSymInputError(f"{label}: the probabilities must add up to 1.")
    return probabilities, values, sum(p * v for p, v in zip(probabilities, values))


def decide_with_probabilities(
    options: Mapping[str, Mapping[str, Sequence[tuple[float, float]]]],
    criteria: Sequence[decision.Criterion],
    draws: int = 300,
    seed: int = 0,
) -> dict:
    """options: option -> criterion -> list of (probability, value)."""
    if isinstance(draws, bool) or not isinstance(draws, int) or not MIN_DRAWS <= draws <= MAX_DRAWS:
        raise NeuroSymInputError(f"draws must be a whole number from {MIN_DRAWS} to {MAX_DRAWS}.")
    criterion_list = list(criteria)
    names = [c.name for c in criterion_list]

    expected_options: dict[str, dict[str, float]] = {}
    tables: dict[str, dict[str, tuple[list[float], list[float]]]] = {}
    for option, row in options.items():
        expected_options[option] = {}
        tables[option] = {}
        for criterion in names:
            if criterion not in row:
                raise NeuroSymInputError(f"Option '{option}' has no outcomes for '{criterion}'.")
            probabilities, values, mean = _expected(row[criterion], f"'{option}' / '{criterion}'")
            expected_options[option][criterion] = mean
            tables[option][criterion] = (probabilities, values)

    try:
        expected = decision.decide(expected_options, criterion_list)
    except ReasoningInputError as exc:
        raise NeuroSymInputError(str(exc)) from exc

    rng = np.random.default_rng(seed)
    picks: dict[str, dict[str, np.ndarray]] = {}
    for option, row in tables.items():
        picks[option] = {}
        for criterion, (probabilities, values) in row.items():
            chosen = rng.choice(len(values), size=draws, p=probabilities)
            picks[option][criterion] = np.asarray(values)[chosen]

    wins = {option: 0 for option in options}
    for d in range(draws):
        sample = {
            option: {criterion: float(picks[option][criterion][d]) for criterion in names}
            for option in options
        }
        try:
            winner = decision.decide(sample, criterion_list).best
        except ReasoningInputError as exc:
            raise NeuroSymInputError(str(exc)) from exc
        wins[winner] += 1
    win_share = {option: count / draws for option, count in wins.items()}

    return {
        "ranking": [
            {"name": r.name, "score": r.score, "breakdown": dict(r.breakdown)} for r in expected.ranking
        ],
        "best": expected.best,
        "margin": expected.margin,
        "tie": expected.tie,
        "win_share": win_share,
        "best_stable": win_share[expected.best] >= 0.8,
        "draws": draws,
    }