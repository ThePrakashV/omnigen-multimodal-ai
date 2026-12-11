"""Decision engine: weighted scoring of options. Pure Python, no model.

Each criterion is scaled to 0..1 across the options (best option = 1), then
multiplied by its share of the total weight. The score is 0..100 and the
breakdown shows how much each criterion added.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from src.reasoning.errors import ReasoningInputError

MAX_OPTIONS = 20
MAX_CRITERIA = 10
MAX_NAME = 100


@dataclass(frozen=True)
class Criterion:
    name: str
    weight: float
    higher_is_better: bool = True


@dataclass(frozen=True)
class OptionScore:
    name: str
    score: float
    breakdown: dict[str, float]


@dataclass(frozen=True)
class DecisionResult:
    ranking: tuple[OptionScore, ...]
    best: str
    margin: float | None  # best score minus second score; None with one option
    tie: bool


def _name(text: object, label: str) -> str:
    if not isinstance(text, str):
        raise ReasoningInputError(f"{label} must be text.")
    value = " ".join(text.split())
    if not value or len(value) > MAX_NAME:
        raise ReasoningInputError(f"{label} must be 1 to {MAX_NAME} characters.")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ReasoningInputError(f"{label} must be a finite number.")
    return float(value)


def decide(
    options: Mapping[str, Mapping[str, float]],
    criteria: Iterable[Criterion],
) -> DecisionResult:
    crit_list = list(criteria)
    if not crit_list:
        raise ReasoningInputError("At least one criterion is needed.")
    if len(crit_list) > MAX_CRITERIA:
        raise ReasoningInputError(f"At most {MAX_CRITERIA} criteria are allowed.")
    if not options:
        raise ReasoningInputError("At least one option is needed.")
    if len(options) > MAX_OPTIONS:
        raise ReasoningInputError(f"At most {MAX_OPTIONS} options are allowed.")

    names = [_name(c.name, "A criterion name") for c in crit_list]
    if len(set(names)) != len(names):
        raise ReasoningInputError("Criterion names must be unique.")
    weights = [_number(c.weight, f"The weight of '{c.name}'") for c in crit_list]
    if any(w <= 0 for w in weights):
        raise ReasoningInputError("Every weight must be above 0.")
    total_weight = sum(weights)

    values: dict[str, dict[str, float]] = {}
    for option, scores in options.items():
        option_name = _name(option, "An option name")
        row: dict[str, float] = {}
        for crit_name in names:
            if crit_name not in scores:
                raise ReasoningInputError(f"Option '{option_name}' has no value for '{crit_name}'.")
            row[crit_name] = _number(scores[crit_name], f"'{option_name}' / '{crit_name}'")
        values[option_name] = row

    scaled: dict[str, dict[str, float]] = {o: {} for o in values}
    for crit, crit_name in zip(crit_list, names):
        column = [values[o][crit_name] for o in values]
        low, high = min(column), max(column)
        for option in values:
            if high == low:
                scaled[option][crit_name] = 1.0  # all equal: this criterion cannot separate them
            elif crit.higher_is_better:
                scaled[option][crit_name] = (values[option][crit_name] - low) / (high - low)
            else:
                scaled[option][crit_name] = (high - values[option][crit_name]) / (high - low)

    scored: list[OptionScore] = []
    for option in values:
        breakdown = {
            n: round(100.0 * (w / total_weight) * scaled[option][n], 2)
            for n, w in zip(names, weights)
        }
        scored.append(OptionScore(option, round(sum(breakdown.values()), 2), breakdown))
    ranking = tuple(sorted(scored, key=lambda s: -s.score))  # stable: ties keep input order
    margin = round(ranking[0].score - ranking[1].score, 2) if len(ranking) > 1 else None
    return DecisionResult(ranking, ranking[0].name, margin, margin == 0)