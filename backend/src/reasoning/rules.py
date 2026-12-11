"""Rule-based expert system: facts, IF-THEN rules, forward chaining, explanation.

Pure Python. No model, no network, no eval. Facts are short strings such as
"has_fever". A rule fires when all its conditions are known facts.
Limits: rules are monotonic (no NOT conditions), so the result does not depend
on rule order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from src.reasoning.errors import ReasoningInputError

MAX_FACTS = 500
MAX_RULES = 200
MAX_TEXT = 200
DEFAULT_MAX_ROUNDS = 100


@dataclass(frozen=True)
class Rule:
    name: str
    if_all: tuple[str, ...]
    then: str


@dataclass(frozen=True)
class Step:
    """One rule firing: `rule` produced `derived` because of `because`."""

    rule: str
    derived: str
    because: tuple[str, ...]


@dataclass(frozen=True)
class InferenceResult:
    facts: frozenset[str]
    derived: tuple[str, ...]
    steps: tuple[Step, ...]
    rounds: int


def _clean(text: object, label: str) -> str:
    if not isinstance(text, str):
        raise ReasoningInputError(f"{label} must be text.")
    value = " ".join(text.split())
    if not value:
        raise ReasoningInputError(f"{label} must not be empty.")
    if len(value) > MAX_TEXT:
        raise ReasoningInputError(f"{label} is longer than {MAX_TEXT} characters.")
    return value


def make_rule(name: str, if_all: Iterable[str], then: str) -> Rule:
    conditions = tuple(_clean(c, "A condition") for c in if_all)
    if not conditions:
        raise ReasoningInputError("A rule needs at least one condition.")
    return Rule(_clean(name, "A rule name"), conditions, _clean(then, "A rule result"))


def validate_rules(rules: Iterable[Rule]) -> list[Rule]:
    items = list(rules)
    if len(items) > MAX_RULES:
        raise ReasoningInputError(f"At most {MAX_RULES} rules are allowed.")
    seen: set[str] = set()
    for rule in items:
        if rule.name in seen:
            raise ReasoningInputError(f"Rule name used twice: {rule.name}")
        seen.add(rule.name)
    return items


def infer(
    rules: Iterable[Rule],
    facts: Iterable[str],
    max_rounds: int = DEFAULT_MAX_ROUNDS,
) -> InferenceResult:
    """Forward chaining: keep firing rules until no new fact appears."""
    rule_list = validate_rules(rules)
    known = {_clean(f, "A fact") for f in facts}
    if len(known) > MAX_FACTS:
        raise ReasoningInputError(f"At most {MAX_FACTS} facts are allowed.")

    derived: list[str] = []
    steps: list[Step] = []
    rounds = 0
    changed = True
    while changed and rounds < max_rounds:
        changed = False
        rounds += 1
        for rule in rule_list:
            if rule.then in known:
                continue
            if all(c in known for c in rule.if_all):
                known.add(rule.then)
                derived.append(rule.then)
                steps.append(Step(rule.name, rule.then, rule.if_all))
                changed = True
                if len(known) > MAX_FACTS:
                    raise ReasoningInputError(f"More than {MAX_FACTS} facts were produced.")
    return InferenceResult(frozenset(known), tuple(derived), tuple(steps), rounds)


def explain(result: InferenceResult, fact: str) -> list[Step]:
    """Return the chain of rule firings that proves `fact`, in the order they fired.

    A fact the user gave (not derived) needs no proof: the list is empty.
    An unknown fact also gives an empty list; check `fact in result.facts` first.
    """
    by_fact = {s.derived: s for s in result.steps}
    needed: set[str] = set()
    stack = [fact]
    while stack:
        current = stack.pop()
        step = by_fact.get(current)
        if step is None or current in needed:
            continue
        needed.add(current)
        stack.extend(step.because)
    return [s for s in result.steps if s.derived in needed]