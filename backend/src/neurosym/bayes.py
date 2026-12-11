"""Small Bayesian network with exact inference by enumeration.

Pure Python. No model, no network, no eval. Two kinds of question:
- observe: "P(target | we SEE these values)"  (association)
- do:      "P(target | we SET these values)"  (intervention, graph surgery)
`observe_vs_do` shows both side by side: the gap between them is the
difference between correlation and causation for that network.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product

from src.neurosym.errors import NeuroSymInputError

MAX_NODES = 20
MAX_STATES = 5
MAX_PARENTS = 5
MAX_NAME = 60
MAX_FREE_COMBINATIONS = 100_000
SUM_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Node:
    name: str
    states: tuple[str, ...]
    parents: tuple[str, ...]
    cpt: dict[tuple[str, ...], tuple[float, ...]]  # parent states -> P(state)


@dataclass(frozen=True)
class BayesNet:
    nodes: dict[str, Node]
    order: tuple[str, ...]  # parents always come before children


def _clean(text: object, label: str) -> str:
    if not isinstance(text, str):
        raise NeuroSymInputError(f"{label} must be text.")
    value = " ".join(text.split())
    if not value:
        raise NeuroSymInputError(f"{label} must not be empty.")
    if len(value) > MAX_NAME:
        raise NeuroSymInputError(f"{label} is longer than {MAX_NAME} characters.")
    return value


def make_node(
    name: str,
    states: Sequence[str],
    parents: Sequence[str],
    cpt: Mapping[tuple[str, ...], Sequence[float]],
) -> Node:
    """Validate one node. Root nodes use the key () in `cpt`."""
    clean_name = _clean(name, "A variable name")
    clean_states = tuple(_clean(s, "A state") for s in states)
    if not 2 <= len(clean_states) <= MAX_STATES:
        raise NeuroSymInputError(f"{clean_name}: needs 2 to {MAX_STATES} states.")
    if len(set(clean_states)) != len(clean_states):
        raise NeuroSymInputError(f"{clean_name}: states must be different from each other.")
    clean_parents = tuple(_clean(p, "A parent name") for p in parents)
    if len(set(clean_parents)) != len(clean_parents):
        raise NeuroSymInputError(f"{clean_name}: a parent is listed twice.")
    if len(clean_parents) > MAX_PARENTS:
        raise NeuroSymInputError(f"{clean_name}: at most {MAX_PARENTS} parents are allowed.")
    if clean_name in clean_parents:
        raise NeuroSymInputError(f"{clean_name}: a variable cannot be its own parent.")

    rows: dict[tuple[str, ...], tuple[float, ...]] = {}
    for key, row in cpt.items():
        key_t = tuple(_clean(k, "A parent state") for k in key)
        if len(key_t) != len(clean_parents):
            raise NeuroSymInputError(f"{clean_name}: a probability row has the wrong number of parent states.")
        values = tuple(row)
        if len(values) != len(clean_states):
            raise NeuroSymInputError(f"{clean_name}: a probability row needs {len(clean_states)} numbers.")
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise NeuroSymInputError(f"{clean_name}: probabilities must be numbers from 0 to 1.")
        if abs(sum(values) - 1.0) > SUM_TOLERANCE:
            raise NeuroSymInputError(f"{clean_name}: every probability row must add up to 1.")
        rows[key_t] = tuple(float(v) for v in values)
    return Node(clean_name, clean_states, clean_parents, rows)


def _topological(nodes: dict[str, Node]) -> tuple[str, ...]:
    remaining = {name: set(node.parents) for name, node in nodes.items()}
    order: list[str] = []
    while remaining:
        ready = sorted(n for n, deps in remaining.items() if not deps)
        if not ready:
            raise NeuroSymInputError("The parents form a cycle: " + ", ".join(sorted(remaining)))
        for name in ready:
            order.append(name)
            del remaining[name]
        for deps in remaining.values():
            deps.difference_update(ready)
    return tuple(order)


def make_network(nodes: Iterable[Node]) -> BayesNet:
    """Validate a whole network: parents exist, no cycle, every probability row present."""
    by_name: dict[str, Node] = {}
    for node in nodes:
        if node.name in by_name:
            raise NeuroSymInputError(f"Variable name used twice: {node.name}")
        by_name[node.name] = node
    if not by_name:
        raise NeuroSymInputError("The network needs at least one variable.")
    if len(by_name) > MAX_NODES:
        raise NeuroSymInputError(f"At most {MAX_NODES} variables are allowed.")
    for node in by_name.values():
        for parent in node.parents:
            if parent not in by_name:
                raise NeuroSymInputError(f"{node.name}: unknown parent {parent}")
        expected = set(product(*(by_name[p].states for p in node.parents)))
        if set(node.cpt) != expected:
            raise NeuroSymInputError(
                f"{node.name}: the probability table must have exactly one row for every "
                f"combination of parent states ({len(expected)} rows)."
            )
    return BayesNet(by_name, _topological(by_name))


def _check_assignment(net: BayesNet, values: Mapping[str, str], label: str) -> dict[str, str]:
    clean: dict[str, str] = {}
    for name, state in values.items():
        if name not in net.nodes:
            raise NeuroSymInputError(f"{label}: unknown variable {name}")
        if state not in net.nodes[name].states:
            raise NeuroSymInputError(f"{label}: {name} has no state {state}")
        clean[name] = state
    return clean


def _factor(node: Node, value: str, assign: dict[str, str], do: Mapping[str, str]) -> float:
    if node.name in do:
        return 1.0  # the value was set from outside; it needs no explanation
    row = node.cpt[tuple(assign[p] for p in node.parents)]
    return row[node.states.index(value)]


def _sum_out(
    net: BayesNet,
    order: list[str],
    index: int,
    assign: dict[str, str],
    fixed: Mapping[str, str],
    do: Mapping[str, str],
) -> float:
    if index == len(order):
        return 1.0
    node = net.nodes[order[index]]
    if node.name in fixed:
        assign[node.name] = fixed[node.name]
        weight = _factor(node, fixed[node.name], assign, do)
        if weight == 0.0:
            return 0.0
        return weight * _sum_out(net, order, index + 1, assign, fixed, do)
    total = 0.0
    for state in node.states:
        assign[node.name] = state
        weight = _factor(node, state, assign, do)
        if weight == 0.0:
            continue
        total += weight * _sum_out(net, order, index + 1, assign, fixed, do)
    return total


def query(
    net: BayesNet,
    target: str,
    evidence: Mapping[str, str] | None = None,
    do: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Distribution of `target` given what we SEE (`evidence`) and what we SET (`do`)."""
    if target not in net.nodes:
        raise NeuroSymInputError(f"Unknown variable: {target}")
    seen = _check_assignment(net, evidence or {}, "evidence")
    set_values = _check_assignment(net, do or {}, "do")
    if target in seen or target in set_values:
        raise NeuroSymInputError("The target must not also be in evidence or do.")
    clash = sorted(set(seen) & set(set_values))
    if clash:
        raise NeuroSymInputError("A variable cannot be both seen and set: " + ", ".join(clash))

    def effective_parents(name: str) -> tuple[str, ...]:
        return () if name in set_values else net.nodes[name].parents

    relevant: set[str] = set()
    stack = [target, *seen]
    while stack:
        current = stack.pop()
        if current in relevant:
            continue
        relevant.add(current)
        stack.extend(effective_parents(current))
    order = [n for n in net.order if n in relevant]

    fixed_base = {**seen, **set_values}
    combinations_count = 1
    for name in order:
        if name not in fixed_base:
            combinations_count *= len(net.nodes[name].states)
    if combinations_count > MAX_FREE_COMBINATIONS:
        raise NeuroSymInputError("This question is too big for exact inference. Use fewer or smaller variables.")

    raw: dict[str, float] = {}
    for state in net.nodes[target].states:
        raw[state] = _sum_out(net, order, 0, {}, {**fixed_base, target: state}, set_values)
    total = sum(raw.values())
    if total <= 0.0:
        raise NeuroSymInputError("The evidence is impossible in this network (probability 0).")
    return {state: value / total for state, value in raw.items()}


def observe_vs_do(
    net: BayesNet,
    target: str,
    treatment: str,
    state: str,
    evidence: Mapping[str, str] | None = None,
) -> dict:
    """Compare 'we SEE treatment=state' with 'we SET treatment=state'.

    A large gap means the association is not the causal effect (confounding).
    """
    observed = query(net, target, {**(evidence or {}), treatment: state})
    intervened = query(net, target, evidence, do={treatment: state})
    gap = max(abs(observed[s] - intervened[s]) for s in observed)
    return {
        "target": target,
        "treatment": treatment,
        "state": state,
        "observe": observed,
        "do": intervened,
        "gap": gap,
    }