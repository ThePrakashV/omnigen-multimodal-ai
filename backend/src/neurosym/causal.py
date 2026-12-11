"""Causal graph tools: cycle check, d-separation, confounders, backdoor adjustment.

Pure Python. No model, no network, no eval. A graph is a set of arrows
(cause, effect). Everything here answers "what does THIS graph imply?". The
graph itself is an assumption (from knowledge or experiments); nothing in this
file can prove that an arrow is real.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations

from src.neurosym.errors import NeuroSymInputError

MAX_NODES = 30
MAX_EDGES = 100
MAX_NAME = 60

BACKDOOR_ASSUMPTIONS = [
    "The graph contains every common cause of the treatment and the outcome (no hidden confounders).",
    "The arrows are correct: they come from knowledge or experiments, not from this calculation.",
    "The variables are measured without large error.",
]


@dataclass(frozen=True)
class CausalGraph:
    nodes: frozenset[str]
    edges: frozenset[tuple[str, str]]  # (cause, effect)


def _clean(text: object, label: str) -> str:
    if not isinstance(text, str):
        raise NeuroSymInputError(f"{label} must be text.")
    value = " ".join(text.split())
    if not value:
        raise NeuroSymInputError(f"{label} must not be empty.")
    if len(value) > MAX_NAME:
        raise NeuroSymInputError(f"{label} is longer than {MAX_NAME} characters.")
    return value


def _stuck_nodes(nodes: Iterable[str], edges: Iterable[tuple[str, str]]) -> list[str]:
    """Kahn's peeling: nodes that cannot be peeled are on, or after, a cycle."""
    node_list = list(nodes)
    edge_list = list(edges)
    indegree = {n: 0 for n in node_list}
    kids: dict[str, list[str]] = {n: [] for n in node_list}
    for a, b in edge_list:
        indegree[b] += 1
        kids[a].append(b)
    queue = [n for n, d in indegree.items() if d == 0]
    while queue:
        current = queue.pop()
        for child in kids[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    return sorted(n for n, d in indegree.items() if d > 0)


def make_graph(edges: Iterable[tuple[str, str]], nodes: Iterable[str] = ()) -> CausalGraph:
    """Build a validated graph. Extra `nodes` may be isolated variables."""
    clean_edges: set[tuple[str, str]] = set()
    names: set[str] = set()
    for pair in edges:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise NeuroSymInputError("Every edge must be a (cause, effect) pair.")
        cause = _clean(pair[0], "A cause")
        effect = _clean(pair[1], "An effect")
        if cause == effect:
            raise NeuroSymInputError(f"A variable cannot cause itself: {cause}")
        clean_edges.add((cause, effect))
        names.update((cause, effect))
    for extra in nodes:
        names.add(_clean(extra, "A variable"))
    if not names:
        raise NeuroSymInputError("The graph needs at least one variable.")
    if len(names) > MAX_NODES:
        raise NeuroSymInputError(f"At most {MAX_NODES} variables are allowed.")
    if len(clean_edges) > MAX_EDGES:
        raise NeuroSymInputError(f"At most {MAX_EDGES} arrows are allowed.")
    stuck = _stuck_nodes(names, clean_edges)
    if stuck:
        raise NeuroSymInputError("The arrows form a cycle (a causal loop) around: " + ", ".join(stuck))
    return CausalGraph(frozenset(names), frozenset(clean_edges))


def _need(graph: CausalGraph, node: str) -> None:
    if node not in graph.nodes:
        raise NeuroSymInputError(f"Unknown variable: {node}")


def parents(graph: CausalGraph, node: str) -> list[str]:
    _need(graph, node)
    return sorted(a for a, b in graph.edges if b == node)


def children(graph: CausalGraph, node: str) -> list[str]:
    _need(graph, node)
    return sorted(b for a, b in graph.edges if a == node)


def _reach(graph: CausalGraph, start: str, forward: bool) -> set[str]:
    _need(graph, start)
    seen: set[str] = set()
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for a, b in graph.edges:
            source, target = (a, b) if forward else (b, a)
            if source == current and target not in seen:
                seen.add(target)
                queue.append(target)
    return seen


def ancestors(graph: CausalGraph, node: str) -> set[str]:
    """All variables with a directed path INTO `node` (not including itself)."""
    return _reach(graph, node, forward=False)


def descendants(graph: CausalGraph, node: str) -> set[str]:
    """All variables reachable from `node` by arrows (not including itself)."""
    return _reach(graph, node, forward=True)


def intervene(graph: CausalGraph, treatment: str) -> CausalGraph:
    """do(treatment): cut every arrow INTO the treatment (graph surgery)."""
    _need(graph, treatment)
    kept = frozenset(e for e in graph.edges if e[1] != treatment)
    return CausalGraph(graph.nodes, kept)


def d_separated(graph: CausalGraph, x: str, y: str, given: Iterable[str] = ()) -> bool:
    """True when x and y are d-separated by `given` (no open path between them).

    Method: keep only ancestors of {x, y, given}, marry the parents of every
    node, drop the direction, remove `given`, and test if x still reaches y.
    """
    given_set = set(given)
    for node in (x, y, *given_set):
        _need(graph, node)
    if x == y:
        raise NeuroSymInputError("x and y must be different variables.")
    if x in given_set or y in given_set:
        raise NeuroSymInputError("x and y must not be in the given set.")

    keep = {x, y} | given_set
    for node in list(keep):
        keep |= ancestors(graph, node)
    kept_edges = [(a, b) for a, b in graph.edges if a in keep and b in keep]

    neighbours: dict[str, set[str]] = {n: set() for n in keep}
    for a, b in kept_edges:
        neighbours[a].add(b)
        neighbours[b].add(a)
    for node in keep:
        node_parents = [a for a, b in kept_edges if b == node]
        for p, q in combinations(node_parents, 2):
            neighbours[p].add(q)
            neighbours[q].add(p)

    seen = {x}
    queue = deque([x])
    while queue:
        current = queue.popleft()
        for other in neighbours[current]:
            if other in given_set or other in seen:
                continue
            if other == y:
                return False
            seen.add(other)
            queue.append(other)
    return True


def confounders(graph: CausalGraph, treatment: str, outcome: str) -> list[str]:
    """Common causes: variables that are ancestors of BOTH treatment and outcome."""
    return sorted(ancestors(graph, treatment) & ancestors(graph, outcome))


def mediators(graph: CausalGraph, treatment: str, outcome: str) -> list[str]:
    """Variables on a directed path treatment -> ... -> outcome."""
    return sorted(descendants(graph, treatment) & ancestors(graph, outcome))


def _is_valid_backdoor_set(graph: CausalGraph, treatment: str, outcome: str, given: set[str]) -> bool:
    if treatment in given or outcome in given:
        return False
    if given & descendants(graph, treatment):
        return False
    cut = CausalGraph(graph.nodes, frozenset(e for e in graph.edges if e[0] != treatment))
    return d_separated(cut, treatment, outcome, given)


def backdoor_adjustment(graph: CausalGraph, treatment: str, outcome: str) -> dict:
    """Find a small set of variables to adjust for, so the association between
    treatment and outcome is not distorted by confounders (backdoor criterion).

    The result is conditional on the assumptions listed in the answer.
    """
    _need(graph, treatment)
    _need(graph, outcome)
    if treatment == outcome:
        raise NeuroSymInputError("Treatment and outcome must be different variables.")

    found_confounders = confounders(graph, treatment, outcome)
    found_mediators = mediators(graph, treatment, outcome)
    notes: list[str] = []

    if outcome not in descendants(graph, treatment):
        notes.append(
            "In this graph the treatment has no directed path to the outcome, "
            "so no causal effect is possible; any association would come from other paths."
        )
        return {
            "treatment": treatment,
            "outcome": outcome,
            "effect_possible": False,
            "adjustment_set": [],
            "valid": True,
            "confounders": found_confounders,
            "mediators": [],
            "assumptions": list(BACKDOOR_ASSUMPTIONS),
            "notes": notes,
        }

    chosen = set(parents(graph, treatment))
    for node in sorted(chosen):
        trial = chosen - {node}
        if _is_valid_backdoor_set(graph, treatment, outcome, trial):
            chosen = trial
    valid = _is_valid_backdoor_set(graph, treatment, outcome, chosen)

    if not chosen:
        notes.append("No adjustment is needed in this graph.")
    if found_mediators:
        notes.append(
            "Do not adjust for mediators (" + ", ".join(found_mediators) + "): they carry part of the effect."
        )
    if not valid:
        notes.append("No valid adjustment set was found; the effect is not identified from this graph.")

    return {
        "treatment": treatment,
        "outcome": outcome,
        "effect_possible": True,
        "adjustment_set": sorted(chosen),
        "valid": valid,
        "confounders": found_confounders,
        "mediators": found_mediators,
        "assumptions": list(BACKDOOR_ASSUMPTIONS),
        "notes": notes,
    }