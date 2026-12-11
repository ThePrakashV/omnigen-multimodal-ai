"""Causal discovery: find CANDIDATE relationships in numeric data (PC-style, numpy only).

What it does
1. Start with every pair of variables connected.
2. Remove a connection when the pair is independent given some other variables
   (partial correlation + Fisher-z test).
3. Orient arrows only where the pattern forces it (colliders A -> C <- B, and two
   simple propagation rules). Everything else stays an undirected line.

What it can NOT do: prove causation. The result is a set of candidates that
rests on the assumptions listed in the answer. An undirected line means the
data cannot tell which variable is the cause.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from src.neurosym.errors import NeuroSymInputError

MIN_ROWS = 30
MAX_ROWS = 10000
MIN_VARS = 2
MAX_VARS = 20
MAX_NAME = 60
MAX_CONDITIONING = 3
MAX_TESTS = 50000
DEFAULT_ALPHA = 0.01

DISCOVERY_ASSUMPTIONS = [
    "No hidden common causes of the measured variables (causal sufficiency).",
    "Relationships are roughly linear and the data roughly Gaussian (a correlation-based test is used).",
    "Faithfulness: independences in the data come from the graph, not from effects that cancel out.",
    "Rows are independent samples from one stable process (no time trend, no selection of rows).",
]


@dataclass(frozen=True)
class DiscoveredEdge:
    """a -> b when `directed`, otherwise a line a - b (direction not identified)."""

    a: str
    b: str
    directed: bool
    correlation: float


@dataclass(frozen=True)
class DiscoveryResult:
    variables: tuple[str, ...]
    edges: tuple[DiscoveredEdge, ...]
    n_rows: int
    alpha: float
    tests_run: int
    limit_reached: bool
    conflicts: int
    assumptions: tuple[str, ...]
    warnings: tuple[str, ...]


def _clean_name(text: object) -> str:
    if not isinstance(text, str):
        raise NeuroSymInputError("A column name must be text.")
    value = " ".join(text.split())
    if not value:
        raise NeuroSymInputError("A column name must not be empty.")
    if len(value) > MAX_NAME:
        raise NeuroSymInputError(f"A column name is longer than {MAX_NAME} characters.")
    return value


def to_matrix(columns: Mapping[str, Sequence[float]]) -> tuple[list[str], np.ndarray]:
    """Validate named columns and return (names, array of shape rows x variables)."""
    if not isinstance(columns, Mapping):
        raise NeuroSymInputError("Data must be a mapping of column name -> list of numbers.")
    if not MIN_VARS <= len(columns) <= MAX_VARS:
        raise NeuroSymInputError(f"Give {MIN_VARS} to {MAX_VARS} columns.")
    names: list[str] = []
    series: list[list[float]] = []
    for raw_name, values in columns.items():
        name = _clean_name(raw_name)
        if name in names:
            raise NeuroSymInputError(f"Column name used twice: {name}")
        items = list(values)
        for value in items:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise NeuroSymInputError(f"Column '{name}' must contain only finite numbers.")
        names.append(name)
        series.append([float(v) for v in items])
    rows = len(series[0])
    if any(len(s) != rows for s in series):
        raise NeuroSymInputError("All columns must have the same number of rows.")
    if not MIN_ROWS <= rows <= MAX_ROWS:
        raise NeuroSymInputError(f"Give {MIN_ROWS} to {MAX_ROWS} rows.")
    matrix = np.column_stack(series)
    for index, name in enumerate(names):
        if float(np.std(matrix[:, index])) == 0.0:
            raise NeuroSymInputError(f"Column '{name}' never changes, so nothing can be learned from it.")
    return names, matrix


def fisher_z_p_value(r: float, n: int, conditioning_size: int) -> float:
    """Two-sided p-value for 'partial correlation is zero' (Fisher z test)."""
    dof = n - conditioning_size - 3
    if dof < 1:
        return 0.0  # too little data to call it independent: keep the edge
    clipped = max(-0.9999999, min(0.9999999, r))
    stat = math.sqrt(dof) * abs(math.atanh(clipped))
    return math.erfc(stat / math.sqrt(2))


def partial_correlation(corr: np.ndarray, i: int, j: int, given: Sequence[int]) -> float:
    """Correlation of i and j after removing the effect of `given` (from a correlation matrix)."""
    if not given:
        return float(corr[i, j])
    idx = [i, j, *given]
    sub = corr[np.ix_(idx, idx)]
    try:
        precision = np.linalg.inv(sub)
    except np.linalg.LinAlgError:
        precision = np.linalg.pinv(sub)
    denom = math.sqrt(abs(precision[0, 0] * precision[1, 1]))
    if not math.isfinite(denom) or denom == 0.0:
        return 1.0  # singular: keep the edge rather than delete it by accident
    return float(-precision[0, 1] / denom)


def _skeleton(corr: np.ndarray, n: int, alpha: float, max_conditioning: int):
    p = corr.shape[0]
    adjacent: dict[int, set[int]] = {i: set(range(p)) - {i} for i in range(p)}
    sepsets: dict[tuple[int, int], set[int]] = {}
    tests = 0
    limit_reached = False
    level = 0
    while level <= max_conditioning and not limit_reached:
        snapshot = {i: set(adjacent[i]) for i in adjacent}
        any_candidate = False
        for i in range(p):
            for j in range(i + 1, p):
                if j not in adjacent[i]:
                    continue
                options_i = sorted(snapshot[i] - {j})
                options_j = sorted(snapshot[j] - {i})
                if len(options_i) >= level or len(options_j) >= level:
                    any_candidate = True
                tried: set[tuple[int, ...]] = set()
                removed = False
                for pool in (options_i, options_j):
                    for subset in combinations(pool, level):
                        if subset in tried:
                            continue
                        tried.add(subset)
                        tests += 1
                        if tests > MAX_TESTS:
                            limit_reached = True
                            break
                        r = partial_correlation(corr, i, j, subset)
                        if fisher_z_p_value(r, n, level) > alpha:
                            adjacent[i].discard(j)
                            adjacent[j].discard(i)
                            sepsets[(i, j)] = set(subset)
                            removed = True
                            break
                    if removed or limit_reached:
                        break
                if limit_reached:
                    break
            if limit_reached:
                break
        if not any_candidate:
            break
        level += 1
    return adjacent, sepsets, tests, limit_reached


def _orient(adjacent: dict[int, set[int]], sepsets: dict[tuple[int, int], set[int]]):
    arrows: set[tuple[int, int]] = set()
    conflicts = 0

    def add_arrow(a: int, b: int) -> None:
        nonlocal conflicts
        if (b, a) in arrows:
            conflicts += 1
        else:
            arrows.add((a, b))

    # colliders: i - k - j with i, j not connected and k NOT in their separating set
    for k in sorted(adjacent):
        for i, j in combinations(sorted(adjacent[k]), 2):
            if j in adjacent[i]:
                continue
            sep = sepsets.get((min(i, j), max(i, j)))
            if sep is None or k in sep:
                continue
            add_arrow(i, k)
            add_arrow(j, k)

    def forced(b: int, c: int) -> bool:
        """Must the line b - c point b -> c?"""
        for a in adjacent[b]:
            if a != c and (a, b) in arrows and c not in adjacent[a]:
                return True  # rule 1: a -> b - c and a, c not connected
        for m in adjacent[b]:
            if (b, m) in arrows and (m, c) in arrows:
                return True  # rule 2: b -> m -> c, so b -> c avoids a loop
        return False

    changed = True
    while changed:
        changed = False
        for b in sorted(adjacent):
            for c in sorted(adjacent[b]):
                if b > c or (b, c) in arrows or (c, b) in arrows:
                    continue
                forward, backward = forced(b, c), forced(c, b)
                if forward and backward:
                    conflicts += 1
                elif forward:
                    arrows.add((b, c))
                    changed = True
                elif backward:
                    arrows.add((c, b))
                    changed = True
    return arrows, conflicts


def discover(
    columns: Mapping[str, Sequence[float]],
    alpha: float = DEFAULT_ALPHA,
    max_conditioning: int = 2,
) -> DiscoveryResult:
    """Return candidate causal relationships found in `columns`."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.0001 <= alpha <= 0.2:
        raise NeuroSymInputError("alpha must be a number from 0.0001 to 0.2.")
    if (
        isinstance(max_conditioning, bool)
        or not isinstance(max_conditioning, int)
        or not 0 <= max_conditioning <= MAX_CONDITIONING
    ):
        raise NeuroSymInputError(f"max_conditioning must be a whole number from 0 to {MAX_CONDITIONING}.")

    names, matrix = to_matrix(columns)
    n = matrix.shape[0]
    corr = np.corrcoef(matrix, rowvar=False)
    adjacent, sepsets, tests, limit_reached = _skeleton(corr, n, float(alpha), max_conditioning)
    arrows, conflicts = _orient(adjacent, sepsets)

    edges: list[DiscoveredEdge] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if j not in adjacent[i]:
                continue
            r = float(corr[i, j])
            if (i, j) in arrows:
                edges.append(DiscoveredEdge(names[i], names[j], True, r))
            elif (j, i) in arrows:
                edges.append(DiscoveredEdge(names[j], names[i], True, r))
            else:
                edges.append(DiscoveredEdge(names[i], names[j], False, r))
    edges.sort(key=lambda e: (-abs(e.correlation), e.a, e.b))

    warnings: list[str] = []
    if n < 100:
        warnings.append(f"Small sample (n={n}): edges may be missing or wrong.")
    if limit_reached:
        warnings.append("The test limit was reached; the result is incomplete. Use fewer variables.")
    if conflicts:
        warnings.append(f"{conflicts} orientation conflict(s): the data do not fit one simple causal graph.")
    if any(not e.directed for e in edges):
        warnings.append("Undirected lines: the data cannot tell which variable is the cause.")

    return DiscoveryResult(
        variables=tuple(names),
        edges=tuple(edges),
        n_rows=n,
        alpha=float(alpha),
        tests_run=tests,
        limit_reached=limit_reached,
        conflicts=conflicts,
        assumptions=tuple(DISCOVERY_ASSUMPTIONS),
        warnings=tuple(warnings),
    )