"""Hypothesis evaluation: symbolic checks + data, with an honest evidence level.

A hypothesis is a proposal "cause -> effect". This module never says "proven".
For every hypothesis it reports:
- what the data show (correlation with a 95% interval, a p-value),
- what a causal graph (if given) says (loop check, which variables to adjust for),
- the highest evidence level actually reached, and a confidence score with caveats.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from src.neurosym import causal
from src.neurosym.confidence import score_confidence
from src.neurosym.discovery import fisher_z_p_value, to_matrix
from src.neurosym.errors import NeuroSymInputError

MAX_HYPOTHESES = 20
MAX_NAME = 60
MAX_MECHANISM = 200
SYMMETRY_NOTE = (
    "Association is symmetric: a correlation alone cannot tell which variable is the cause."
)


def _clean(text: object, label: str, limit: int) -> str:
    if not isinstance(text, str):
        raise NeuroSymInputError(f"{label} must be text.")
    value = " ".join(text.split())
    if len(value) > limit:
        raise NeuroSymInputError(f"{label} is longer than {limit} characters.")
    return value


def _residual(values: np.ndarray, controls: np.ndarray) -> np.ndarray:
    if controls.shape[1] == 0:
        return values - values.mean()
    design = np.column_stack([np.ones(len(values)), controls])
    beta = np.linalg.lstsq(design, values, rcond=None)[0]
    return values - design @ beta


def association(x: np.ndarray, y: np.ndarray, controls: np.ndarray) -> dict:
    """Correlation of x and y after removing the linear effect of `controls`.

    Returns r, a 95% interval (Fisher z) and a two-sided p-value for r = 0.
    """
    n = len(x)
    k = controls.shape[1]
    rx = _residual(x, controls)
    ry = _residual(y, controls)
    if float(rx.std()) == 0.0 or float(ry.std()) == 0.0:
        r = 0.0
    else:
        r = float(np.corrcoef(rx, ry)[0, 1])
    clipped = max(-0.9999999, min(0.9999999, r))
    dof = max(n - k - 3, 1)
    half = 1.96 / math.sqrt(dof)
    centre = math.atanh(clipped)
    return {
        "r": r,
        "low": math.tanh(centre - half),
        "high": math.tanh(centre + half),
        "p": fisher_z_p_value(r, n, k),
    }


def _relative_width(stats: dict | None) -> float | None:
    if stats is None:
        return None
    return (stats["high"] - stats["low"]) / max(abs(stats["r"]), 0.05)


def evaluate(
    hypotheses: Sequence[tuple[str, str, str]],
    columns: Mapping[str, Sequence[float]] | None = None,
    edges: Sequence[tuple[str, str]] | None = None,
    alpha: float = 0.05,
) -> list[dict]:
    """Evaluate (cause, effect, mechanism) proposals against data and/or a causal graph."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.001 <= alpha <= 0.2:
        raise NeuroSymInputError("alpha must be a number from 0.001 to 0.2.")
    if not 1 <= len(hypotheses) <= MAX_HYPOTHESES:
        raise NeuroSymInputError(f"Give 1 to {MAX_HYPOTHESES} hypotheses.")

    items: list[tuple[str, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for cause_raw, effect_raw, mechanism_raw in hypotheses:
        cause = _clean(cause_raw, "A cause", MAX_NAME)
        effect = _clean(effect_raw, "An effect", MAX_NAME)
        mechanism = _clean(mechanism_raw, "A mechanism", MAX_MECHANISM)
        if not cause or not effect:
            raise NeuroSymInputError("A hypothesis needs a cause and an effect.")
        if cause == effect:
            raise NeuroSymInputError(f"A variable cannot cause itself: {cause}")
        if (cause, effect) in seen_pairs:
            raise NeuroSymInputError(f"Hypothesis listed twice: {cause} -> {effect}")
        seen_pairs.add((cause, effect))
        items.append((cause, effect, mechanism))

    names: list[str] = []
    matrix: np.ndarray | None = None
    if columns:
        names, matrix = to_matrix(columns)
    position = {name: index for index, name in enumerate(names)}

    graph: causal.CausalGraph | None = None
    if edges:
        graph = causal.make_graph([tuple(e) for e in edges], nodes=names)

    results: list[dict] = []
    for cause, effect, mechanism in items:
        notes: list[str] = []
        verdict = "untested"
        level = "causal_hypothesis"
        raw: dict | None = None
        adjusted: dict | None = None
        adjustment_set: list[str] = []
        used_graph_assumptions = False

        in_graph = graph is not None and cause in graph.nodes and effect in graph.nodes
        if graph is not None and not in_graph:
            notes.append("Not every variable of this hypothesis is in the graph, so the graph check was skipped.")

        backdoor: dict | None = None
        if in_graph:
            if cause in causal.descendants(graph, effect):
                verdict = "contradicts_graph"
                level = "association_only"
                notes.append(
                    f"The graph already says '{effect}' influences '{cause}'. "
                    f"Adding '{cause}' -> '{effect}' would create a causal loop."
                )
            else:
                extended = causal.make_graph(
                    [*graph.edges, (cause, effect)], nodes=graph.nodes
                )
                backdoor = causal.backdoor_adjustment(extended, cause, effect)
                adjustment_set = list(backdoor["adjustment_set"])
                notes.extend(backdoor["notes"])

        have_data = matrix is not None and cause in position and effect in position
        if matrix is not None and not have_data and verdict != "contradicts_graph":
            notes.append("The data has no column for this cause or effect, so it was not tested.")

        if have_data and verdict != "contradicts_graph":
            x = matrix[:, position[cause]]
            y = matrix[:, position[effect]]
            empty = np.empty((matrix.shape[0], 0))
            raw = association(x, y, empty)
            deciding = raw
            level = "association_only"
            notes.append(SYMMETRY_NOTE)
            if backdoor is not None and backdoor["valid"]:
                missing = [v for v in adjustment_set if v not in position]
                if missing:
                    notes.append("Adjustment variables missing from the data: " + ", ".join(missing) + ".")
                else:
                    controls = (
                        matrix[:, [position[v] for v in adjustment_set]] if adjustment_set else empty
                    )
                    adjusted = association(x, y, controls)
                    deciding = adjusted
                    used_graph_assumptions = True
            verdict = "association_found" if deciding["p"] < alpha else "no_association"
            if verdict == "association_found" and adjusted is not None:
                level = "adjusted_observational"
        elif not have_data and verdict == "untested":
            notes.append("This is only a proposal: no data was tested.")

        best = adjusted if adjusted is not None else raw
        conflicts = 1 if verdict in ("no_association", "contradicts_graph") else 0
        assumptions = len(causal.BACKDOOR_ASSUMPTIONS) if used_graph_assumptions else 1
        confidence = score_confidence(
            level,
            sample_size=matrix.shape[0] if (have_data and matrix is not None) else 0,
            relative_width=_relative_width(best),
            assumptions=assumptions,
            conflicts=conflicts,
        )
        results.append(
            {
                "cause": cause,
                "effect": effect,
                "mechanism": mechanism,
                "verdict": verdict,
                "correlation": raw["r"] if raw else None,
                "ci_low": raw["low"] if raw else None,
                "ci_high": raw["high"] if raw else None,
                "p_value": raw["p"] if raw else None,
                "adjustment_set": adjustment_set,
                "adjusted_correlation": adjusted["r"] if adjusted else None,
                "adjusted_p_value": adjusted["p"] if adjusted else None,
                "evidence_level": level,
                "confidence": confidence,
                "notes": notes,
            }
        )
    results.sort(key=lambda r: (-r["confidence"]["score"], r["cause"], r["effect"]))
    return results