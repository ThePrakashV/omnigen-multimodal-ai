"""Confidence scoring with a mandatory evidence level and caveats.

The score is a rule of thumb (0 to 1), NOT the probability that a claim is true.
The evidence level puts a hard cap on the score: association alone can never
look strong, and no level reaches 1.0. There is no "proven" level.
"""

from __future__ import annotations

import math

from src.neurosym.errors import NeuroSymInputError

# level -> (maximum score, plain statement)
LEVELS: dict[str, tuple[float, str]] = {
    "association_only": (
        0.35,
        "Association only: the variables move together. This does NOT show that one causes the other.",
    ),
    "causal_hypothesis": (
        0.50,
        "Causal hypothesis: a causal story is proposed, but nothing here has tested it.",
    ),
    "adjusted_observational": (
        0.75,
        "Observational estimate: adjusted for the listed confounders. It is only as good as its assumptions.",
    ),
    "experimental": (
        0.90,
        "Experiment-backed: supported by an intervention or randomised test. Strong, but still not proof.",
    ),
}

NOT_PROVEN = "Not proven: this score is a rule of thumb, not the probability that the claim is true."


def _label(score: float) -> str:
    if score < 0.25:
        return "low"
    if score < 0.5:
        return "limited"
    if score < 0.75:
        return "moderate"
    return "fairly strong"


def score_confidence(
    evidence_level: str,
    sample_size: int | None = None,
    relative_width: float | None = None,
    assumptions: int = 0,
    conflicts: int = 0,
) -> dict:
    """Combine sample size, interval width, assumptions and conflicts, then cap by level.

    relative_width = interval width divided by the size of the estimate (0 = very sharp).
    """
    if evidence_level not in LEVELS:
        raise NeuroSymInputError("evidence_level must be one of: " + ", ".join(LEVELS))
    if sample_size is not None and (isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 0):
        raise NeuroSymInputError("sample_size must be a whole number of 0 or more.")
    if relative_width is not None and (
        isinstance(relative_width, bool)
        or not isinstance(relative_width, (int, float))
        or not math.isfinite(relative_width)
        or relative_width < 0
    ):
        raise NeuroSymInputError("relative_width must be a number of 0 or more.")
    for label, count in (("assumptions", assumptions), ("conflicts", conflicts)):
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 50:
            raise NeuroSymInputError(f"{label} must be a whole number from 0 to 50.")

    cap, statement = LEVELS[evidence_level]
    caveats = [NOT_PROVEN, statement]

    if sample_size is None:
        sample_factor = 0.5
        caveats.append("The sample size is unknown.")
    else:
        sample_factor = sample_size / (sample_size + 30)
        if sample_size < 30:
            caveats.append(f"Small sample (n={sample_size}).")

    if relative_width is None:
        width_factor = 0.5
        caveats.append("No uncertainty interval was given.")
    else:
        width_factor = 1 / (1 + relative_width)
        if relative_width >= 1:
            caveats.append("The uncertainty interval is wide.")

    if assumptions:
        caveats.append(f"{assumptions} assumption(s) must hold for this to be valid.")
    if conflicts:
        caveats.append(f"{conflicts} piece(s) of conflicting evidence.")

    raw = (sample_factor + width_factor) / 2 * (0.9**assumptions) * (0.7**conflicts)
    score = round(min(cap, raw), 2)
    return {
        "score": score,
        "label": _label(score),
        "evidence_level": evidence_level,
        "cap": cap,
        "statement": statement,
        "caveats": caveats,
    }