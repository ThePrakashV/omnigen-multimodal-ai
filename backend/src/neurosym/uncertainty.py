"""Uncertainty estimates with numpy: bootstrap, Beta-Binomial, Monte Carlo.

Every function takes a `seed`, so the same input gives the same answer.
An interval says how unsure we are about a NUMBER. It does not say anything
about whether a causal claim is true.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from src.neurosym.errors import NeuroSymInputError

MAX_VALUES = 20000
MIN_BOOT = 100
MAX_BOOT = 5000
CHUNK = 200
MAX_DRAWS = 100000
MIN_DRAWS = 1000
MAX_INPUTS = 20


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise NeuroSymInputError(f"{label} must be a finite number.")
    return float(value)


def _level(level: float) -> float:
    value = _number(level, "The level")
    if not 0.5 < value < 1.0:
        raise NeuroSymInputError("The level must be between 0.5 and 1 (for example 0.95).")
    return value


def _bounds(samples: np.ndarray, level: float) -> tuple[float, float]:
    low, high = np.percentile(samples, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(low), float(high)


def bootstrap_ci(
    values: Sequence[float],
    statistic: str = "mean",
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> dict:
    """Bootstrap confidence interval for the mean or median of `values`."""
    if statistic not in ("mean", "median"):
        raise NeuroSymInputError('statistic must be "mean" or "median".')
    if not MIN_BOOT <= n_boot <= MAX_BOOT:
        raise NeuroSymInputError(f"n_boot must be between {MIN_BOOT} and {MAX_BOOT}.")
    confidence = _level(level)
    items = [_number(v, "Every value") for v in values]
    if len(items) < 2:
        raise NeuroSymInputError("At least 2 values are needed.")
    if len(items) > MAX_VALUES:
        raise NeuroSymInputError(f"At most {MAX_VALUES} values are allowed.")

    data = np.asarray(items, dtype=float)
    function = np.mean if statistic == "mean" else np.median
    rng = np.random.default_rng(seed)
    results: list[np.ndarray] = []
    for start in range(0, n_boot, CHUNK):
        size = min(CHUNK, n_boot - start)
        picks = rng.integers(0, len(data), size=(size, len(data)))
        results.append(function(data[picks], axis=1))
    low, high = _bounds(np.concatenate(results), confidence)
    return {
        "statistic": statistic,
        "estimate": float(function(data)),
        "low": low,
        "high": high,
        "width": high - low,
        "level": confidence,
        "n": len(items),
        "n_boot": n_boot,
    }


def beta_interval(
    successes: int,
    trials: int,
    level: float = 0.95,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    draws: int = 20000,
    seed: int = 0,
) -> dict:
    """Credible interval for a rate (for example 8 successes in 10 trials).

    Uses a Beta prior (default Beta(1, 1) = "no opinion") and the Binomial data.
    """
    confidence = _level(level)
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise NeuroSymInputError("trials must be a whole number of at least 1.")
    if isinstance(successes, bool) or not isinstance(successes, int) or not 0 <= successes <= trials:
        raise NeuroSymInputError("successes must be a whole number from 0 to trials.")
    a0 = _number(prior_a, "prior_a")
    b0 = _number(prior_b, "prior_b")
    if a0 <= 0 or b0 <= 0:
        raise NeuroSymInputError("The prior numbers must be above 0.")
    if not MIN_DRAWS <= draws <= MAX_DRAWS:
        raise NeuroSymInputError(f"draws must be between {MIN_DRAWS} and {MAX_DRAWS}.")

    a = a0 + successes
    b = b0 + (trials - successes)
    rng = np.random.default_rng(seed)
    low, high = _bounds(rng.beta(a, b, size=draws), confidence)
    return {
        "mean": a / (a + b),
        "low": low,
        "high": high,
        "width": high - low,
        "level": confidence,
        "trials": trials,
        "successes": successes,
    }


def propagate_linear(
    inputs: Mapping[str, tuple[float, float]],
    weights: Mapping[str, float],
    draws: int = 10000,
    level: float = 0.95,
    seed: int = 0,
) -> dict:
    """Monte Carlo: how unsure is sum(weight * input) when each input is Normal(mean, sd)?"""
    confidence = _level(level)
    if not inputs or len(inputs) > MAX_INPUTS:
        raise NeuroSymInputError(f"Give 1 to {MAX_INPUTS} inputs.")
    if set(inputs) != set(weights):
        raise NeuroSymInputError("inputs and weights must have exactly the same names.")
    if not MIN_DRAWS <= draws <= MAX_DRAWS:
        raise NeuroSymInputError(f"draws must be between {MIN_DRAWS} and {MAX_DRAWS}.")

    rng = np.random.default_rng(seed)
    total = np.zeros(draws)
    for name in sorted(inputs):
        mean, sd = inputs[name]
        mean = _number(mean, f"{name}: mean")
        sd = _number(sd, f"{name}: sd")
        weight = _number(weights[name], f"{name}: weight")
        if sd < 0:
            raise NeuroSymInputError(f"{name}: sd must not be negative.")
        total += weight * rng.normal(mean, sd, size=draws)
    low, high = _bounds(total, confidence)
    return {
        "mean": float(total.mean()),
        "sd": float(total.std()),
        "low": low,
        "high": high,
        "width": high - low,
        "level": confidence,
        "draws": draws,
    }


def normalized_entropy(probabilities: Sequence[float]) -> float:
    """0 = completely sure (one state has all the probability), 1 = completely unsure."""
    values = [_number(p, "Every probability") for p in probabilities]
    if len(values) < 2:
        raise NeuroSymInputError("At least 2 probabilities are needed.")
    if any(p < 0 for p in values) or abs(sum(values) - 1.0) > 1e-6:
        raise NeuroSymInputError("Probabilities must be 0 or more and add up to 1.")
    entropy = -sum(p * math.log(p) for p in values if p > 0)
    return entropy / math.log(len(values))