"""Benchmark of the Phase 21 engines on THIS computer.

Run:  python -m src.neurosym.benchmark

It builds synthetic data from a KNOWN random causal graph, runs discovery and
checks how many true connections were found. It also times exact Bayesian
inference and the bootstrap. The last line is RESULT: PASS or RESULT: FAIL.
The goal: decide with numbers whether our light numpy code is enough, or whether
a heavy library would be needed.
"""

from __future__ import annotations

import time

import numpy as np

from src.neurosym import bayes, discovery, uncertainty

# (variables, rows). Limits chosen for a CPU-only laptop.
DISCOVERY_CASES = [(5, 500), (10, 1000), (20, 2000), (20, 5000)]
MAX_SECONDS = 15.0
MIN_SKELETON_F1 = 0.6


def synthetic_data(p: int, n: int, seed: int):
    """Random linear-Gaussian system. Returns (columns, true edges as (cause, effect))."""
    rng = np.random.default_rng(seed)
    probability = min(0.5, 2.0 / max(p - 1, 1))
    weights = np.zeros((p, p))
    for i in range(p):
        for j in range(i + 1, p):
            if rng.random() < probability:
                weights[i, j] = rng.choice([-1, 1]) * rng.uniform(0.6, 1.2)
    data = np.zeros((n, p))
    for j in range(p):
        data[:, j] = data[:, :j] @ weights[:j, j] + rng.normal(size=n)
    names = [f"v{i}" for i in range(p)]
    true_edges = {(names[i], names[j]) for i in range(p) for j in range(p) if weights[i, j] != 0}
    return {names[i]: data[:, i].tolist() for i in range(p)}, true_edges


def score(result: discovery.DiscoveryResult, true_edges: set[tuple[str, str]]) -> dict:
    true_pairs = {frozenset(e) for e in true_edges}
    found_pairs = {frozenset((e.a, e.b)) for e in result.edges}
    tp = len(true_pairs & found_pairs)
    fp = len(found_pairs - true_pairs)
    fn = len(true_pairs - found_pairs)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    directed = [e for e in result.edges if e.directed]
    right = sum(1 for e in directed if (e.a, e.b) in true_edges)
    return {"tp": tp, "fp": fp, "fn": fn, "f1": f1, "directed": len(directed), "directed_right": right}


def bayes_chain_seconds(length: int) -> float:
    nodes = [bayes.make_node("n0", ["y", "n"], [], {(): [0.5, 0.5]})]
    for i in range(1, length):
        nodes.append(
            bayes.make_node(
                f"n{i}", ["y", "n"], [f"n{i - 1}"], {("y",): [0.8, 0.2], ("n",): [0.3, 0.7]}
            )
        )
    net = bayes.make_network(nodes)
    started = time.perf_counter()
    bayes.query(net, f"n{length - 1}", {"n0": "y"})
    return time.perf_counter() - started


def main() -> int:
    ok = True
    print("Discovery (own numpy PC-style code)")
    print(f"{'vars':>5} {'rows':>6} {'seconds':>8} {'true':>5} {'found':>6} {'F1':>5} {'dir ok':>8} {'tests':>7}")
    for case, (p, n) in enumerate(DISCOVERY_CASES):
        columns, true_edges = synthetic_data(p, n, seed=100 + case)
        started = time.perf_counter()
        result = discovery.discover(columns, alpha=0.01, max_conditioning=2)
        seconds = time.perf_counter() - started
        s = score(result, true_edges)
        print(
            f"{p:>5} {n:>6} {seconds:>8.2f} {len(true_edges):>5} {len(result.edges):>6} "
            f"{s['f1']:>5.2f} {s['directed_right']:>3}/{s['directed']:<4} {result.tests_run:>7}"
        )
        if seconds > MAX_SECONDS or s["f1"] < MIN_SKELETON_F1 or result.limit_reached:
            ok = False

    print("\nExact Bayesian inference (chain of binary variables)")
    for length in (10, 14, 17):
        seconds = bayes_chain_seconds(length)
        print(f"  {length} variables: {seconds:.2f} s")
        if seconds > MAX_SECONDS:
            ok = False

    print("\nBootstrap (1000 resamples)")
    for size in (200, 2000, 20000):
        values = np.random.default_rng(0).normal(size=size).tolist()
        started = time.perf_counter()
        uncertainty.bootstrap_ci(values, n_boot=1000, seed=0)
        seconds = time.perf_counter() - started
        print(f"  {size} values: {seconds:.2f} s")
        if seconds > MAX_SECONDS:
            ok = False

    print(f"\nLimit used for 'too slow': {MAX_SECONDS} s. Minimum skeleton F1: {MIN_SKELETON_F1}.")
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())