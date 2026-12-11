"""Phase 21B engines: discovery, hypotheses, Phase 20 bridge. No model, no network."""

import numpy as np
import pytest

from src.neurosym import bridge, discovery, hypotheses
from src.neurosym.errors import NeuroSymInputError
from src.reasoning.decision import Criterion


def _cols(**arrays):
    return {name: np.asarray(values).tolist() for name, values in arrays.items()}


def _heat_data(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    heat = rng.normal(size=n)
    ice = heat + rng.normal(size=n) * 0.7
    drown = heat + rng.normal(size=n) * 0.7
    return heat, ice, drown


# -------------------------------------------------------------- discovery
def test_collider_is_oriented_and_not_connected_directly():
    rng = np.random.default_rng(1)
    a = rng.normal(size=2000)
    b = rng.normal(size=2000)
    c = a + b + rng.normal(size=2000) * 0.5
    result = discovery.discover(_cols(A=a, B=b, C=c))
    edges = {(e.a, e.b, e.directed) for e in result.edges}
    assert edges == {("A", "C", True), ("B", "C", True)}


def test_chain_keeps_lines_undirected_and_drops_the_indirect_pair():
    rng = np.random.default_rng(2)
    a = rng.normal(size=2000)
    b = a + rng.normal(size=2000) * 0.7
    c = b + rng.normal(size=2000) * 0.7
    result = discovery.discover(_cols(A=a, B=b, C=c))
    pairs = {frozenset((e.a, e.b)) for e in result.edges}
    assert pairs == {frozenset(("A", "B")), frozenset(("B", "C"))}
    assert all(not e.directed for e in result.edges)
    assert any("cannot tell" in w for w in result.warnings)


def test_correlation_is_not_causation_in_the_confounder_case():
    heat, ice, drown = _heat_data()
    assert abs(float(np.corrcoef(ice, drown)[0, 1])) > 0.4  # strong raw correlation
    result = discovery.discover(_cols(heat=heat, ice=ice, drown=drown))
    pairs = {frozenset((e.a, e.b)) for e in result.edges}
    assert frozenset(("ice", "drown")) not in pairs  # but no direct link is proposed
    assert frozenset(("heat", "ice")) in pairs and frozenset(("heat", "drown")) in pairs


def test_discovery_result_carries_assumptions_and_small_sample_warning():
    rng = np.random.default_rng(3)
    x = rng.normal(size=40)
    y = x + rng.normal(size=40) * 0.5
    result = discovery.discover(_cols(x=x, y=y))
    assert result.assumptions
    assert any("Small sample" in w for w in result.warnings)


def test_discovery_input_checks():
    with pytest.raises(NeuroSymInputError):
        discovery.discover({"a": [1.0] * 40})  # one column
    with pytest.raises(NeuroSymInputError):
        discovery.discover({"a": list(range(10)), "b": list(range(10))})  # too few rows
    with pytest.raises(NeuroSymInputError):
        discovery.discover({"a": list(range(40)), "b": [1.0] * 40})  # constant column
    with pytest.raises(NeuroSymInputError):
        discovery.discover({"a": list(range(40)), "b": list(range(39))})  # unequal
    with pytest.raises(NeuroSymInputError):
        discovery.discover({"a": list(range(40)), "b": list(range(40, 80))}, alpha=0.9)


def test_p_value_helper_matches_known_value():
    assert discovery.fisher_z_p_value(0.2, 100, 1) == pytest.approx(0.04699, abs=1e-4)


def test_benchmark_data_has_known_graph_and_discovery_finds_it():
    from src.neurosym import benchmark

    columns, true_edges = benchmark.synthetic_data(8, 1500, seed=7)
    result = discovery.discover(columns)
    assert benchmark.score(result, true_edges)["f1"] >= 0.8


# ------------------------------------------------------------- hypotheses
def test_hypothesis_without_data_is_only_a_proposal():
    result = hypotheses.evaluate([("heat", "drown", "hot weather means more swimming")])[0]
    assert result["verdict"] == "untested"
    assert result["evidence_level"] == "causal_hypothesis"
    assert result["confidence"]["score"] < 0.35
    assert any("only a proposal" in n for n in result["notes"])


def test_data_without_graph_reaches_association_only():
    heat, ice, drown = _heat_data()
    result = hypotheses.evaluate([("ice", "drown", "")], columns=_cols(heat=heat, ice=ice, drown=drown))[0]
    assert result["verdict"] == "association_found"
    assert result["evidence_level"] == "association_only"
    assert result["confidence"]["score"] <= 0.35
    assert any("symmetric" in n for n in result["notes"])


def test_graph_adjustment_removes_the_fake_effect():
    heat, ice, drown = _heat_data()
    edges = [("heat", "ice"), ("heat", "drown")]
    result = hypotheses.evaluate(
        [("ice", "drown", "")], columns=_cols(heat=heat, ice=ice, drown=drown), edges=edges
    )[0]
    assert result["adjustment_set"] == ["heat"]
    assert abs(result["correlation"]) > 0.4  # raw association is strong
    assert abs(result["adjusted_correlation"]) < 0.1  # gone after adjusting for the confounder
    assert result["verdict"] == "no_association"


def test_graph_adjustment_keeps_a_real_effect_at_observational_level():
    rng = np.random.default_rng(5)
    n = 2000
    z = rng.normal(size=n)
    t = z + rng.normal(size=n)
    y = 0.8 * t + z + rng.normal(size=n)
    result = hypotheses.evaluate(
        [("t", "y", "")],
        columns=_cols(z=z, t=t, y=y),
        edges=[("z", "t"), ("z", "y")],
    )[0]
    assert result["adjustment_set"] == ["z"]
    assert result["verdict"] == "association_found"
    assert result["evidence_level"] == "adjusted_observational"
    assert result["confidence"]["score"] <= 0.75
    assert result["adjusted_correlation"] > 0.3


def test_hypothesis_that_creates_a_loop_is_rejected():
    result = hypotheses.evaluate([("b", "a", "")], edges=[("a", "b")], columns=None)[0]
    assert result["verdict"] == "contradicts_graph"
    assert result["confidence"]["score"] < 0.35


def test_hypothesis_input_checks():
    with pytest.raises(NeuroSymInputError):
        hypotheses.evaluate([])
    with pytest.raises(NeuroSymInputError):
        hypotheses.evaluate([("a", "a", "")])
    with pytest.raises(NeuroSymInputError):
        hypotheses.evaluate([("a", "b", ""), ("a", "b", "")])


# ----------------------------------------------------------------- bridge
RULES = [
    ("r1", ["fever", "cough"], "flu", 0.8),
    ("r2", ["flu"], "rest", 0.9),
    ("r3", ["cough"], "flu", 0.3),
]


def test_confidence_flows_through_rules():
    result = bridge.propagate_confidence(RULES, {"fever": 1.0, "cough": 0.5})
    by_fact = {d["fact"]: d for d in result["derived"]}
    # flu: r1 = 0.8*1.0*0.5 = 0.4 ; r3 = 0.3*0.5 = 0.15 ; noisy-OR = 1 - 0.6*0.85 = 0.49
    assert by_fact["flu"]["confidence"] == pytest.approx(0.49)
    assert by_fact["flu"]["rules"] == ["r1", "r3"]
    assert by_fact["rest"]["confidence"] == pytest.approx(0.9 * 0.49)
    assert result["assumptions"]


def test_no_new_fact_without_support_and_input_checks():
    result = bridge.propagate_confidence(RULES, {"headache": 1.0})
    assert result["derived"] == []
    with pytest.raises(NeuroSymInputError):
        bridge.propagate_confidence(RULES, {"fever": 1.5})
    with pytest.raises(NeuroSymInputError):
        bridge.propagate_confidence([("r1", ["a"], "b", 0.0)], {"a": 1.0})
    with pytest.raises(NeuroSymInputError):
        bridge.propagate_confidence([("r1", ["a"], "b", 1.0), ("r1", ["b"], "c", 1.0)], {"a": 1.0})


def test_probability_weighted_decision_and_win_share():
    criteria = [Criterion("profit", 1.0, True), Criterion("risk", 1.0, False)]
    options = {
        "A": {"profit": [(0.5, 100.0), (0.5, 60.0)], "risk": [(1.0, 2.0)]},
        "B": {"profit": [(1.0, 40.0)], "risk": [(1.0, 5.0)]},
    }
    result = bridge.decide_with_probabilities(options, criteria, draws=200, seed=1)
    assert result["best"] == "A"
    assert result["win_share"]["A"] == pytest.approx(1.0)
    assert result["best_stable"] is True
    assert sum(result["win_share"].values()) == pytest.approx(1.0)


def test_uncertain_close_options_are_not_called_stable():
    criteria = [Criterion("gain", 1.0, True)]
    options = {
        "A": {"gain": [(0.5, 10.0), (0.5, 0.0)]},
        "B": {"gain": [(1.0, 4.9)]},
    }
    result = bridge.decide_with_probabilities(options, criteria, draws=400, seed=2)
    assert result["best"] == "A"  # expected value 5.0 against 4.9
    assert 0.3 < result["win_share"]["A"] < 0.7  # but it wins only about half of the draws
    assert result["best_stable"] is False