"""Tests for the Phase 21A neuro-symbolic engines. No model, no network."""

import pytest

from src.neurosym import bayes, causal, confidence, evidence, uncertainty
from src.neurosym.errors import NeuroSymInputError


# ----------------------------------------------------------------- causal
def test_cycle_is_rejected():
    with pytest.raises(NeuroSymInputError, match="cycle"):
        causal.make_graph([("a", "b"), ("b", "c"), ("c", "a")])


def test_self_loop_and_unknown_node_are_rejected():
    with pytest.raises(NeuroSymInputError):
        causal.make_graph([("a", "a")])
    graph = causal.make_graph([("a", "b")])
    with pytest.raises(NeuroSymInputError):
        causal.parents(graph, "zzz")


def test_ancestors_and_descendants():
    graph = causal.make_graph([("a", "b"), ("b", "c"), ("x", "c")])
    assert causal.ancestors(graph, "c") == {"a", "b", "x"}
    assert causal.descendants(graph, "a") == {"b", "c"}


def test_d_separation_chain_fork_collider():
    chain = causal.make_graph([("a", "b"), ("b", "c")])
    assert causal.d_separated(chain, "a", "c", ["b"]) is True
    assert causal.d_separated(chain, "a", "c") is False

    fork = causal.make_graph([("z", "x"), ("z", "y")])
    assert causal.d_separated(fork, "x", "y") is False
    assert causal.d_separated(fork, "x", "y", ["z"]) is True

    collider = causal.make_graph([("a", "c"), ("b", "c")])
    assert causal.d_separated(collider, "a", "b") is True
    assert causal.d_separated(collider, "a", "b", ["c"]) is False


def test_backdoor_finds_the_confounder():
    graph = causal.make_graph([("z", "t"), ("z", "y"), ("t", "y")])
    result = causal.backdoor_adjustment(graph, "t", "y")
    assert result["adjustment_set"] == ["z"]
    assert result["confounders"] == ["z"]
    assert result["valid"] is True
    assert result["assumptions"]


def test_backdoor_does_not_adjust_for_a_mediator():
    graph = causal.make_graph([("t", "m"), ("m", "y")])
    result = causal.backdoor_adjustment(graph, "t", "y")
    assert result["adjustment_set"] == []
    assert result["mediators"] == ["m"]
    assert any("mediator" in note for note in result["notes"])


def test_backdoor_when_no_path_from_treatment_to_outcome():
    graph = causal.make_graph([("z", "t"), ("z", "y")])
    result = causal.backdoor_adjustment(graph, "t", "y")
    assert result["effect_possible"] is False
    assert result["confounders"] == ["z"]


def test_intervene_cuts_arrows_into_treatment():
    graph = causal.make_graph([("z", "t"), ("t", "y")])
    cut = causal.intervene(graph, "t")
    assert ("z", "t") not in cut.edges
    assert ("t", "y") in cut.edges


# ------------------------------------------------------------------ bayes
def _rain_net():
    return bayes.make_network(
        [
            bayes.make_node("rain", ["yes", "no"], [], {(): [0.2, 0.8]}),
            bayes.make_node("wet", ["yes", "no"], ["rain"], {("yes",): [0.9, 0.1], ("no",): [0.1, 0.9]}),
        ]
    )


def _confounded_net():
    # heat causes both ice-cream sales and drowning; ice cream does NOT cause drowning
    return bayes.make_network(
        [
            bayes.make_node("heat", ["hot", "cool"], [], {(): [0.4, 0.6]}),
            bayes.make_node("ice", ["high", "low"], ["heat"], {("hot",): [0.8, 0.2], ("cool",): [0.2, 0.8]}),
            bayes.make_node("drown", ["yes", "no"], ["heat"], {("hot",): [0.3, 0.7], ("cool",): [0.05, 0.95]}),
        ]
    )


def test_bayes_simple_inference():
    net = _rain_net()
    assert bayes.query(net, "wet")["yes"] == pytest.approx(0.26)
    posterior = bayes.query(net, "rain", {"wet": "yes"})
    assert posterior["yes"] == pytest.approx(0.18 / 0.26)
    assert sum(posterior.values()) == pytest.approx(1.0)


def test_observe_is_not_the_same_as_do_when_confounded():
    result = bayes.observe_vs_do(_confounded_net(), "drown", "ice", "high")
    assert result["do"]["yes"] == pytest.approx(0.15)  # setting ice cream changes nothing
    assert result["observe"]["yes"] == pytest.approx(0.2318, abs=1e-3)  # seeing it suggests more drowning
    assert result["gap"] > 0.05


def test_do_equals_observe_without_confounding():
    result = bayes.observe_vs_do(_rain_net(), "wet", "rain", "yes")
    assert result["gap"] == pytest.approx(0.0)


def test_bayes_validation_errors():
    with pytest.raises(NeuroSymInputError, match="add up to 1"):
        bayes.make_node("a", ["x", "y"], [], {(): [0.5, 0.6]})
    with pytest.raises(NeuroSymInputError, match="every combination|one row"):
        bayes.make_network(
            [
                bayes.make_node("a", ["x", "y"], [], {(): [0.5, 0.5]}),
                bayes.make_node("b", ["x", "y"], ["a"], {("x",): [0.5, 0.5]}),
            ]
        )
    with pytest.raises(NeuroSymInputError, match="cycle"):
        bayes.make_network(
            [
                bayes.make_node("a", ["x", "y"], ["b"], {("x",): [0.5, 0.5], ("y",): [0.5, 0.5]}),
                bayes.make_node("b", ["x", "y"], ["a"], {("x",): [0.5, 0.5], ("y",): [0.5, 0.5]}),
            ]
        )


def test_impossible_evidence_and_unknown_names():
    net = bayes.make_network(
        [
            bayes.make_node("a", ["x", "y"], [], {(): [1.0, 0.0]}),
            bayes.make_node("b", ["p", "q"], ["a"], {("x",): [1.0, 0.0], ("y",): [0.5, 0.5]}),
        ]
    )
    with pytest.raises(NeuroSymInputError, match="impossible"):
        bayes.query(net, "b", {"a": "y"})
    with pytest.raises(NeuroSymInputError):
        bayes.query(net, "nope")
    with pytest.raises(NeuroSymInputError):
        bayes.query(net, "b", {"a": "zzz"})


# ------------------------------------------------------------ uncertainty
def test_bootstrap_is_repeatable_and_contains_the_estimate():
    data = [2, 4, 4, 5, 7, 9, 10, 12]
    first = uncertainty.bootstrap_ci(data, seed=1)
    second = uncertainty.bootstrap_ci(data, seed=1)
    assert first == second
    assert first["low"] <= first["estimate"] <= first["high"]


def test_more_data_gives_a_narrower_interval():
    small = uncertainty.bootstrap_ci([1, 5, 9, 3, 7, 4], seed=2)
    big = uncertainty.bootstrap_ci([1, 5, 9, 3, 7, 4] * 50, seed=2)
    assert big["width"] < small["width"]


def test_uncertainty_input_checks():
    with pytest.raises(NeuroSymInputError):
        uncertainty.bootstrap_ci([1])
    with pytest.raises(NeuroSymInputError):
        uncertainty.bootstrap_ci([1, float("nan")])
    with pytest.raises(NeuroSymInputError):
        uncertainty.bootstrap_ci([1, 2], level=1.5)
    with pytest.raises(NeuroSymInputError):
        uncertainty.beta_interval(11, 10)


def test_beta_interval_mean_and_width():
    result = uncertainty.beta_interval(8, 10, seed=3)
    assert result["mean"] == pytest.approx(9 / 12)
    assert result["low"] < result["mean"] < result["high"]
    bigger = uncertainty.beta_interval(800, 1000, seed=3)
    assert bigger["width"] < result["width"]


def test_propagate_linear_and_entropy():
    result = uncertainty.propagate_linear({"a": (10, 1), "b": (5, 2)}, {"a": 2, "b": 1}, seed=4)
    assert result["mean"] == pytest.approx(25, abs=0.2)
    assert result["low"] < result["mean"] < result["high"]
    assert uncertainty.normalized_entropy([0.5, 0.5]) == pytest.approx(1.0)
    assert uncertainty.normalized_entropy([1.0, 0.0]) == pytest.approx(0.0)


# --------------------------------------------------------------- evidence
def test_belief_update_with_likelihood_ratios():
    assert evidence.update_belief(0.5, [("test", 4.0)])["posterior"] == pytest.approx(0.8)
    both = evidence.update_belief(0.5, [("a", 4.0), ("b", 0.25)])
    assert both["posterior"] == pytest.approx(0.5)
    assert len(both["steps"]) == 2
    assert both["assumptions"]


def test_likelihood_ratio_helper_and_limits():
    assert evidence.likelihood_ratio(0.9, 0.8, positive=True) == pytest.approx(4.5)
    assert evidence.likelihood_ratio(0.9, 0.8, positive=False) == pytest.approx(0.125)
    with pytest.raises(NeuroSymInputError):
        evidence.update_belief(1.0, [])
    with pytest.raises(NeuroSymInputError):
        evidence.update_belief(0.5, [("x", 0.0)])


def test_expected_utility_ranking():
    result = evidence.expected_utility(
        {
            "safe": [(1.0, 5)],
            "risky": [(0.5, 20), (0.5, -4)],
        }
    )
    assert result["best"] == "risky"
    assert result["ranking"][0]["expected_utility"] == pytest.approx(8.0)
    assert result["margin"] == pytest.approx(3.0)
    with pytest.raises(NeuroSymInputError, match="add up to 1"):
        evidence.expected_utility({"bad": [(0.5, 1), (0.4, 2)]})


# ------------------------------------------------------------- confidence
def test_confidence_is_capped_by_evidence_level():
    weak = confidence.score_confidence("association_only", sample_size=100000, relative_width=0.0)
    assert weak["score"] <= 0.35
    top = confidence.score_confidence("experimental", sample_size=100000, relative_width=0.0)
    assert top["score"] <= 0.90
    assert top["score"] < 1.0


def test_more_assumptions_and_conflicts_lower_the_score():
    clean = confidence.score_confidence("adjusted_observational", 500, 0.1, assumptions=0)
    shaky = confidence.score_confidence("adjusted_observational", 500, 0.1, assumptions=4, conflicts=1)
    assert shaky["score"] < clean["score"]


def test_every_confidence_answer_says_not_proven():
    for level in confidence.LEVELS:
        result = confidence.score_confidence(level)
        assert any("not proven" in c.lower() for c in result["caveats"])
        assert result["statement"]


def test_confidence_input_checks():
    with pytest.raises(NeuroSymInputError):
        confidence.score_confidence("proven")
    with pytest.raises(NeuroSymInputError):
        confidence.score_confidence("experimental", sample_size=-1)