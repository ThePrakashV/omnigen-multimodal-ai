"""Phase 20A: pure reasoning engines (no model, no network)."""

import pytest

from src.reasoning.decision import Criterion, decide
from src.reasoning.errors import ReasoningInputError
from src.reasoning.planner import make_action, make_task, plan, schedule
from src.reasoning.rules import explain, infer, make_rule

RULES = [
    make_rule("r1", ["has_fever", "has_cough"], "maybe_flu"),
    make_rule("r2", ["maybe_flu"], "needs_rest"),
    make_rule("r3", ["needs_rest", "is_working"], "take_leave"),
]


# ------------------------------------------------------------------ rules
def test_forward_chaining_derives_chain():
    result = infer(RULES, ["has_fever", "has_cough", "is_working"])
    assert result.derived == ("maybe_flu", "needs_rest", "take_leave")
    assert "take_leave" in result.facts


def test_rule_order_does_not_change_result():
    a = infer(RULES, ["has_fever", "has_cough", "is_working"])
    b = infer(list(reversed(RULES)), ["has_fever", "has_cough", "is_working"])
    assert a.facts == b.facts


def test_no_rule_fires_without_all_conditions():
    result = infer(RULES, ["has_fever"])
    assert result.derived == ()
    assert result.facts == frozenset({"has_fever"})


def test_explain_gives_only_needed_steps_in_order():
    result = infer(RULES + [make_rule("other", ["x"], "y")], ["has_fever", "has_cough", "x"])
    chain = explain(result, "needs_rest")
    assert [s.rule for s in chain] == ["r1", "r2"]


def test_explain_given_fact_is_empty():
    result = infer(RULES, ["has_fever", "has_cough"])
    assert explain(result, "has_fever") == []


def test_cyclic_rules_stop():
    rules = [make_rule("a", ["p"], "q"), make_rule("b", ["q"], "p")]
    result = infer(rules, ["p"])
    assert result.facts == frozenset({"p", "q"})


def test_duplicate_rule_name_rejected():
    with pytest.raises(ReasoningInputError):
        infer([make_rule("a", ["p"], "q"), make_rule("a", ["q"], "r")], ["p"])


def test_rule_needs_condition_and_text():
    with pytest.raises(ReasoningInputError):
        make_rule("a", [], "q")
    with pytest.raises(ReasoningInputError):
        make_rule("a", ["  "], "q")


def test_text_is_not_executed():
    result = infer([make_rule("a", ["__import__('os').system('x')"], "boom")], ["__import__('os').system('x')"])
    assert "boom" in result.facts  # only compared as text


# ---------------------------------------------------------------- planner
TEA = [
    make_action("boil water", requires=["has_kettle"], adds=["hot_water"]),
    make_action("add teabag", requires=["has_cup", "has_teabag"], adds=["cup_with_tea"]),
    make_action("pour", requires=["hot_water", "cup_with_tea"], adds=["tea_ready"], removes=["hot_water"]),
]


def test_plan_finds_shortest_valid_order():
    result = plan(["has_kettle", "has_cup", "has_teabag"], ["tea_ready"], TEA)
    assert result.found and result.reason == "found"
    assert result.steps[-1] == "pour" and set(result.steps) == {"boil water", "add teabag", "pour"}


def test_plan_goal_already_met():
    result = plan(["tea_ready"], ["tea_ready"], TEA)
    assert result.found and result.reason == "goal_already_met" and result.steps == ()


def test_plan_no_plan_when_missing_requirement():
    result = plan(["has_cup"], ["tea_ready"], TEA)
    assert not result.found and result.reason == "no_plan"


def test_plan_depth_limit():
    result = plan(["has_kettle", "has_cup", "has_teabag"], ["tea_ready"], TEA, max_depth=2)
    assert not result.found and result.reason == "limit_reached"


def test_plan_node_limit():
    result = plan(["has_kettle", "has_cup", "has_teabag"], ["tea_ready"], TEA, max_nodes=1)
    assert not result.found and result.reason == "limit_reached"


def test_plan_bad_input():
    with pytest.raises(ReasoningInputError):
        plan([], [], TEA)
    with pytest.raises(ReasoningInputError):
        plan([], ["g"], TEA + [make_action("pour", adds=["z"])])
    with pytest.raises(ReasoningInputError):
        make_action("nothing")


# ------------------------------------------------------------- scheduling
def test_schedule_times_and_critical_path():
    tasks = [
        make_task("design", 3),
        make_task("backend", 5, ["design"]),
        make_task("frontend", 2, ["design"]),
        make_task("test", 2, ["backend", "frontend"]),
    ]
    result = schedule(tasks, deadline=12)
    times = {i.name: (i.start, i.end) for i in result.items}
    assert times["frontend"] == (3, 5) and times["test"] == (8, 10)
    assert result.total == 10
    assert result.critical_path == ("design", "backend", "test")
    assert result.meets_deadline is True


def test_schedule_deadline_missed_and_none():
    tasks = [make_task("a", 4)]
    assert schedule(tasks, deadline=3).meets_deadline is False
    assert schedule(tasks).meets_deadline is None


def test_schedule_loop_unknown_self_duplicate():
    with pytest.raises(ReasoningInputError, match="loop"):
        schedule([make_task("a", 1, ["b"]), make_task("b", 1, ["a"])])
    with pytest.raises(ReasoningInputError, match="unknown"):
        schedule([make_task("a", 1, ["zzz"])])
    with pytest.raises(ReasoningInputError, match="itself"):
        schedule([make_task("a", 1, ["a"])])
    with pytest.raises(ReasoningInputError, match="unique"):
        schedule([make_task("a", 1), make_task("a", 2)])


def test_task_duration_must_be_positive_int():
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ReasoningInputError):
            make_task("a", bad)  # type: ignore[arg-type]


# --------------------------------------------------------------- decision
CRIT = [Criterion("price", 2, higher_is_better=False), Criterion("battery", 1)]


def test_decide_ranks_and_breakdown_adds_up():
    options = {"A": {"price": 500, "battery": 10}, "B": {"price": 300, "battery": 8}, "C": {"price": 400, "battery": 6}}
    result = decide(options, CRIT)
    assert result.best == "B"
    top = result.ranking[0]
    assert top.score == round(sum(top.breakdown.values()), 2)
    assert [r.name for r in result.ranking] == ["B", "A", "C"]


def test_decide_equal_criterion_does_not_separate():
    options = {"A": {"price": 1, "battery": 5}, "B": {"price": 2, "battery": 5}}
    result = decide(options, CRIT)
    assert result.best == "A"  # cheaper; battery is equal


def test_decide_tie_and_single_option():
    tie = decide({"A": {"price": 1, "battery": 1}, "B": {"price": 1, "battery": 1}}, CRIT)
    assert tie.tie and tie.best == "A" and tie.margin == 0
    single = decide({"A": {"price": 1, "battery": 1}}, CRIT)
    assert single.margin is None and not single.tie


def test_decide_bad_input():
    good = {"A": {"price": 1, "battery": 1}}
    with pytest.raises(ReasoningInputError):
        decide({}, CRIT)
    with pytest.raises(ReasoningInputError):
        decide(good, [])
    with pytest.raises(ReasoningInputError):
        decide({"A": {"price": 1}}, CRIT)  # missing battery
    with pytest.raises(ReasoningInputError):
        decide({"A": {"price": float("nan"), "battery": 1}}, CRIT)
    with pytest.raises(ReasoningInputError):
        decide(good, [Criterion("price", 0), Criterion("battery", 1)])
    with pytest.raises(ReasoningInputError):
        decide(good, [Criterion("price", 1), Criterion("price", 1)])