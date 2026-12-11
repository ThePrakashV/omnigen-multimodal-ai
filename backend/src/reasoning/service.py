"""Glue between the API schemas and the pure engines. No HTTP, no model.

These functions raise ReasoningInputError for unusable input. The route turns
that into HTTP 400; the solver uses it as feedback for the model.
"""

from __future__ import annotations

from src.reasoning import decision, planner, rules
from src.schemas.reasoning import (
    DecideRequest,
    DecideResponse,
    OptionScoreOut,
    PlanRequest,
    PlanResponse,
    ReasoningStatus,
    RulesRunRequest,
    RulesRunResponse,
    ScheduleItemOut,
    ScheduleRequest,
    ScheduleResponse,
    StepOut,
)


def _step_out(step: rules.Step) -> StepOut:
    return StepOut(rule=step.rule, derived=step.derived, because=list(step.because))


def run_rules(request: RulesRunRequest) -> RulesRunResponse:
    rule_list = [rules.make_rule(r.name, r.if_all, r.then) for r in request.rules]
    result = rules.infer(rule_list, request.facts)
    explanations: dict[str, list[StepOut]] = {}
    not_found: list[str] = []
    for raw in request.explain:
        fact = " ".join(raw.split())
        if fact in result.facts:
            explanations[fact] = [_step_out(s) for s in rules.explain(result, fact)]
        else:
            not_found.append(fact)
    return RulesRunResponse(
        facts=sorted(result.facts),
        derived=list(result.derived),
        steps=[_step_out(s) for s in result.steps],
        rounds=result.rounds,
        explanations=explanations,
        not_found=not_found,
    )


def run_plan(request: PlanRequest) -> PlanResponse:
    actions = [planner.make_action(a.name, a.requires, a.adds, a.removes) for a in request.actions]
    result = planner.plan(request.start, request.goal, actions, max_depth=request.max_depth)
    return PlanResponse(
        found=result.found,
        reason=result.reason,  # type: ignore[arg-type]
        steps=list(result.steps),
        nodes_explored=result.nodes_explored,
    )


def run_schedule(request: ScheduleRequest) -> ScheduleResponse:
    tasks = [planner.make_task(t.name, t.duration, t.after) for t in request.tasks]
    result = planner.schedule(tasks, deadline=request.deadline)
    return ScheduleResponse(
        items=[ScheduleItemOut(name=i.name, start=i.start, end=i.end) for i in result.items],
        total=result.total,
        critical_path=list(result.critical_path),
        meets_deadline=result.meets_deadline,
    )


def run_decide(request: DecideRequest) -> DecideResponse:
    criteria = [
        decision.Criterion(c.name, c.weight, c.higher_is_better) for c in request.criteria
    ]
    result = decision.decide(request.options, criteria)
    return DecideResponse(
        ranking=[
            OptionScoreOut(name=r.name, score=r.score, breakdown=r.breakdown)
            for r in result.ranking
        ],
        best=result.best,
        margin=result.margin,
        tie=result.tie,
    )


def summarize(kind: str, result: object) -> str:
    """One plain sentence about a result. Built from the engine output, not by the model."""
    if kind == "rules" and isinstance(result, RulesRunResponse):
        if not result.derived:
            return "No new facts could be derived."
        return f"{len(result.derived)} new fact(s) derived: " + ", ".join(result.derived) + "."
    if kind == "plan" and isinstance(result, PlanResponse):
        if result.reason == "goal_already_met":
            return "The goal is already met. No steps are needed."
        if result.found:
            return f"Plan with {len(result.steps)} step(s): " + " -> ".join(result.steps) + "."
        if result.reason == "limit_reached":
            return "No plan found within the search limits."
        return "No plan exists with the given actions."
    if kind == "schedule" and isinstance(result, ScheduleResponse):
        text = f"Total time {result.total}. Critical path: " + " -> ".join(result.critical_path) + "."
        if result.meets_deadline is not None:
            text += " Deadline met." if result.meets_deadline else " Deadline missed."
        return text
    if kind == "decide" and isinstance(result, DecideResponse):
        best = result.ranking[0]
        text = f"Best option: {best.name} (score {best.score})."
        if result.tie:
            text += " It is tied with the next option."
        elif result.margin is not None:
            text += f" Lead over the next option: {result.margin}."
        return text
    return ""


def status() -> ReasoningStatus:
    return ReasoningStatus(
        engines=["rules", "plan", "schedule", "decide"],
        solver_kinds=["rules", "plan", "schedule", "decide"],
        limits={
            "max_rules": rules.MAX_RULES,
            "max_facts": rules.MAX_FACTS,
            "max_actions": planner.MAX_ACTIONS,
            "max_tasks": planner.MAX_TASKS,
            "max_options": decision.MAX_OPTIONS,
            "max_criteria": decision.MAX_CRITERIA,
            "max_plan_nodes": planner.DEFAULT_MAX_NODES,
        },
    )