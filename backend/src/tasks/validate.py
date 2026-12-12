"""Checks a plan before it can run (Phase 33A). Pure Python: nothing is executed."""

import re

from src.tasks.spec import Step, TaskPlan

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z][A-Za-z0-9_]*)\s*\}\}")


def order(plan: TaskPlan) -> list[Step]:
    """Steps in an order where every step comes after what it depends on.

    Steps on a loop are left out. Ties keep the order of the plan.
    """
    done: set[str] = set()
    result: list[Step] = []
    waiting = list(plan.steps)
    while waiting:
        ready = next((s for s in waiting if set(s.depends_on) <= done), None)
        if ready is None:
            break
        waiting.remove(ready)
        done.add(ready.id)
        result.append(ready)
    return result


def _before(step: Step, steps: dict[str, Step]) -> set[str]:
    """Every step that is certain to have run before this one."""
    seen: set[str] = set()
    todo = list(step.depends_on)
    while todo:
        name = todo.pop()
        if name not in seen and name in steps:
            seen.add(name)
            todo += steps[name].depends_on
    return seen


def validate(plan: TaskPlan, tool_names: set[str]) -> list[str]:
    """An empty list means the plan may run."""
    if not plan.steps:
        return ["The plan has no steps"]
    steps = {s.id: s for s in plan.steps}
    if len(steps) != len(plan.steps):
        return ["Two steps have the same id"]
    problems: list[str] = []
    for step in plan.steps:
        for name in step.depends_on:
            if name not in steps:
                problems.append(f"{step.id}: depends on unknown step '{name}'")
    if problems:
        return problems
    if len(order(plan)) != len(plan.steps):
        return ["The dependencies make a loop, which cannot run"]

    for step in plan.steps:
        if step.kind == "tool":
            if not step.tool:
                problems.append(f"{step.id}: choose a tool")
            elif step.tool not in tool_names:
                problems.append(f"{step.id}: tool '{step.tool}' is not available")
        elif step.kind == "workflow":
            if step.workflow_id is None:
                problems.append(f"{step.id}: choose a saved workflow")
        elif not step.input.strip():
            problems.append(f"{step.id}: the prompt is empty")
        if step.check.kind in ("contains", "not_contains") and not step.check.value.strip():
            problems.append(f"{step.id}: the check needs a text")
        earlier = _before(step, steps)
        for name in PLACEHOLDER.findall(step.input):
            if name not in earlier:
                problems.append(
                    f"{step.id}: '{{{{{name}}}}}' must be a step it depends on"
                )
    return problems