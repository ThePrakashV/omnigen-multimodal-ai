"""Goal-based planning and task scheduling. Pure Python, no model.

plan(): STRIPS-style search. A state is a set of facts. An action needs some
facts, adds some and removes some. Breadth-first search finds the plan with the
fewest steps.
schedule(): tasks with durations and dependencies; finds start times, the total
time and the critical path (the chain that decides the total).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from src.reasoning.errors import ReasoningInputError

MAX_ACTIONS = 100
MAX_TASKS = 200
MAX_NAME = 100
DEFAULT_MAX_DEPTH = 12
DEFAULT_MAX_NODES = 20000


def _name(text: object, label: str) -> str:
    if not isinstance(text, str):
        raise ReasoningInputError(f"{label} must be text.")
    value = " ".join(text.split())
    if not value:
        raise ReasoningInputError(f"{label} must not be empty.")
    if len(value) > MAX_NAME:
        raise ReasoningInputError(f"{label} is longer than {MAX_NAME} characters.")
    return value


# ---------------------------------------------------------------- planning


@dataclass(frozen=True)
class Action:
    name: str
    requires: frozenset[str]
    adds: frozenset[str]
    removes: frozenset[str] = frozenset()


def make_action(
    name: str,
    requires: Iterable[str] = (),
    adds: Iterable[str] = (),
    removes: Iterable[str] = (),
) -> Action:
    add_set = frozenset(_name(f, "A fact") for f in adds)
    remove_set = frozenset(_name(f, "A fact") for f in removes)
    if not add_set and not remove_set:
        raise ReasoningInputError("An action must add or remove at least one fact.")
    return Action(
        _name(name, "An action name"),
        frozenset(_name(f, "A fact") for f in requires),
        add_set,
        remove_set,
    )


@dataclass(frozen=True)
class PlanResult:
    found: bool
    reason: str  # goal_already_met | found | no_plan | limit_reached
    steps: tuple[str, ...]
    nodes_explored: int


def plan(
    start: Iterable[str],
    goal: Iterable[str],
    actions: Iterable[Action],
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> PlanResult:
    action_list = list(actions)
    if len(action_list) > MAX_ACTIONS:
        raise ReasoningInputError(f"At most {MAX_ACTIONS} actions are allowed.")
    names = [a.name for a in action_list]
    if len(set(names)) != len(names):
        raise ReasoningInputError("Action names must be unique.")

    start_state = frozenset(_name(f, "A fact") for f in start)
    goal_set = frozenset(_name(f, "A goal fact") for f in goal)
    if not goal_set:
        raise ReasoningInputError("The goal needs at least one fact.")
    if goal_set <= start_state:
        return PlanResult(True, "goal_already_met", (), 0)

    queue: deque[tuple[frozenset[str], tuple[str, ...]]] = deque([(start_state, ())])
    seen = {start_state}
    explored = 0
    hit_limit = False
    while queue:
        state, path = queue.popleft()
        explored += 1
        if explored > max_nodes:
            hit_limit = True
            break
        if len(path) >= max_depth:
            hit_limit = True
            continue
        for action in action_list:
            if not action.requires <= state:
                continue
            new_state = frozenset((state - action.removes) | action.adds)
            if new_state in seen:
                continue
            new_path = (*path, action.name)
            if goal_set <= new_state:
                return PlanResult(True, "found", new_path, explored)
            seen.add(new_state)
            queue.append((new_state, new_path))
    reason = "limit_reached" if hit_limit else "no_plan"
    return PlanResult(False, reason, (), explored)


# ------------------------------------------------------------- scheduling


@dataclass(frozen=True)
class Task:
    name: str
    duration: int
    after: tuple[str, ...] = ()


def make_task(name: str, duration: int, after: Iterable[str] = ()) -> Task:
    if isinstance(duration, bool) or not isinstance(duration, int) or duration <= 0:
        raise ReasoningInputError("A task duration must be a whole number above 0.")
    return Task(_name(name, "A task name"), duration, tuple(_name(a, "A dependency") for a in after))


@dataclass(frozen=True)
class ScheduledTask:
    name: str
    start: int
    end: int


@dataclass(frozen=True)
class ScheduleResult:
    items: tuple[ScheduledTask, ...]
    total: int
    critical_path: tuple[str, ...]
    meets_deadline: bool | None


def schedule(tasks: Iterable[Task], deadline: int | None = None) -> ScheduleResult:
    """Earliest start for every task, assuming any number of tasks can run in parallel."""
    task_list = list(tasks)
    if not task_list:
        raise ReasoningInputError("At least one task is needed.")
    if len(task_list) > MAX_TASKS:
        raise ReasoningInputError(f"At most {MAX_TASKS} tasks are allowed.")
    by_name = {t.name: t for t in task_list}
    if len(by_name) != len(task_list):
        raise ReasoningInputError("Task names must be unique.")
    for task in task_list:
        for dep in task.after:
            if dep not in by_name:
                raise ReasoningInputError(f"Task '{task.name}' waits for unknown task '{dep}'.")
            if dep == task.name:
                raise ReasoningInputError(f"Task '{task.name}' cannot wait for itself.")
    if deadline is not None and (isinstance(deadline, bool) or not isinstance(deadline, int) or deadline <= 0):
        raise ReasoningInputError("The deadline must be a whole number above 0.")

    waiting = {t.name: len(set(t.after)) for t in task_list}
    children: dict[str, list[str]] = {t.name: [] for t in task_list}
    for task in task_list:
        for dep in set(task.after):
            children[dep].append(task.name)

    order: list[str] = []
    ready = deque(t.name for t in task_list if waiting[t.name] == 0)
    while ready:
        current = ready.popleft()
        order.append(current)
        for child in children[current]:
            waiting[child] -= 1
            if waiting[child] == 0:
                ready.append(child)
    if len(order) != len(task_list):
        stuck = sorted(n for n, w in waiting.items() if w > 0)
        raise ReasoningInputError("The tasks contain a loop: " + ", ".join(stuck))

    start: dict[str, int] = {}
    end: dict[str, int] = {}
    driver: dict[str, str | None] = {}
    for name in order:
        task = by_name[name]
        best_dep = max(task.after, key=lambda d: end[d], default=None)
        start[name] = end[best_dep] if best_dep is not None else 0
        end[name] = start[name] + task.duration
        driver[name] = best_dep

    last = max(order, key=lambda n: end[n])
    path: list[str] = []
    node: str | None = last
    while node is not None:
        path.append(node)
        node = driver[node]
    path.reverse()

    total = end[last]
    items = tuple(ScheduledTask(t.name, start[t.name], end[t.name]) for t in task_list)
    meets = None if deadline is None else total <= deadline
    return ScheduleResult(items, total, tuple(path), meets)