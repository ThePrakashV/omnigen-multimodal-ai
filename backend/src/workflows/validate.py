"""Checks a workflow before it runs (Phase 30A). Pure Python: nothing is executed."""

import re
from dataclasses import dataclass

from src.workflows.spec import MAX_CONFIG_TEXT, Node, WorkflowSpec

# {{input}} = everything coming into the node, {{node_id}} = the output of an earlier node
PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z][A-Za-z0-9_]*)\s*\}\}")

OPERATORS = ("contains", "not_contains", "equals", "not_equals", "greater_than",
             "less_than", "is_empty")
MAX_AGENT_STEPS = 8

# node type -> (required config keys, optional config keys)
CONFIG_KEYS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "input": (("name",), ("default",)),
    "output": (("name",), ()),
    "template": (("template",), ()),
    "condition": (("operator",), ("value",)),
    "llm": (("prompt",), ("system", "provider", "model")),
    "agent": (("prompt",), ("max_steps", "provider", "model")),
    "tool": (("tool",), ("input",)),
}
TEMPLATE_KEYS = ("template", "prompt", "input", "value")


@dataclass(frozen=True)
class Problem:
    node_id: str | None
    message: str

    def public(self) -> dict:
        return {"node_id": self.node_id, "message": self.message}


def _cycle_nodes(ids: list[str], edges: list[tuple[str, str]]) -> set[str]:
    """Nodes that can never start because they are on (or behind) a loop."""
    waiting = {i: 0 for i in ids}
    following: dict[str, list[str]] = {i: [] for i in ids}
    for source, target in edges:
        waiting[target] += 1
        following[source].append(target)
    ready = [i for i, count in waiting.items() if count == 0]
    while ready:
        for target in following[ready.pop()]:
            waiting[target] -= 1
            if waiting[target] == 0:
                ready.append(target)
    return {i for i, count in waiting.items() if count > 0}


def _reachable(start: str, links: dict[str, list[str]]) -> set[str]:
    seen: set[str] = set()
    todo = [start]
    while todo:
        for other in links.get(todo.pop(), []):
            if other not in seen:
                seen.add(other)
                todo.append(other)
    return seen


def _check_config(node: Node, tool_names: set[str]) -> list[str]:
    required, optional = CONFIG_KEYS[node.type]
    messages = []
    for key in node.config:
        if key not in required and key not in optional:
            messages.append(f"Unknown setting '{key}'")
    for key in required:
        if not str(node.config.get(key, "")).strip():
            messages.append(f"Setting '{key}' is empty")
    for key, value in node.config.items():
        if isinstance(value, str) and len(value) > MAX_CONFIG_TEXT:
            messages.append(f"Setting '{key}' is too long (max {MAX_CONFIG_TEXT})")

    if PLACEHOLDER.search(str(node.config.get("system", ""))):
        messages.append("Placeholders are not allowed in the system instruction, use the prompt")

    if node.type == "condition":
        operator = str(node.config.get("operator", ""))
        if operator and operator not in OPERATORS:
            messages.append(f"Unknown operator '{operator}'")
        if operator in ("greater_than", "less_than"):
            try:
                float(node.config.get("value", ""))
            except ValueError:
                messages.append("Setting 'value' must be a number")
    if node.type == "agent" and "max_steps" in node.config:
        steps = node.config["max_steps"]
        if not isinstance(steps, int) or not 1 <= steps <= MAX_AGENT_STEPS:
            messages.append(f"'max_steps' must be a whole number from 1 to {MAX_AGENT_STEPS}")
    if node.type == "tool":
        tool = str(node.config.get("tool", "")).strip()
        if tool and tool not in tool_names:
            messages.append(f"Tool '{tool}' is not available")
    return messages


def validate(spec: WorkflowSpec, tool_names: set[str]) -> list[Problem]:
    """An empty list means the workflow may run."""
    problems: list[Problem] = []
    ids = [n.id for n in spec.nodes]
    nodes = {n.id: n for n in spec.nodes}
    if len(nodes) != len(ids):
        return [Problem(None, "Two nodes have the same id")]
    if "input" in nodes:
        return [Problem("input", "'input' is a reserved node id")]
    for kind in ("input", "output"):
        if not any(n.type == kind for n in spec.nodes):
            problems.append(Problem(None, f"Add at least one {kind} node"))

    incoming: dict[str, list[str]] = {i: [] for i in ids}
    outgoing: dict[str, list[str]] = {i: [] for i in ids}
    seen: set[tuple[str, str, str]] = set()
    pairs: list[tuple[str, str]] = []
    for edge in spec.edges:
        if edge.source not in nodes or edge.target not in nodes:
            problems.append(Problem(None, "A connection points to a node that does not exist"))
            continue
        key = (edge.source, edge.target, edge.port)
        if key in seen:
            problems.append(Problem(edge.target, "The same connection is there twice"))
            continue
        seen.add(key)
        is_condition = nodes[edge.source].type == "condition"
        if is_condition and edge.port == "out":
            problems.append(Problem(edge.source, "Connect from the true or false exit"))
        if not is_condition and edge.port != "out":
            problems.append(Problem(edge.source, "Only a condition has true / false exits"))
        pairs.append((edge.source, edge.target))
        incoming[edge.target].append(edge.source)
        outgoing[edge.source].append(edge.target)

    loop = _cycle_nodes(ids, pairs)
    if loop:
        problems.append(Problem(sorted(loop)[0], "Connections make a loop, which cannot run"))

    names: dict[str, set[str]] = {"input": set(), "output": set()}
    for node in spec.nodes:
        if node.type == "input":
            if incoming[node.id]:
                problems.append(Problem(node.id, "An input node cannot have incoming connections"))
        elif not incoming[node.id]:
            problems.append(Problem(node.id, "Nothing is connected into this node"))
        if node.type == "output":
            if outgoing[node.id]:
                problems.append(Problem(node.id, "An output node cannot have outgoing connections"))
        elif not any(nodes[i].type == "output" for i in _reachable(node.id, outgoing)):
            problems.append(Problem(node.id, "This node does not lead to any output"))

        problems += [Problem(node.id, m) for m in _check_config(node, tool_names)]

        if node.type in names:
            name = str(node.config.get("name", "")).strip()
            if name and name in names[node.type]:
                problems.append(Problem(node.id, f"Two {node.type} nodes are named '{name}'"))
            names[node.type].add(name)

        earlier = _reachable(node.id, incoming)
        for key in TEMPLATE_KEYS:
            for ref in PLACEHOLDER.findall(str(node.config.get(key, ""))):
                if ref != "input" and ref not in earlier:
                    problems.append(Problem(
                        node.id, f"'{{{{{ref}}}}}' is not a node that runs before this one"
                    ))
    return problems