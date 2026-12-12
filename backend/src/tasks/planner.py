"""Turns a goal into a draft plan with the language model (Phase 33C).

The model only PROPOSES. The plan is checked like a hand-made one, and nothing runs until
the user presses Run.
"""

import json

from pydantic import ValidationError

from src.core.exceptions import BadRequestError
from src.llm.base import LLMProvider
from src.schemas.chat import ChatMessage
from src.tasks.spec import TaskPlan
from src.tasks.validate import validate

PROMPT = """You plan a task as a few small steps. Reply with ONE JSON object and nothing else:
{{"steps": [{{"id": "s1", "title": "...", "kind": "tool", "tool": "calculator", "input": "25 * 4", "depends_on": []}},
{{"id": "s2", "title": "...", "kind": "llm", "input": "Explain this result: {{{{s1}}}}", "depends_on": ["s1"]}}]}}

kind is "tool" (tool and input), "llm" (input is a prompt) or "agent" (input is a research
question; it chooses read-only tools itself).
Use at most {max_steps} steps, as few as possible. {{{{s1}}}} means the output of step s1,
and s1 must then be in depends_on.

Tools:
{tools}"""


def parse_plan(raw: str) -> TaskPlan:
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("The reply has no JSON object")
    try:
        data = json.loads(raw[start : end + 1])
        plan = TaskPlan.model_validate(data)
    except (json.JSONDecodeError, ValidationError):
        raise ValueError("The reply is not a valid plan")
    # The planner may not pick workflows: it does not know the user's saved ones
    if any(s.kind == "workflow" for s in plan.steps):
        raise ValueError("Workflow steps are added by the user, not by the planner")
    return plan


async def make_plan(goal: str, tools: dict, provider: LLMProvider,
                    max_steps: int = 5) -> TaskPlan:
    listing = "\n".join(f"- {t.name}: {t.description}" for t in tools.values())
    messages = [
        ChatMessage(role="system",
                    content=PROMPT.format(tools=listing, max_steps=max_steps)[:8000]),
        ChatMessage(role="user", content=goal),
    ]
    problem = ""
    for _ in range(2):  # one retry with the reason
        raw = await provider.complete(messages, None)
        try:
            plan = parse_plan(raw)
            problems = validate(plan, set(tools))
            if not problems:
                return plan
            problem = problems[0]
        except ValueError as exc:
            problem = str(exc)
        messages = messages[:2] + [
            ChatMessage(role="assistant", content=raw[:2000] or "(empty)"),
            ChatMessage(role="user", content=f"Problem: {problem[:300]}. Reply with corrected JSON."),
        ]
    raise BadRequestError(
        f"The model could not make a usable plan ({problem[:200]}). Add the steps yourself"
    )