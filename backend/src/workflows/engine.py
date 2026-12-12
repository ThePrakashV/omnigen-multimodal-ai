"""Runs one validated workflow (Phase 30B).

Every node is one asyncio task that waits for the nodes before it, so independent branches
run in parallel. LLM and agent nodes share one lock: a CPU laptop loads one model at a time.

A connection is "active" when its source finished and, for a condition, the chosen exit is
the one it starts from. A node with no active incoming connection is skipped.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from src.agents.graph import AgentEngine
from src.agents.tools import ToolContext
from src.core.exceptions import BadRequestError, OmniGenError
from src.llm.registry import get_provider
from src.rag.embedder import Embedder
from src.schemas.chat import ChatMessage
from src.security.tool_guard import authorize_tool, screen_tool_output
from src.workflows.spec import Node, WorkflowSpec
from src.workflows.validate import PLACEHOLDER

logger = logging.getLogger("omnigen.workflows")

MAX_OUTPUT_CHARS = 8000  # also the ChatMessage limit

# (node_id, state, message)
Notify = Callable[[str, str, str], Awaitable[None]]


class NodeFailed(Exception):
    def __init__(self, node_id: str, message: str) -> None:
        super().__init__(message)
        self.node_id = node_id
        self.message = message


@dataclass(frozen=True)
class RunContext:
    user_id: int
    agent_engine: AgentEngine
    embedder: Embedder
    inputs: dict[str, str]
    # Tools as they were when the run started
    tools: dict


@dataclass
class Result:
    state: str  # done | skipped
    output: str = ""
    branch: str = "out"


def clip(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def render(template: str, joined: str, outputs: dict[str, str]) -> str:
    """Replace placeholders once: text that was inserted is never expanded again."""

    def value(match) -> str:
        name = match.group(1)
        return joined if name == "input" else outputs.get(name, "")

    return clip(PLACEHOLDER.sub(value, template))


def evaluate(operator: str, text: str, value: str) -> bool:
    left, right = text.strip().casefold(), value.strip().casefold()
    if operator == "contains":
        return right in left
    if operator == "not_contains":
        return right not in left
    if operator == "equals":
        return left == right
    if operator == "not_equals":
        return left != right
    if operator == "is_empty":
        return not left
    try:
        number, limit = float(left.replace(",", "")), float(right.replace(",", ""))
    except ValueError:
        raise BadRequestError("The condition needs a number, but the text is not a number")
    return number > limit if operator == "greater_than" else number < limit


class _Execution:
    def __init__(self, spec: WorkflowSpec, ctx: RunContext, notify: Notify) -> None:
        self.spec = spec
        self.ctx = ctx
        self.notify = notify
        self.outputs: dict[str, str] = {}
        self.model_lock = asyncio.Lock()
        self.tasks: dict[str, asyncio.Task] = {}

    async def run_node(self, node: Node) -> Result:
        incoming = [e for e in self.spec.edges if e.target == node.id]
        active: list[str] = []
        live = False
        for edge in incoming:
            before = await self.tasks[edge.source]
            if before.state == "done" and before.branch == edge.port:
                live = True
                active.append(before.output)
        if incoming and not live:
            await self.notify(node.id, "skipped", "")
            return Result("skipped")

        await self.notify(node.id, "running", "")
        try:
            result = await self.execute(node, clip("\n\n".join(active)))
        except OmniGenError as exc:
            await self.notify(node.id, "error", exc.message)
            raise NodeFailed(node.id, exc.message)
        except Exception:
            logger.exception("Workflow node failed: %s (%s)", node.id, node.type)
            await self.notify(node.id, "error", "The node failed unexpectedly")
            raise NodeFailed(node.id, "The node failed unexpectedly")
        self.outputs[node.id] = result.output
        await self.notify(node.id, "done", result.output)
        return result

    async def execute(self, node: Node, joined: str) -> Result:
        config = node.config

        def text_of(key: str, default: str = "") -> str:
            return render(str(config.get(key, default)), joined, self.outputs)

        if node.type == "input":
            name = str(config["name"]).strip()
            return Result("done", clip(self.ctx.inputs.get(name, str(config.get("default", "")))))
        if node.type == "output":
            return Result("done", joined)
        if node.type == "template":
            return Result("done", text_of("template"))
        if node.type == "condition":
            passed = evaluate(str(config["operator"]), joined, text_of("value"))
            return Result("done", joined, "true" if passed else "false")
        if node.type == "tool":
            return Result("done", await self.call_tool(str(config["tool"]), text_of("input", "{{input}}")))
        if node.type == "llm":
            # The system instruction is never filled in: text from tools, documents or
            # models must not get system authority
            return Result("done", await self.call_llm(node, text_of("prompt"), str(config.get("system", ""))))
        return Result("done", await self.call_agent(node, text_of("prompt")))

    async def call_tool(self, name: str, text: str) -> str:
        tool = self.ctx.tools.get(name)
        if tool is None:
            raise BadRequestError(f"Tool '{name}' is not available")
        # Same approval and screening as the agent (Phase 26)
        refusal = await authorize_tool(self.ctx.user_id, name, text)
        if refusal is not None:
            raise BadRequestError(refusal)
        output = await tool.run(ToolContext(self.ctx.user_id, self.ctx.embedder), text)
        return clip(screen_tool_output(output, self.ctx.user_id))

    async def call_llm(self, node: Node, prompt: str, system: str) -> str:
        if not prompt.strip():
            raise BadRequestError("The prompt is empty after filling in the placeholders")
        provider = get_provider(str(node.config.get("provider", "")).strip() or None)
        model = str(node.config.get("model", "")).strip() or None
        messages = [ChatMessage(role="system", content=system)] if system.strip() else []
        messages.append(ChatMessage(role="user", content=prompt))
        async with self.model_lock:
            answer = await provider.complete(messages, model)
        return clip(answer.strip())

    async def call_agent(self, node: Node, prompt: str) -> str:
        question = clip(prompt.strip(), 2000)
        if not question:
            raise BadRequestError("The prompt is empty after filling in the placeholders")
        provider = get_provider(str(node.config.get("provider", "")).strip() or None)

        async def emit(frame: dict) -> None:
            await self.notify(node.id, "running", str(frame.get("message", "")))

        async with self.model_lock:
            response = await self.ctx.agent_engine.run(
                user_id=self.ctx.user_id,
                question=question,
                provider=provider,
                model=str(node.config.get("model", "")).strip() or None,
                embedder=self.ctx.embedder,
                emit=emit,
                max_steps=int(node.config.get("max_steps", 3)),
            )
        return clip(response.answer)


async def execute_workflow(spec: WorkflowSpec, ctx: RunContext, notify: Notify) -> dict[str, str]:
    """Returns {output name: text} of the output nodes that ran. Raises NodeFailed."""
    run = _Execution(spec, ctx, notify)
    # All tasks exist before any of them starts, so a node can always await its sources
    for node in spec.nodes:
        run.tasks[node.id] = asyncio.create_task(run.run_node(node))
    try:
        await asyncio.gather(*run.tasks.values())
    finally:
        for task in run.tasks.values():
            task.cancel()
        await asyncio.gather(*run.tasks.values(), return_exceptions=True)
    return {
        str(n.config["name"]).strip(): run.tasks[n.id].result().output
        for n in spec.nodes
        if n.type == "output" and run.tasks[n.id].result().state == "done"
    }