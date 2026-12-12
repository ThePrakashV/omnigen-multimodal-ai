import ast
import logging
import operator
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from src.knowledge import context as kg_context
from src.memory import long_term
from src.rag import service as rag_service
from src.rag.embedder import Embedder

logger = logging.getLogger("omnigen.agents.tools")


@dataclass(frozen=True)
class ToolContext:
    """What a tool needs to know about the current run."""

    user_id: int
    embedder: Embedder


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    run: Callable[[ToolContext, str], Awaitable[str]]


# ---------- calculator (safe: no eval, no exec) ----------

MAX_EXPRESSION_CHARS = 200
MAX_DEPTH = 30
MAX_POWER = 100
MAX_BASE = 1_000_000

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node: ast.AST, depth: int = 0) -> int | float:
    if depth > MAX_DEPTH:
        raise ValueError("Expression is too deeply nested")
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, depth + 1)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval_node(node.operand, depth + 1))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left = _eval_node(node.left, depth + 1)
        right = _eval_node(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and (
            abs(right) > MAX_POWER or abs(left) > MAX_BASE
        ):
            raise ValueError("Power is too large")
        return _BINARY[type(node.op)](left, right)
    raise ValueError("Only numbers and + - * / // % ** ( ) are allowed")


def safe_calculate(expression: str) -> str:
    """Evaluate a plain arithmetic expression by walking its syntax tree."""
    text = expression.strip().replace(",", "").replace("^", "**").replace("×", "*")
    if not text:
        raise ValueError("Expression is empty")
    if len(text) > MAX_EXPRESSION_CHARS:
        raise ValueError("Expression is too long")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise ValueError("Not a valid arithmetic expression")
    try:
        value = _eval_node(tree)
    except ZeroDivisionError:
        raise ValueError("Division by zero")
    except ArithmeticError:
        raise ValueError("Number is too large")
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("Result is not a finite number")
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return str(round(value, 10))
    return str(value)


async def _calculator(ctx: ToolContext, text: str) -> str:
    try:
        return safe_calculate(text)
    except ValueError as exc:
        return f"Calculator error: {exc}"


# ---------- current time ----------

async def _current_time(ctx: ToolContext, text: str) -> str:
    local = datetime.now().astimezone()
    utc = datetime.now(timezone.utc)
    return (
        f"Server local time: {local.strftime('%A, %Y-%m-%d %H:%M:%S %z')}. "
        f"UTC: {utc.strftime('%Y-%m-%d %H:%M:%S')}."
    )


# ---------- document search (Phase 6 RAG) ----------

async def _rag_search(ctx: ToolContext, text: str) -> str:
    hits = await rag_service.retrieve(ctx.user_id, text[:500], ctx.embedder)
    if not hits:
        return "No matching passages found in the uploaded documents."
    block, _used = rag_service._context_block(hits)
    return block


# ---------- saved notes (Phase 7 long-term memory) ----------

async def _memory_search(ctx: ToolContext, text: str) -> str:
    query = text[:500]
    # Phase 32D: approved graph facts come first
    facts = await kg_context.recall_facts(ctx.user_id, query)
    blocks = [kg_context.build_facts_prompt(facts)] if facts else []
    hits = await long_term.recall(ctx.user_id, query, ctx.embedder)
    if hits:
        blocks.append(long_term.build_memory_prompt(hits))
    return "\n\n".join(blocks) or "No saved notes matched."


TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in (
        Tool(
            "calculator",
            "Exact arithmetic. Input: an expression such as 25 * 18 + 4. "
            "Allowed: numbers, + - * / // % ** and parentheses.",
            _calculator,
        ),
        Tool(
            "current_time",
            "Current date and time of the server. Input: any text (ignored).",
            _current_time,
        ),
        Tool(
            "rag_search",
            "Search the user's uploaded documents. Input: a short search query.",
            _rag_search,
        ),
        Tool(
            "memory_search",
            "Search the notes the user saved earlier. Input: a short search query.",
            _memory_search,
        ),
    )
}