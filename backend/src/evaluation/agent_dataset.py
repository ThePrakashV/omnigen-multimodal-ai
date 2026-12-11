"""Golden cases and metrics for the agent evaluation (Phase 14B). Pure functions, no network.

An agent run is judged on three things:
  tool_ok   - did the agent pick the expected FIRST tool (or no tool when none is needed)
  answer_ok - does the final answer contain the expected facts
  finished  - did the run end with stopped == "final" (not max_steps or fallback)
"""

from src.evaluation.metrics import contains_all

# Tools the live check needs to see in GET /agents/status before it starts.
REQUIRED_TOOLS = ("calculator", "current_time", "mcp_local_word_count", "mcp_local_title_case")

AGENT_CASES = [
    {"id": "A1", "question": "What is 17 * 23?",
     "expected_tool": "calculator", "expected": [["391"]]},
    {"id": "A2", "question": "What is 144 divided by 12, plus 5?",
     "expected_tool": "calculator", "expected": [["17"]]},
    {"id": "A3", "question": "What is the current time?",
     "expected_tool": "current_time", "expected": []},
    {"id": "A4", "question": "How many words are in this sentence: the quick brown fox jumps over the lazy dog",
     "expected_tool": "mcp_local_word_count", "expected": [["9", "nine"]]},
    {"id": "A5", "question": "How many words are in this text: one two three four five",
     "expected_tool": "mcp_local_word_count", "expected": [["5", "five"]]},
    {"id": "A6", "question": "Convert this text to Title Case: the blue cloud latte",
     "expected_tool": "mcp_local_title_case", "expected": [["Blue Cloud Latte"]],
     "case_sensitive": True},
    {"id": "A7", "question": "What is the capital of France?",
     "expected_tool": None, "expected": [["paris"]]},
]


def judge_agent_case(case: dict, answer: str, stopped: str, steps: list[dict]) -> dict:
    tools_used = [s.get("tool", "") for s in steps]
    expected_tool = case["expected_tool"]
    if expected_tool:
        tool_ok = bool(tools_used) and tools_used[0] == expected_tool
    else:
        tool_ok = not tools_used

    groups = case.get("expected", [])
    if case.get("case_sensitive"):
        answer_ok = all(any(alt in answer for alt in group) for group in groups)
    else:
        answer_ok = contains_all(answer, groups)

    finished = stopped == "final"
    tool_error = any(str(s.get("output", "")).startswith("Tool error") for s in steps)
    return {
        "id": case["id"],
        "question": case["question"],
        "expected_tool": expected_tool,
        "tools_used": tools_used,
        "answer": answer,
        "stopped": stopped,
        "tool_ok": tool_ok,
        "answer_ok": answer_ok,
        "finished": finished,
        "tool_error": tool_error,
        "passed": tool_ok and answer_ok and finished,
    }


def summarize_agent(results: list[dict]) -> dict:
    total = len(results)

    def rate(key: str) -> float:
        return round(sum(1 for r in results if r.get(key)) / total, 2) if total else 0.0

    return {
        "total": total,
        "errors": sum(1 for r in results if r.get("error")),
        "passed": sum(1 for r in results if r.get("passed")),
        "pass_rate": rate("passed"),
        "tool_accuracy": rate("tool_ok"),
        "answer_accuracy": rate("answer_ok"),
        "finish_rate": rate("finished"),
        "tool_errors": sum(1 for r in results if r.get("tool_error")),
        "avg_steps": round(sum(len(r.get("tools_used", [])) for r in results) / total, 1) if total else 0.0,
        "avg_seconds": round(sum(r.get("elapsed_s", 0) for r in results) / total, 1) if total else 0.0,
    }


def verdict_agent(
    summary: dict, min_tool: float = 0.6, min_finish: float = 0.8
) -> tuple[bool, list[str]]:
    """Baseline thresholds for a small local model. Tighten them as the system improves."""
    reasons: list[str] = []
    if summary["total"] == 0:
        reasons.append("no questions were evaluated")
    if summary["errors"]:
        reasons.append(f"{summary['errors']} request(s) failed")
    if summary["tool_accuracy"] < min_tool:
        reasons.append(f"tool accuracy {summary['tool_accuracy']} is below {min_tool}")
    if summary["finish_rate"] < min_finish:
        reasons.append(f"finish rate {summary['finish_rate']} is below {min_finish}")
    return (not reasons), reasons