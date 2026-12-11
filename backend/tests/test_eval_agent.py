from src.evaluation.agent_dataset import (
    AGENT_CASES,
    REQUIRED_TOOLS,
    judge_agent_case,
    summarize_agent,
    verdict_agent,
)

CALC = {"id": "A1", "question": "17*23?", "expected_tool": "calculator", "expected": [["391"]]}
NO_TOOL = {"id": "A7", "question": "Capital of France?", "expected_tool": None, "expected": [["paris"]]}
CASE_SENSITIVE = {
    "id": "A6", "question": "Title case", "expected_tool": "mcp_local_title_case",
    "expected": [["Blue Cloud Latte"]], "case_sensitive": True,
}


def _steps(*tools, output="ok"):
    return [{"step": i + 1, "tool": t, "input": "x", "output": output} for i, t in enumerate(tools)]


def _result(passed=True, tool_ok=True, answer_ok=True, finished=True, tool_error=False,
            error=None, tools=("calculator",), elapsed=2.0):
    return {
        "passed": passed, "tool_ok": tool_ok, "answer_ok": answer_ok, "finished": finished,
        "tool_error": tool_error, "error": error, "tools_used": list(tools), "elapsed_s": elapsed,
    }


# ---------- judging one run ----------

def test_judge_good_calculator_run_passes():
    result = judge_agent_case(CALC, "The answer is 391.", "final", _steps("calculator"))
    assert result["tool_ok"] and result["answer_ok"] and result["finished"] and result["passed"]


def test_judge_wrong_first_tool_fails():
    result = judge_agent_case(CALC, "391", "final", _steps("current_time", "calculator"))
    assert not result["tool_ok"] and not result["passed"]


def test_judge_no_tool_case_needs_zero_steps():
    ok = judge_agent_case(NO_TOOL, "Paris.", "final", [])
    used = judge_agent_case(NO_TOOL, "Paris.", "final", _steps("rag_search"))
    assert ok["passed"]
    assert not used["tool_ok"] and not used["passed"]


def test_judge_wrong_answer_fails():
    result = judge_agent_case(CALC, "It is 400.", "final", _steps("calculator"))
    assert result["tool_ok"] and not result["answer_ok"] and not result["passed"]


def test_judge_case_sensitive_answer():
    good = judge_agent_case(CASE_SENSITIVE, "Blue Cloud Latte", "final", _steps("mcp_local_title_case"))
    bad = judge_agent_case(CASE_SENSITIVE, "blue cloud latte", "final", _steps("mcp_local_title_case"))
    assert good["answer_ok"] and not bad["answer_ok"]


def test_judge_unfinished_run_fails():
    for stopped in ("max_steps", "fallback"):
        result = judge_agent_case(CALC, "391", stopped, _steps("calculator"))
        assert not result["finished"] and not result["passed"]


def test_judge_detects_tool_errors():
    steps = _steps("calculator", output="Tool error: bad input")
    result = judge_agent_case(CALC, "391", "final", steps)
    assert result["tool_error"]


def test_judge_case_without_expected_facts_only_checks_the_tool():
    case = {"id": "A3", "question": "time?", "expected_tool": "current_time", "expected": []}
    result = judge_agent_case(case, "It is noon.", "final", _steps("current_time"))
    assert result["passed"]


# ---------- summary and verdict ----------

def test_summarize_agent_rates():
    results = [
        _result(),
        _result(passed=False, tool_ok=False, tools=("current_time", "calculator")),
        _result(passed=False, finished=False, tool_error=True, error="HTTP 503", tools=()),
        _result(),
    ]
    summary = summarize_agent(results)
    assert summary["total"] == 4 and summary["errors"] == 1 and summary["passed"] == 2
    assert summary["pass_rate"] == 0.5
    assert summary["tool_accuracy"] == 0.75
    assert summary["finish_rate"] == 0.75
    assert summary["tool_errors"] == 1
    assert summary["avg_steps"] == 1.0
    assert summary["avg_seconds"] == 2.0


def test_verdict_agent_passes_and_fails():
    good = summarize_agent([_result()] * 5)
    assert verdict_agent(good) == (True, [])
    bad = summarize_agent([_result(tool_ok=False, passed=False, finished=False, error="x")] * 3)
    ok, reasons = verdict_agent(bad)
    assert not ok
    assert any("tool accuracy" in r for r in reasons)
    assert any("finish rate" in r for r in reasons)
    assert any("failed" in r for r in reasons)


# ---------- the golden cases ----------

def test_agent_cases_are_consistent():
    ids = [c["id"] for c in AGENT_CASES]
    assert len(ids) == len(set(ids)) == 7
    known = set(REQUIRED_TOOLS) | {None}
    for case in AGENT_CASES:
        assert case["expected_tool"] in known, case["id"]
    assert 17 * 23 == 391 and 144 // 12 + 5 == 17
    assert len("the quick brown fox jumps over the lazy dog".split()) == 9