"""Live agent evaluation (Phase 14B).

Run from D:\\project\\omnigen\\backend with the venv active:
    python -m src.evaluation.agent_eval

Needs: Docker (postgres, redis) healthy and Ollama running with the chat model.
If no backend is running on port 8000 this script starts one and stops it at the end.
It asks the agent golden questions (calculator, clock, our MCP tools, a no-tool question),
checks which tool the agent chose and whether the answer is right, saves a JSON report
and prints RESULT: PASS or FAIL.
"""

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

from src.core.config import get_settings
from src.evaluation.agent_dataset import (
    AGENT_CASES,
    REQUIRED_TOOLS,
    judge_agent_case,
    summarize_agent,
    verdict_agent,
)
from src.evaluation.rag_eval import (
    BASE,
    EvalError,
    login,
    missing_ollama_models,
    server_is_up,
    start_server,
)

BACKEND = Path(__file__).resolve().parents[2]
REPORT_DIR = BACKEND / "eval_reports"
MAX_STEPS = 4


def check_tools(client: httpx.Client, headers: dict) -> None:
    r = client.get("/agents/status", headers=headers)
    if r.status_code != 200:
        raise EvalError(f"/agents/status failed: {r.status_code} {r.text[:200]}")
    names = [t["name"] for t in r.json().get("tools", [])]
    print("agent tools:", ", ".join(names))
    missing = [n for n in REQUIRED_TOOLS if n not in names]
    if missing:
        raise EvalError(f"tools missing from the agent: {', '.join(missing)} (is the MCP server working?)")


def run_all(client: httpx.Client, headers: dict) -> list[dict]:
    results: list[dict] = []
    for case in AGENT_CASES:
        started = time.perf_counter()
        answer, stopped, steps, error = "", "", [], None
        try:
            r = client.post(
                "/agents/run",
                json={"question": case["question"], "max_steps": MAX_STEPS},
                headers=headers,
            )
            if r.status_code == 200:
                body = r.json()
                answer = body.get("answer", "")
                stopped = body.get("stopped", "")
                steps = body.get("steps", [])
            else:
                error = f"HTTP {r.status_code}: {r.text[:200]}"
        except httpx.HTTPError as exc:
            error = type(exc).__name__
        elapsed = round(time.perf_counter() - started, 1)
        result = judge_agent_case(case, answer, stopped, steps)
        result.update(elapsed_s=elapsed, error=error)
        results.append(result)
        mark = "PASS" if result["passed"] else "FAIL"
        used = ",".join(result["tools_used"]) or "no tool"
        print(f"[{mark}] {case['id']} ({elapsed}s) expected={case['expected_tool']} used={used} stopped={stopped or '-'}")
        print("        question:", case["question"][:100])
        print("        answer:", (answer or error or "")[:150].replace("\n", " "))
    return results


def save_report(summary: dict, results: list[dict], settings) -> Path:
    REPORT_DIR.mkdir(exist_ok=True)
    path = REPORT_DIR / f"agent_eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "chat_model": settings.ollama_model,
        "max_steps": MAX_STEPS,
        "summary": summary,
        "results": results,
    }
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings()
    proc = log = None
    results: list[dict] = []
    try:
        missing = missing_ollama_models([settings.ollama_model])
        if missing:
            raise EvalError(f"Ollama model(s) missing: {', '.join(missing)} (ollama pull ...)")
        if server_is_up():
            print("using the backend that is already running on port 8000")
        else:
            print("starting the backend ...")
            proc, log = start_server()
            print("backend is up")
        with httpx.Client(base_url=BASE, timeout=300) as client:
            headers = login(client)
            check_tools(client, headers)
            results = run_all(client, headers)
    except EvalError as exc:
        print("SETUP PROBLEM:", exc)
        return 1
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log is not None:
            log.close()

    summary = summarize_agent(results)
    path = save_report(summary, results, settings)
    print("\n===== SUMMARY =====")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("report saved:", path)
    ok, reasons = verdict_agent(summary)
    for reason in reasons:
        print("reason:", reason)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())