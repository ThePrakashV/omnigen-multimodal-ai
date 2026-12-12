"""Runs one experiment (Phase 35B): repeats, statistics, behaviour tests, fingerprint."""

import asyncio
import hashlib
import json
import statistics
import threading
import time

from src.agents.graph import AgentEngine
from src.core.exceptions import OmniGenError
from src.llm.base import LLMProvider
from src.simulation.limits import Budget, Stopped
from src.simulation.spec import SIMULATED_NOTE, Agent, Experiment
from src.simulation.worlds import WORLDS

AGENT_TOOLS = ["calculator", "current_time"]


def summarise(runs: list[dict]) -> dict:
    """Median, lowest and highest of every metric over the repeats."""
    return {
        name: {
            "median": round(statistics.median(r["metrics"][name] for r in runs), 6),
            "min": round(min(r["metrics"][name] for r in runs), 6),
            "max": round(max(r["metrics"][name] for r in runs), 6),
        }
        for name in runs[0]["metrics"]
    }


def check_expectations(experiment: Experiment, summary: dict) -> list[dict]:
    checks = []
    for item in experiment.expect:
        actual = summary[item.metric]["median"]
        passed = actual >= item.value if item.op == ">=" else actual <= item.value
        checks.append({**item.model_dump(), "actual": actual, "passed": passed})
    return checks


def _result(experiment: Experiment, runs: list[dict], series: dict, table: list,
            repeatable: bool) -> dict:
    summary = summarise(runs)
    fingerprint = ""
    if repeatable:
        text = json.dumps([runs, series], sort_keys=True)
        fingerprint = hashlib.sha256(text.encode()).hexdigest()[:16]
    return {
        "note": SIMULATED_NOTE,
        "summary": summary,
        "runs": runs,
        "series": series,
        "table": table,
        "checks": check_expectations(experiment, summary),
        "fingerprint": fingerprint,
    }


def run_world(experiment: Experiment, cancel: threading.Event) -> dict:
    """Blocking. The limits cover all repeats together. Raises Stopped."""
    budget = Budget(experiment.limits, cancel)
    world = WORLDS[experiment.scenario.kind]
    runs, series, table = [], {}, []
    for index in range(experiment.repeats):
        budget.check()
        seed = experiment.seed + index
        metrics, one_series, one_table = world(experiment.scenario, seed, budget)
        runs.append({"seed": seed, "metrics": {k: round(v, 6) for k, v in metrics.items()}})
        if index == 0:
            series, table = one_series, one_table
    return _result(experiment, runs, series, table, repeatable=True)


async def run_agent(experiment: Experiment, engine: AgentEngine, provider: LLMProvider,
                    embedder, user_id: int) -> dict:
    """Language models do not repeat exactly, so there is no fingerprint."""
    scenario: Agent = experiment.scenario
    names = [n for n in AGENT_TOOLS if n in engine.tools]

    async def quiet(frame: dict) -> None:
        return None

    async def ask_all() -> tuple[list[dict], list[dict]]:
        runs, table = [], []
        for repeat in range(experiment.repeats):
            passed, used, seconds = [], [], []
            for number, item in enumerate(scenario.questions, start=1):
                started = time.perf_counter()
                answer, tools = "", []
                try:
                    response = await engine.run(
                        user_id=user_id, question=item.question, provider=provider,
                        model=None, embedder=embedder, emit=quiet, max_steps=3,
                        tool_names=names,
                    )
                    answer, tools = response.answer, [s.tool for s in response.steps]
                except OmniGenError as exc:
                    answer = f"ERROR: {exc.message}"
                took = time.perf_counter() - started
                good = (not answer.startswith("ERROR:")
                        and item.expected.casefold() in answer.casefold())
                passed.append(good)
                if item.expect_tool:
                    used.append(item.expect_tool in tools)
                seconds.append(took)
                table.append({"repeat": repeat + 1, "question": number, "passed": int(good),
                              "tool_steps": len(tools), "seconds": round(took, 2),
                              "answer": answer[:200]})
            runs.append({"seed": repeat + 1, "metrics": {
                "pass_rate": sum(passed) / len(passed),
                "tool_rate": sum(used) / len(used) if used else 1.0,
                "mean_seconds": round(statistics.mean(seconds), 3),
            }})
        return runs, table

    try:
        runs, table = await asyncio.wait_for(ask_all(), timeout=experiment.limits.max_seconds)
    except asyncio.TimeoutError:
        raise Stopped("Time limit reached")
    series = {"label": "Pass rate per repeat",
              "points": [r["metrics"]["pass_rate"] for r in runs]}
    return _result(experiment, runs, series, table, repeatable=False)