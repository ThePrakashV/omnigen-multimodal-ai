"""Small helpers that talk to Ollama directly and time it (Phase 25).

Used only by the research scripts, never by the running app.
"""

import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx

from src.core.config import get_settings

BACKEND = Path(__file__).resolve().parents[2]
# Not eval_reports: src.mlops.log_reports only understands the Phase 14 reports there
REPORT_DIR = BACKEND / "research_reports"
MLFLOW_EXPERIMENT = "omnigen-research"


class BenchError(Exception):
    """A problem with the setup (Ollama not running, model missing)."""


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    timeout = httpx.Timeout(connect=5.0, read=600.0, write=30.0, pool=5.0)
    return httpx.Client(
        base_url=get_settings().ollama_base_url, timeout=timeout, transport=transport
    )


def installed_models(client: httpx.Client) -> list[str]:
    try:
        response = client.get("/api/tags")
        response.raise_for_status()
        return [item.get("name", "") for item in response.json().get("models", [])]
    except (httpx.HTTPError, ValueError):
        raise BenchError("Ollama is not running (start it, then run this again)")


def is_installed(model: str, names: list[str]) -> bool:
    return any(name == model or name == f"{model}:latest" for name in names)


def unload(client: httpx.Client, model: str) -> None:
    """Remove the model from memory, so the next call includes the load time."""
    client.post("/api/generate", json={"model": model, "keep_alive": 0})


def loaded_size_mb(client: httpx.Client, model: str) -> float | None:
    """Memory the loaded model uses, as reported by Ollama. None if it is not reported."""
    try:
        items = client.get("/api/ps").json().get("models", [])
    except (httpx.HTTPError, ValueError):
        return None
    for item in items:
        if item.get("name") in (model, f"{model}:latest") and item.get("size"):
            return round(item["size"] / (1024 * 1024), 1)
    return None


def timed_chat(
    client: httpx.Client, model: str, messages: list[dict], options: dict | None = None
) -> dict:
    """One streamed chat call: answer, seconds to the first token, total seconds, tokens/s.

    temperature 0 and a fixed seed, so two runs can be compared.
    """
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": 0, "seed": 1, "num_predict": 200, **(options or {})},
    }
    started = time.perf_counter()
    first = None
    parts: list[str] = []
    last: dict = {}
    try:
        with client.stream("POST", "/api/chat", json=payload) as response:
            if response.status_code != 200:
                raise BenchError(f"Ollama returned HTTP {response.status_code} for {model}")
            for line in response.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise BenchError(f"Ollama error: {chunk['error']}")
                token = chunk.get("message", {}).get("content", "")
                if token:
                    if first is None:
                        first = time.perf_counter() - started
                    parts.append(token)
                if chunk.get("done"):
                    last = chunk
                    break
    except httpx.HTTPError as exc:
        raise BenchError(f"Ollama call failed: {type(exc).__name__}")
    total = time.perf_counter() - started
    eval_seconds = last.get("eval_duration", 0) / 1e9
    return {
        "answer": "".join(parts),
        "first_token_s": round(first if first is not None else total, 2),
        "total_s": round(total, 2),
        "load_s": round(last.get("load_duration", 0) / 1e9, 2),
        "prompt_tokens": last.get("prompt_eval_count", 0),
        "tokens_per_s": round(last.get("eval_count", 0) / eval_seconds, 1) if eval_seconds else 0.0,
    }


def median_of(runs: list[dict], key: str) -> float:
    return round(statistics.median(run[key] for run in runs), 2)


def save_report(kind: str, data: dict, folder: Path = REPORT_DIR) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{kind}_{datetime.now():%Y%m%d_%H%M%S}.json"
    report = {"created": datetime.now().isoformat(timespec="seconds"), "kind": kind, **data}
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def log_to_mlflow(kind: str, runs: list[tuple[str, dict, dict]], report: Path) -> bool:
    """One MLflow run per (name, params, metrics). A tracking problem never stops a script."""
    try:
        from src.mlops.tracking import MLRUNS_DIR, open_store

        client, experiment_id = open_store(MLRUNS_DIR, MLFLOW_EXPERIMENT)
        for name, params, metrics in runs:
            run = client.create_run(experiment_id, run_name=name, tags={"kind": kind})
            for key, value in params.items():
                client.log_param(run.info.run_id, key, str(value))
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    client.log_metric(run.info.run_id, key, float(value))
            client.log_artifact(run.info.run_id, str(report))
            client.set_terminated(run.info.run_id, status="FINISHED")
        return True
    except Exception as exc:
        print(f"note: MLflow logging skipped ({type(exc).__name__}: {str(exc)[:120]})")
        return False