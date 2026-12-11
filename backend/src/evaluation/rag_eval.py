"""Live RAG evaluation (Phase 14A).

Run from D:\\project\\omnigen\\backend with the venv active:
    python -m src.evaluation.rag_eval          (small suite: 2 chunks, easy)
    python -m src.evaluation.rag_eval large    (large suite: 17 chunks, look-alike sections)

Needs: Docker (postgres, redis) healthy and Ollama running with the chat and embedding
models. If no backend is running on port 8000 this script starts one and stops it at the
end. It uploads a small made-up document, asks the golden questions, scores the answers
with the simple metrics of metrics.py, saves a JSON report and prints RESULT: PASS or FAIL.
"""

import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

from src.core.config import get_settings
from src.evaluation.dataset import SUITES
from src.evaluation.metrics import judge_case, summarize, verdict

BACKEND = Path(__file__).resolve().parents[2]
BASE = "http://127.0.0.1:8000/api/v1"
OLLAMA = "http://127.0.0.1:11434"
REPORT_DIR = BACKEND / "eval_reports"
SERVER_LOG = Path(os.environ.get("TEMP", ".")) / "rag_eval_server.log"
READY_WAIT_SECONDS = 240


class EvalError(Exception):
    """A problem with the setup of the evaluation (not a bad score)."""


def server_is_up() -> bool:
    try:
        return httpx.get(f"{BASE}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def missing_ollama_models(needed: list[str]) -> list[str]:
    try:
        tags = httpx.get(f"{OLLAMA}/api/tags", timeout=5).json().get("models", [])
    except (httpx.HTTPError, ValueError):
        raise EvalError("Ollama is not running (start it, then run this again)")
    names = [m.get("name", "") for m in tags]
    return [
        need for need in needed
        if not any(name == need or name.startswith(need + ":") for name in names)
    ]


def start_server() -> tuple[subprocess.Popen, object]:
    log = open(SERVER_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=BACKEND,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    end = time.time() + 120
    while time.time() < end:
        if proc.poll() is not None:
            break
        if server_is_up():
            return proc, log
        time.sleep(1)
    raise EvalError("the backend did not start. Last server log lines:\n" + tail(SERVER_LOG))


def tail(path: Path, lines: int = 15) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "(no server log)"
    return "\n".join(text.splitlines()[-lines:])


def login(client: httpx.Client) -> dict:
    email = f"rag-eval-{random.randint(100000, 999999)}@example.com"
    password = "StrongPass123"
    r = client.post(
        "/auth/register",
        json={"email": email, "full_name": "Rag Eval", "password": password},
    )
    if r.status_code != 201:
        raise EvalError(f"register failed: {r.status_code} {r.text[:200]}")
    r = client.post("/auth/login", data={"username": email, "password": password})
    if r.status_code != 200:
        raise EvalError(f"login failed: {r.status_code} {r.text[:200]}")
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def upload_and_wait(client: httpx.Client, headers: dict, filename: str, text: str) -> str:
    files = {"file": (filename, text.encode("utf-8"), "text/plain")}
    r = client.post("/documents", files=files, headers=headers)
    if r.status_code != 202:
        raise EvalError(f"upload failed: {r.status_code} {r.text[:200]}")
    doc_id = r.json()["id"]
    print(f"document uploaded ({doc_id}), waiting until it is indexed ...")
    end = time.time() + READY_WAIT_SECONDS
    while time.time() < end:
        meta = client.get(f"/documents/{doc_id}", headers=headers).json()
        if meta.get("status") == "ready":
            print(f"document ready: {meta.get('chunks')} chunks")
            return doc_id
        if meta.get("status") == "failed":
            raise EvalError(f"document processing failed: {meta.get('error')}")
        time.sleep(2)
    raise EvalError("the document was not ready in time")


def ask_all(
    client: httpx.Client, headers: dict, doc_id: str, filename: str,
    answerable: list[dict], unanswerable: list[dict],
) -> list[dict]:
    results: list[dict] = []
    for kind, cases in (("answerable", answerable), ("unanswerable", unanswerable)):
        for case in cases:
            started = time.perf_counter()
            answer, sources, error = "", [], None
            try:
                r = client.post(
                    "/rag/ask",
                    json={"question": case["question"], "doc_ids": [doc_id]},
                    headers=headers,
                )
                if r.status_code == 200:
                    body = r.json()
                    answer, sources = body.get("answer", ""), body.get("sources", [])
                else:
                    error = f"HTTP {r.status_code}: {r.text[:200]}"
            except httpx.HTTPError as exc:
                error = f"{type(exc).__name__}"
            elapsed = round(time.perf_counter() - started, 1)
            result = judge_case(case, kind, answer, sources, filename)
            result.update(elapsed_s=elapsed, error=error)
            results.append(result)
            mark = "PASS" if result["passed"] else "FAIL"
            found = result["retrieval_hit"]
            note = "" if found is None else f" retrieval={'hit' if found else 'MISS'}"
            print(f"[{mark}] {case['id']} ({elapsed}s){note} {case['question']}")
            print("        answer:", (answer or error or "")[:170].replace("\n", " "))
    return results


def save_report(
    suite: str, filename: str, summary: dict, results: list[dict], settings
) -> Path:
    REPORT_DIR.mkdir(exist_ok=True)
    path = REPORT_DIR / f"rag_eval_{suite}_{datetime.now():%Y%m%d_%H%M%S}.json"
    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "chat_model": settings.ollama_model,
        "embed_model": settings.ollama_embed_model,
        "top_k": settings.rag_top_k,
        "suite": suite,
        "document": filename,
        "summary": summary,
        "results": results,
    }
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    suite = sys.argv[1] if len(sys.argv) > 1 else "small"
    if suite not in SUITES:
        print(f"Unknown suite '{suite}'. Use: {', '.join(SUITES)}")
        return 1
    filename, text, answerable, unanswerable = SUITES[suite]
    print(f"suite: {suite}")
    settings = get_settings()
    proc = log = None
    results: list[dict] = []
    try:
        missing = missing_ollama_models([settings.ollama_model, settings.ollama_embed_model])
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
            doc_id = upload_and_wait(client, headers, filename, text)
            try:
                results = ask_all(client, headers, doc_id, filename, answerable, unanswerable)
            finally:
                try:
                    client.delete(f"/documents/{doc_id}", headers=headers)
                except httpx.HTTPError:
                    print("note: the test document could not be deleted")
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

    summary = summarize(results)
    path = save_report(suite, filename, summary, results, settings)
    print("\n===== SUMMARY =====")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("report saved:", path)
    ok, reasons = verdict(summary)
    for reason in reasons:
        print("reason:", reason)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())