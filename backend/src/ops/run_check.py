"""Phase 17: one command that checks the whole OmniGen stack.

Run from omnigen\\backend:  python -m src.ops.run_check

REQUIRED services must answer, or the result is FAIL.
OPTIONAL services (ComfyUI, frontend, Prometheus, Grafana) show SKIP when they are not running.
Nothing here changes any data. It only sends GET requests.
"""

import sys
import time

import httpx

TIMEOUT_SECONDS = 4.0

# (name, url, required)
CHECKS = [
    ("backend health", "http://127.0.0.1:8000/api/v1/health", True),
    ("PostgreSQL (via backend)", "http://127.0.0.1:8000/api/v1/health/db", True),
    ("Redis (via backend)", "http://127.0.0.1:8000/api/v1/health/redis", True),
    ("metrics endpoint", "http://127.0.0.1:8000/metrics", True),
    ("Ollama", "http://127.0.0.1:11434/api/tags", True),
    ("ComfyUI", "http://127.0.0.1:8188/system_stats", False),
    ("frontend", "http://localhost:3000", False),
    ("Prometheus", "http://127.0.0.1:9090/-/ready", False),
    ("Grafana", "http://127.0.0.1:3001/api/health", False),
]


def run_one(client: httpx.Client, name: str, url: str, required: bool) -> bool:
    """Prints one line. Returns False only when a REQUIRED check fails."""
    started = time.perf_counter()
    try:
        response = client.get(url)
        elapsed = round((time.perf_counter() - started) * 1000)
        if response.status_code == 200:
            print(f"PASS  {name:<28} {elapsed} ms")
            return True
        detail = f"HTTP {response.status_code}"
    except Exception as exc:
        # Only the error class name: no URLs or messages
        detail = type(exc).__name__

    if required:
        print(f"FAIL  {name:<28} {detail}")
        return False
    print(f"SKIP  {name:<28} {detail} (optional)")
    return True


def main() -> int:
    print("OmniGen stack check")
    print("-" * 50)
    all_required_ok = True
    with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
        for name, url, required in CHECKS:
            if not run_one(client, name, url, required):
                all_required_ok = False
    print("-" * 50)
    print("RESULT: PASS" if all_required_ok else "RESULT: FAIL")
    return 0 if all_required_ok else 1


if __name__ == "__main__":
    sys.exit(main())