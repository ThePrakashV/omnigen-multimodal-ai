"""Log the Phase 14 evaluation reports into MLflow (Phase 15A).

Run from D:\\project\\omnigen\\backend with the venv active:
    python -m src.mlops.log_reports

Safe to run many times: a report that is already logged is skipped.
Prints RESULT: PASS or FAIL.
"""

import sys

from mlflow import MlflowClient

from src.mlops.tracking import (
    EXPERIMENT_NAME,
    MLRUNS_DIR,
    REPORT_DIR,
    log_reports,
    open_store,
)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("reports folder:", REPORT_DIR)
    result = log_reports(REPORT_DIR, MLRUNS_DIR)
    for name in result["logged"]:
        print("LOGGED :", name)
    for name in result["skipped"]:
        print("SKIPPED:", name, "(already in MLflow)")
    for name, reason in result["failed"]:
        print("FAILED :", name, "-", reason)

    reports_found = len(result["logged"]) + len(result["skipped"]) + len(result["failed"])
    if reports_found == 0:
        print("reason: no report files found in eval_reports (run the Phase 14 evaluations first)")
        print("RESULT: FAIL")
        return 1

    client, experiment_id = open_store(MLRUNS_DIR)
    runs = client.search_runs([experiment_id], max_results=1000)
    print(f"experiment '{EXPERIMENT_NAME}' now has {len(runs)} run(s)")
    for run in runs[:5]:
        metrics = {k: round(v, 3) for k, v in run.data.metrics.items() if k.endswith("accuracy")}
        print(" ", run.info.run_name, metrics)

    ok = not result["failed"] and len(runs) >= len(result["logged"]) + len(result["skipped"])
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())