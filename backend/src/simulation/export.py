"""Takes results to the other labs (Phase 35D).

  CSV  -> the ML Lab (Phase 23); from there the existing bridge reaches the DL Studio (24)
  runs -> MLflow, through the helper of the research scripts (Phase 25)
"""

import csv
import io
import json
import tempfile
from pathlib import Path

from src.core.exceptions import BadRequestError, ServiceUnavailableError
from src.research.ollama_bench import log_to_mlflow


def to_csv(table: list[dict]) -> bytes:
    if not table:
        raise BadRequestError("This simulation has no rows to export")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    for row in table:
        # A model's answer must not become a formula in a spreadsheet
        writer.writerow({
            k: f"'{v}" if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
            for k, v in row.items()
        })
    return out.getvalue().encode("utf-8")


def to_mlflow(run: dict) -> None:
    config, result = run["config"], run["result"]
    params = {k: v for k, v in config["scenario"].items() if k != "questions"}
    rows = [
        (f"{config['name']}-seed{r['seed']}", {**params, "seed": r["seed"]}, r["metrics"])
        for r in result["runs"]
    ]
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "simulation.json"
        report.write_text(json.dumps({"config": config, "summary": result["summary"]}),
                          encoding="utf-8")
        if not log_to_mlflow("simulation", rows, report):
            raise ServiceUnavailableError("MLflow logging failed. See the server log")