import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.security.redaction import install_log_filter

LOG_DIR = Path("logs")


def setup_logging(level: str = "INFO") -> None:
    """Send logs to the console and to logs/omnigen.log (rotating)."""
    LOG_DIR.mkdir(exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        LOG_DIR / "omnigen.log",
        maxBytes=5_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level.upper())
    root.handlers.clear()
    root.addHandler(console_handler)
    root.addHandler(file_handler)

    # Phase 26: hide secrets (tokens, passwords, API keys) in every log line. A filter on
    # the handlers sees all loggers, including uvicorn's access log, where a WebSocket
    # URL carries ?token=... Secrets only: personal data (pii) is not touched in logs.
    install_log_filter()

    # Let uvicorn logs flow through our handlers too
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv_logger = logging.getLogger(name)
        uv_logger.handlers.clear()
        uv_logger.propagate = True

    # File-watcher is very chatty in reload mode: show only warnings/errors
    logging.getLogger("watchfiles").setLevel(logging.WARNING)
    logging.getLogger("watchfiles.main").setLevel(logging.WARNING)