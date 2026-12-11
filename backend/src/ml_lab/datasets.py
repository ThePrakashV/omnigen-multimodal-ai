"""Dataset storage for the ML Lab (Phase 23A).

One folder per user: <ml_data_dir>/<user_id>/<dataset_id>.csv plus <dataset_id>.json (the
profile and a few facts). The user id comes from the JWT, never from the request, and the
dataset id must be 32 hex characters, so a path can never leave the user's folder.
A dataset that is missing and a dataset of someone else give the same 404.
"""
import json
import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.core.config import get_settings
from src.core.exceptions import ConflictError, NotFoundError
from src.ml_lab.validation import (
    Limits,
    clean_dataset_name,
    parse_csv,
    require_csv_name,
    validate_csv,
)

logger = logging.getLogger("omnigen.ml_lab")

_ID_PATTERN = re.compile(r"[0-9a-f]{32}")


class DatasetStore:
    """Saves validated CSV files. Blocking file work: routes call it with asyncio.to_thread."""

    def __init__(self, data_dir: Path, limits: Limits, max_per_user: int) -> None:
        self._data_dir = Path(data_dir)
        self._limits = limits
        self._max_per_user = max_per_user
        self._lock = threading.Lock()  # count + write must not interleave

    # ---------- helpers ----------

    def _user_dir(self, user_id: int) -> Path:
        return self._data_dir / str(int(user_id))

    @staticmethod
    def _check_id(dataset_id: str) -> None:
        if not isinstance(dataset_id, str) or not _ID_PATTERN.fullmatch(dataset_id):
            raise NotFoundError("Dataset not found")

    @staticmethod
    def _write_atomic(target: Path, data: bytes) -> None:
        temp = target.with_name(target.name + ".tmp")
        temp.write_bytes(data)
        os.replace(temp, target)  # a half-written file is never visible

    def _read_meta(self, user_id: int, dataset_id: str) -> dict:
        self._check_id(dataset_id)
        path = self._user_dir(user_id) / f"{dataset_id}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, NotADirectoryError):
            raise NotFoundError("Dataset not found") from None
        except (OSError, ValueError):
            logger.warning("Unreadable dataset metadata: user=%s id=%s", user_id, dataset_id)
            raise NotFoundError("Dataset not found") from None

    # ---------- public API ----------

    def save(self, user_id: int, filename: str | None, data: bytes) -> dict:
        """Validate, then store. Nothing is written when validation fails."""
        name = clean_dataset_name(filename)
        require_csv_name(name)
        _frame, profile = validate_csv(data, self._limits)

        with self._lock:
            folder = self._user_dir(user_id)
            folder.mkdir(parents=True, exist_ok=True)
            if sum(1 for _ in folder.glob("*.json")) >= self._max_per_user:
                raise ConflictError(
                    f"You already have {self._max_per_user} datasets. Delete one first."
                )
            dataset_id = uuid.uuid4().hex
            now = time.time()
            meta = {
                "id": dataset_id,
                "name": name,
                "created_at": datetime.fromtimestamp(now, timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "created_ts": now,
                "size_bytes": len(data),
                "profile": profile.to_dict(),
            }
            csv_path = folder / f"{dataset_id}.csv"
            self._write_atomic(csv_path, data)
            try:
                self._write_atomic(
                    folder / f"{dataset_id}.json", json.dumps(meta).encode("utf-8")
                )
            except Exception:
                csv_path.unlink(missing_ok=True)  # no orphan file without its metadata
                raise
        logger.info("Dataset saved: user=%s id=%s rows=%s", user_id, dataset_id, profile.rows)
        return meta

    def get(self, user_id: int, dataset_id: str) -> dict:
        return self._read_meta(user_id, dataset_id)

    def list_for_user(self, user_id: int) -> list[dict]:
        """Newest first. A broken metadata file is skipped, never fatal."""
        folder = self._user_dir(user_id)
        if not folder.is_dir():
            return []
        items: list[dict] = []
        for path in folder.glob("*.json"):
            try:
                items.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                logger.warning("Skipping unreadable dataset metadata: user=%s", user_id)
        items.sort(key=lambda item: item.get("created_ts", 0), reverse=True)
        return items

    def load_frame(self, user_id: int, dataset_id: str) -> tuple[dict, pd.DataFrame]:
        """Metadata and the DataFrame (parsed again with the same limits)."""
        meta = self._read_meta(user_id, dataset_id)
        path = self._user_dir(user_id) / f"{dataset_id}.csv"
        try:
            data = path.read_bytes()
        except OSError:
            raise NotFoundError("Dataset not found") from None
        return meta, parse_csv(data, self._limits)

    def delete(self, user_id: int, dataset_id: str) -> None:
        self._read_meta(user_id, dataset_id)  # 404 when missing or not yours
        folder = self._user_dir(user_id)
        for suffix in (".csv", ".json"):
            try:
                (folder / f"{dataset_id}{suffix}").unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not delete dataset file: user=%s id=%s", user_id, dataset_id)


_store: DatasetStore | None = None


def get_dataset_store() -> DatasetStore:
    """FastAPI dependency. One shared store for the whole app."""
    global _store
    if _store is None:
        settings = get_settings()
        _store = DatasetStore(
            Path(settings.ml_data_dir),
            Limits(
                max_bytes=settings.ml_max_upload_bytes,
                max_rows=settings.ml_max_rows,
                max_columns=settings.ml_max_columns,
            ),
            settings.ml_max_datasets_per_user,
        )
    return _store