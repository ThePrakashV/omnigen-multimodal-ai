"""Model Registry (Phase 34). Sync code; async callers use asyncio.to_thread.

A version is a COPY of a DL Studio export (model.pt, model.onnx, meta.json), so deleting
the export does not remove the registered model. The SHA-256 of every file is stored and
checked again before a download and before a version goes to production. Nothing here
loads a model: files are only copied, hashed and sent.

Every function takes user_id and only ever touches that user's rows and folders.
"""

import hashlib
import json
import logging
import math
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import delete, func, select

from src.core.exceptions import BadRequestError, ConflictError, NotFoundError
from src.db import session as db_session
from src.models.model_registry import ModelVersion, RegisteredModel

logger = logging.getLogger("omnigen.model_registry")

STAGES = ("none", "staging", "production", "archived")
MAX_MODELS_PER_USER = 30
MAX_VERSIONS_PER_MODEL = 20
# download kind -> (file name, media type). Same names as the DL Studio export.
FILES = {
    "weights": ("model.pt", "application/octet-stream"),
    "onnx": ("model.onnx", "application/octet-stream"),
    "meta": ("meta.json", "application/json"),
}
_FOLDER = re.compile(r"[0-9a-f]{32}")

# One server process: one change at a time keeps version numbers and "one production" right
_lock = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _numbers(metrics: object) -> dict[str, float]:
    if not isinstance(metrics, dict):
        return {}
    return {
        str(key): float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    }


def _onnx_passed(meta: dict) -> bool:
    onnx = meta.get("onnx") or {}
    return bool(onnx.get("available") and (onnx.get("verification") or {}).get("passed"))


def _version(row: ModelVersion) -> dict:
    return {
        "version": row.version,
        "stage": row.stage,
        "job_id": row.job_id,
        "arch": row.arch,
        "dataset": row.dataset,
        "metrics": row.metrics,
        "onnx_passed": row.onnx_passed,
        "files": {
            kind: (row.files.get(name) or {}).get("size") for kind, (name, _media) in FILES.items()
        },
        "onnx_sha256": (row.files.get(FILES["onnx"][0]) or {}).get("sha256"),
        "note": row.note,
        "created_at": row.created_at,
        "stage_changed_at": row.stage_changed_at,
    }


def _model(db, row: RegisteredModel) -> dict:
    versions = db.scalars(
        select(ModelVersion)
        .where(ModelVersion.model_id == row.id)
        .order_by(ModelVersion.version.desc())
    ).all()
    return {
        "id": row.id,
        "name": row.name,
        "description": row.description,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
        "versions": [_version(v) for v in versions],
    }


def _own_model(db, user_id: int, model_id: int) -> RegisteredModel:
    row = db.get(RegisteredModel, model_id)
    if row is None or row.user_id != user_id:
        raise NotFoundError("Model not found")
    return row


def _own_version(db, user_id: int, model_id: int, version: int) -> ModelVersion:
    _own_model(db, user_id, model_id)
    row = db.scalar(
        select(ModelVersion).where(
            ModelVersion.model_id == model_id, ModelVersion.version == version
        )
    )
    if row is None:
        raise NotFoundError("Model version not found")
    return row


class ModelRegistry:
    """root: the folder of the registered files. exports: the DL Studio ExportStore."""

    def __init__(self, root: Path, exports=None) -> None:
        self.root = Path(root)
        self.exports = exports

    def _dir(self, user_id: int, folder: str) -> Path:
        if not _FOLDER.fullmatch(folder):
            raise NotFoundError("Model files not found")
        return self.root / str(int(user_id)) / folder

    def _remove(self, user_id: int, folders: list[str]) -> None:
        for folder in folders:
            shutil.rmtree(self._dir(user_id, folder), ignore_errors=True)

    # ---------- reading ----------

    def available_exports(self, user_id: int) -> list[dict]:
        """The DL Studio exports of this user, newest first. A broken one is skipped."""
        folder = self.exports.root / str(int(user_id))
        if not folder.is_dir():
            return []
        items = []
        for path in folder.iterdir():
            try:
                meta = self.exports.info(user_id, path.name)
                items.append(
                    {
                        "job_id": path.name,
                        "created_at": float(meta.get("created_at") or 0),
                        "arch": str((meta.get("spec") or {}).get("arch", "")),
                        "dataset": str((meta.get("dataset") or {}).get("name", "")),
                        "metrics": _numbers(meta.get("metrics")),
                        "onnx_passed": _onnx_passed(meta),
                    }
                )
            except (NotFoundError, OSError, ValueError, TypeError, AttributeError):
                continue
        return sorted(items, key=lambda item: item["created_at"], reverse=True)

    def list_models(self, user_id: int) -> list[dict]:
        with db_session.SessionLocal() as db:
            rows = db.scalars(
                select(RegisteredModel)
                .where(RegisteredModel.user_id == user_id)
                .order_by(RegisteredModel.updated_at.desc(), RegisteredModel.id.desc())
            ).all()
            return [_model(db, row) for row in rows]

    def get_model(self, user_id: int, model_id: int) -> dict:
        with db_session.SessionLocal() as db:
            return _model(db, _own_model(db, user_id, model_id))

    # ---------- register ----------

    def _copy_export(self, user_id: int, job_id: str, target: Path) -> tuple[dict, dict]:
        """Copy the export files. Returns (meta, file name -> sha256 and size)."""
        # The export lock: a new export of the same job cannot change the files mid-copy
        with self.exports._lock:
            meta = self.exports.info(user_id, job_id)
            target.mkdir(parents=True)
            files = {}
            for kind, (name, _media) in FILES.items():
                try:
                    source, _type, _download = self.exports.file(user_id, job_id, kind)
                except NotFoundError:
                    if kind == "onnx":  # the ONNX export of this job failed
                        continue
                    raise
                shutil.copyfile(source, target / name)
                files[name] = {
                    "sha256": _sha256(target / name),
                    "size": (target / name).stat().st_size,
                }
        return meta, files

    def register(
        self, user_id: int, job_id: str, name: str, description: str = "", note: str = ""
    ) -> dict:
        """A new model, or a new version of the model that already has this name."""
        folder = uuid.uuid4().hex
        target = self._dir(user_id, folder)
        with _lock:
            try:
                meta, files = self._copy_export(user_id, job_id, target)
                with db_session.SessionLocal() as db:
                    model = db.scalar(
                        select(RegisteredModel).where(
                            RegisteredModel.user_id == user_id, RegisteredModel.name == name
                        )
                    )
                    if model is None:
                        count = db.scalar(
                            select(func.count())
                            .select_from(RegisteredModel)
                            .where(RegisteredModel.user_id == user_id)
                        )
                        if count >= MAX_MODELS_PER_USER:
                            raise BadRequestError(
                                f"You already have {MAX_MODELS_PER_USER} models. Delete one first"
                            )
                        model = RegisteredModel(
                            user_id=user_id, name=name, description=description, next_version=1
                        )
                        db.add(model)
                        db.flush()
                    existing = db.scalars(
                        select(ModelVersion).where(ModelVersion.model_id == model.id)
                    ).all()
                    weights = files[FILES["weights"][0]]["sha256"]
                    for old in existing:
                        if (old.files.get(FILES["weights"][0]) or {}).get("sha256") == weights:
                            raise ConflictError(
                                f"These weights are already version {old.version} of this model"
                            )
                    if len(existing) >= MAX_VERSIONS_PER_MODEL:
                        raise BadRequestError(
                            f"A model can have {MAX_VERSIONS_PER_MODEL} versions. Delete one first"
                        )
                    db.add(
                        ModelVersion(
                            model_id=model.id,
                            user_id=user_id,
                            version=model.next_version,
                            job_id=job_id,
                            folder=folder,
                            arch=str((meta.get("spec") or {}).get("arch", ""))[:30],
                            dataset=str((meta.get("dataset") or {}).get("name", ""))[:200],
                            metrics=_numbers(meta.get("metrics")),
                            files=files,
                            onnx_passed=_onnx_passed(meta) and FILES["onnx"][0] in files,
                            note=note,
                        )
                    )
                    model.next_version += 1
                    model.updated_at = _now()
                    db.commit()
                    return _model(db, model)
            except BaseException:
                shutil.rmtree(target, ignore_errors=True)
                raise

    # ---------- changes ----------

    def set_description(self, user_id: int, model_id: int, description: str) -> dict:
        with db_session.SessionLocal() as db:
            model = _own_model(db, user_id, model_id)
            model.description, model.updated_at = description, _now()
            db.commit()
            return _model(db, model)

    def _integrity(self, user_id: int, row: ModelVersion) -> dict[str, bool]:
        """file name -> True when the file is still exactly what was registered."""
        folder = self._dir(user_id, row.folder)
        return {
            name: (folder / name).is_file() and _sha256(folder / name) == info["sha256"]
            for name, info in row.files.items()
        }

    def verify(self, user_id: int, model_id: int, version: int) -> dict:
        with db_session.SessionLocal() as db:
            result = self._integrity(user_id, _own_version(db, user_id, model_id, version))
        return {"ok": bool(result) and all(result.values()), "files": result}

    def set_stage(self, user_id: int, model_id: int, version: int, stage: str) -> dict:
        """Production: needs a passed ONNX check and unchanged files. The old one is archived."""
        if stage not in STAGES:
            raise BadRequestError(f"Stage must be one of: {', '.join(STAGES)}")
        with _lock, db_session.SessionLocal() as db:
            row = _own_version(db, user_id, model_id, version)
            if stage == "production":
                if not row.onnx_passed:
                    raise ConflictError(
                        "This version did not pass the ONNX check, so it cannot go to production"
                    )
                if not all(self._integrity(user_id, row).values()):
                    raise ConflictError("The files of this version were changed or are missing")
                others = db.scalars(
                    select(ModelVersion).where(
                        ModelVersion.model_id == model_id,
                        ModelVersion.stage == "production",
                        ModelVersion.version != version,
                    )
                ).all()
                for other in others:
                    other.stage, other.stage_changed_at = "archived", _now()
            if row.stage != stage:
                row.stage, row.stage_changed_at = stage, _now()
            model = _own_model(db, user_id, model_id)
            model.updated_at = _now()
            db.commit()
            return _model(db, model)

    def delete_version(self, user_id: int, model_id: int, version: int) -> None:
        with _lock, db_session.SessionLocal() as db:
            row = _own_version(db, user_id, model_id, version)
            if row.stage == "production":
                raise ConflictError("Move this version out of production before you delete it")
            folder = row.folder
            db.delete(row)
            db.commit()
        self._remove(user_id, [folder])

    def delete_model(self, user_id: int, model_id: int) -> None:
        with _lock, db_session.SessionLocal() as db:
            model = _own_model(db, user_id, model_id)
            versions = db.scalars(
                select(ModelVersion).where(ModelVersion.model_id == model_id)
            ).all()
            if any(v.stage == "production" for v in versions):
                raise ConflictError("This model has a production version. Change its stage first")
            folders = [v.folder for v in versions]
            for row in versions:
                db.delete(row)
            db.delete(model)
            db.commit()
        self._remove(user_id, folders)

    # ---------- download ----------

    def file(self, user_id: int, model_id: int, version: int, kind: str) -> tuple[Path, str, str]:
        """(path, media type, download name). The checksum is checked first."""
        if kind not in FILES:
            raise NotFoundError("Model files not found")
        name, media = FILES[kind]
        with db_session.SessionLocal() as db:
            row = _own_version(db, user_id, model_id, version)
            expected = (row.files.get(name) or {}).get("sha256")
            path = self._dir(user_id, row.folder) / name
        if expected is None or not path.is_file():
            raise NotFoundError("Model files not found")
        if _sha256(path) != expected:
            logger.warning("Registry file changed on disk: model %s version %s", model_id, version)
            raise ConflictError("This file was changed after it was registered")
        return path, media, f"omnigen-model{model_id}-v{version}-{name}"

    # ---------- privacy ----------

    def export_all(self, user_id: int) -> list[dict]:
        """Rows only (JSON-safe), no files."""
        return json.loads(json.dumps(self.list_models(user_id), default=str))

    def delete_all(self, user_id: int) -> int:
        """Delete every model of this user, production too. Returns the number of models."""
        with _lock, db_session.SessionLocal() as db:
            folders = list(
                db.scalars(select(ModelVersion.folder).where(ModelVersion.user_id == user_id))
            )
            db.execute(delete(ModelVersion).where(ModelVersion.user_id == user_id))
            count = db.execute(
                delete(RegisteredModel).where(RegisteredModel.user_id == user_id)
            ).rowcount
            db.commit()
        self._remove(user_id, folders)
        return count


def get_registry() -> ModelRegistry:
    """FastAPI dependency. The export store is imported lazily because of torch."""
    from src.core.config import get_settings
    from src.dl_studio.export import get_export_store

    return ModelRegistry(Path(get_settings().dl_data_dir) / "registry", get_export_store())