import json
import logging
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.core.config import get_settings
from src.core.exceptions import NotFoundError
from src.rag.chunker import Chunk

logger = logging.getLogger("omnigen.rag.store")

_DOC_ID_RE = re.compile(r"[0-9a-f]{32}")


@dataclass(frozen=True)
class Hit:
    doc_id: str
    filename: str
    page: int | None
    text: str
    score: float


def _user_dir(user_id: int) -> Path:
    return Path(get_settings().rag_data_dir) / "users" / str(int(user_id))


def _doc_dir(user_id: int, doc_id: str) -> Path:
    # doc_id must be 32 hex characters, so ".." or slashes can never reach the disk
    if not _DOC_ID_RE.fullmatch(doc_id):
        raise NotFoundError("Document not found")
    return _user_dir(user_id) / doc_id


def _write_json(path: Path, data: Any) -> None:
    """Write to a temp file, then replace, so a crash never leaves half a file."""
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise, so inner product equals cosine similarity."""
    array = np.ascontiguousarray(vectors, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


def create_document(
    user_id: int, filename: str, file_type: str, size_bytes: int
) -> dict:
    doc_id = uuid.uuid4().hex
    folder = _user_dir(user_id) / doc_id
    folder.mkdir(parents=True, exist_ok=False)
    meta = {
        "id": doc_id,
        "filename": filename,
        "file_type": file_type,
        "size_bytes": size_bytes,
        "status": "processing",
        "error": None,
        "chunks": 0,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(folder / "meta.json", meta)
    return meta


def read_meta(user_id: int, doc_id: str) -> dict:
    path = _doc_dir(user_id, doc_id) / "meta.json"
    if not path.exists():
        raise NotFoundError("Document not found")
    return _read_json(path)


def update_meta(user_id: int, doc_id: str, **fields: Any) -> dict:
    meta = read_meta(user_id, doc_id)
    meta.update(fields)
    _write_json(_doc_dir(user_id, doc_id) / "meta.json", meta)
    return meta


def list_documents(user_id: int) -> list[dict]:
    base = _user_dir(user_id)
    if not base.exists():
        return []
    items: list[dict] = []
    for folder in base.iterdir():
        meta_path = folder / "meta.json"
        if not folder.is_dir() or not _DOC_ID_RE.fullmatch(folder.name):
            continue
        try:
            items.append(_read_json(meta_path))
        except (OSError, ValueError):
            logger.warning("Skipping unreadable document folder: %s", folder.name)
    items.sort(key=lambda m: m.get("created_at", ""), reverse=True)
    return items


def count_documents(user_id: int) -> int:
    return len(list_documents(user_id))


def delete_document(user_id: int, doc_id: str) -> None:
    folder = _doc_dir(user_id, doc_id)
    if not folder.exists():
        raise NotFoundError("Document not found")
    shutil.rmtree(folder)


def save_index(
    user_id: int, doc_id: str, chunks: list[Chunk], vectors: np.ndarray
) -> None:
    folder = _doc_dir(user_id, doc_id)
    normalized = _normalize(vectors)
    index = faiss.IndexFlatIP(normalized.shape[1])
    index.add(normalized)
    faiss.write_index(index, str(folder / "index.faiss"))
    _write_json(
        folder / "chunks.json",
        [{"text": c.text, "page": c.page} for c in chunks],
    )


def search(
    user_id: int,
    query_vector: np.ndarray,
    doc_ids: set[str] | None,
    top_k: int,
) -> list[Hit]:
    """Search every ready document of this user (or only doc_ids) and merge by score."""
    query = _normalize(query_vector)
    hits: list[Hit] = []

    for meta in list_documents(user_id):
        if meta.get("status") != "ready":
            continue
        if doc_ids is not None and meta["id"] not in doc_ids:
            continue
        folder = _doc_dir(user_id, meta["id"])
        try:
            index = faiss.read_index(str(folder / "index.faiss"))
            chunks = _read_json(folder / "chunks.json")
        except Exception:
            logger.warning("Could not load index for document %s", meta["id"], exc_info=True)
            continue
        if index.d != query.shape[1]:
            logger.warning(
                "Skipping %s: vector size %d does not match query size %d "
                "(embedding model changed? delete and re-upload)",
                meta["id"], index.d, query.shape[1],
            )
            continue
        k = min(top_k, index.ntotal)
        if k == 0:
            continue
        scores, ids = index.search(query, k)
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            chunk = chunks[int(idx)]
            hits.append(
                Hit(
                    doc_id=meta["id"],
                    filename=meta["filename"],
                    page=chunk.get("page"),
                    text=chunk["text"],
                    score=float(score),
                )
            )

    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:top_k]