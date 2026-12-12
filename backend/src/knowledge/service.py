"""Extraction jobs (Phase 32B): read a user's memories or one document, save the facts.

One job runs at a time (CPU-only laptop). Job state is kept in memory: after a server
restart just start the extraction again; saved facts are never duplicated.
"""

import asyncio
import json
import logging

from sqlalchemy import select

from src.core.exceptions import (
    BadRequestError,
    ConflictError,
    NotFoundError,
    OmniGenError,
)
from src.db import session as db_session
from src.knowledge import store
from src.knowledge.extractor import FactExtractor
from src.models.memory import Memory
from src.rag import store as rag_store
from src.security.screening import screen_document_text, screen_memory_text

logger = logging.getLogger("omnigen.knowledge")

# One run reads at most this many passages; the job reports where to continue
MAX_PASSAGES = 20
MAX_PASSAGE_CHARS = 1500

# Last job of each user
_jobs: dict[int, dict] = {}


def reset_jobs() -> None:
    """Used by tests."""
    _jobs.clear()


def cancel_job(user_id: int) -> None:
    """Stop this user's running job: nothing more is saved."""
    job = _jobs.get(user_id)
    if job and job["status"] == "running":
        job["cancelled"] = True


def job_status(user_id: int) -> dict:
    return dict(_jobs.get(user_id) or _new_job("idle"))


def _new_job(status: str, **fields) -> dict:
    job = {
        "status": status,
        "source_type": None,
        "source_id": None,
        "total": 0,
        "done": 0,
        "added": 0,
        "skipped": 0,
        "failed": 0,
        "next_offset": None,
        "message": "",
    }
    job.update(fields)
    return job


def _memory_passages(user_id: int) -> list[tuple[str, str]]:
    with db_session.SessionLocal() as db:
        rows = db.execute(
            select(Memory.id, Memory.content)
            .where(Memory.user_id == user_id)
            .order_by(Memory.id)
        ).all()
        return [(str(row.id), row.content) for row in rows]


def _document_passages(user_id: int, doc_id: str) -> list[tuple[str, str]]:
    meta = rag_store.read_meta(user_id, doc_id)  # NotFoundError for other users
    if meta.get("status") != "ready":
        raise BadRequestError("The document is not ready yet")
    path = rag_store._doc_dir(user_id, doc_id) / "chunks.json"
    try:
        chunks = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise NotFoundError("Document text not found. Delete it and upload again.")
    return [(doc_id, chunk["text"]) for chunk in chunks]


async def start_job(
    user_id: int, source_type: str, source_id: str | None, offset: int
) -> list[tuple[str, str]]:
    """Check the request and reserve the single job slot. Returns the passages to read."""
    if any(job["status"] == "running" for job in _jobs.values()):
        raise ConflictError("Another extraction is running. Wait for it to finish.")
    previous = _jobs.get(user_id)
    # Reserve before the first await, so two requests cannot both start
    _jobs[user_id] = _new_job("running", source_type=source_type, source_id=source_id)
    try:
        if source_type == store.SOURCE_DOCUMENT:
            if not source_id:
                raise BadRequestError("source_id (the document id) is required")
            passages = await asyncio.to_thread(_document_passages, user_id, source_id)
        else:
            passages = await asyncio.to_thread(_memory_passages, user_id)
            if source_id:
                passages = [p for p in passages if p[0] == source_id]
                if not passages:
                    raise NotFoundError("Memory not found")
        total = len(passages)
        passages = passages[offset : offset + MAX_PASSAGES]
        if not passages:
            raise BadRequestError("There is nothing to extract")
    except BaseException:
        if previous is None:
            _jobs.pop(user_id, None)
        else:
            _jobs[user_id] = previous
        raise
    end = offset + len(passages)
    _jobs[user_id].update(
        offset=offset,
        total=len(passages),
        next_offset=end if end < total else None,
    )
    return passages


async def run_job(
    user_id: int,
    source_type: str,
    passages: list[tuple[str, str]],
    extractor: FactExtractor,
) -> None:
    """Runs in the background. Never raises: the outcome is stored in the job."""
    job = _jobs[user_id]
    from_memory = source_type == store.SOURCE_MEMORY
    screen = screen_memory_text if from_memory else screen_document_text
    stopped = False
    try:
        for source_id, text in passages:
            if job.get("cancelled"):
                job["message"] = "Stopped: your graph data was deleted"
                job["next_offset"] = None
                stopped = True
                break
            text = text[:MAX_PASSAGE_CHARS]
            try:
                # Phase 26: a passage that looks like instructions is not sent to the model
                if screen(text) != text:
                    job["skipped"] += 1
                else:
                    facts = await extractor.extract(text, allow_self=from_memory)
                    job["added"] += await asyncio.to_thread(
                        store.save_facts,
                        user_id,
                        source_type,
                        source_id,
                        text,
                        facts,
                        lambda: job.get("cancelled", False),
                    )
            except OmniGenError as exc:
                job["message"] = exc.message
                job["failed"] += 1
                # Ollama down: the other passages would fail the same way.
                # Continue from this passage next time, so none is lost.
                job["next_offset"] = job["offset"] + job["done"]
                stopped = True
                break
            except Exception:
                logger.exception("Extraction failed for one passage")
                job["failed"] += 1
            job["done"] += 1
        job["status"] = "failed" if stopped else "finished"
    except BaseException:
        job["status"] = "failed"
        raise
    finally:
        if job["status"] == "running":
            job["status"] = "failed"
    logger.info(
        "Extraction %s: user=%s passages=%d/%d added=%d skipped=%d failed=%d",
        job["status"], user_id, job["done"], job["total"],
        job["added"], job["skipped"], job["failed"],
    )