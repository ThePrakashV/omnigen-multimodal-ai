import asyncio
import logging
import re

from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile

from src.api.deps import get_current_user
from src.core.config import get_settings
from src.core.exceptions import BadRequestError, ConflictError
from src.knowledge import store as kg_store
from src.models.user import User
from src.rag import service, store
from src.rag.embedder import Embedder, get_embedder
from src.rag.extractor import check_signature, detect_type
from src.schemas.rag import DocumentRead

logger = logging.getLogger("omnigen.documents")

router = APIRouter(
    prefix="/documents", tags=["Documents"], dependencies=[Depends(get_current_user)]
)

_MAX_NAME_LENGTH = 150


def _clean_filename(raw: str | None) -> str:
    """Keep only the file name (no folders) and drop control characters."""
    name = (raw or "").replace("\\", "/").split("/")[-1]
    return re.sub(r"[\x00-\x1f\x7f]", "", name).strip()


async def _read_limited(file: UploadFile, limit: int) -> bytes:
    """Read the upload in 1 MB steps and stop as soon as the limit is crossed."""
    parts: list[bytes] = []
    total = 0
    while True:
        part = await file.read(1024 * 1024)
        if not part:
            break
        total += len(part)
        if total > limit:
            raise BadRequestError(f"File is too large (limit {limit:,} bytes)")
        parts.append(part)
    return b"".join(parts)


@router.post("", response_model=DocumentRead, status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    embedder: Embedder = Depends(get_embedder),
) -> dict:
    """Accept a document, answer 202 at once, process it in the background.

    Progress arrives as doc_status frames on the WebSocket.
    """
    settings = get_settings()

    name = _clean_filename(file.filename)
    file_type = detect_type(name)
    data = await _read_limited(file, settings.rag_max_upload_bytes)
    if not data:
        raise BadRequestError("The file is empty")
    check_signature(data, file_type)

    if service.is_busy():
        raise ConflictError("Another document is still being processed. Wait for it to finish.")
    if store.count_documents(current_user.id) >= settings.rag_max_documents_per_user:
        raise BadRequestError(
            f"Document limit reached ({settings.rag_max_documents_per_user}). Delete one first."
        )

    # No await between create and mark_active, so the list endpoint never sees a gap
    meta = store.create_document(
        current_user.id, name[:_MAX_NAME_LENGTH], file_type, len(data)
    )
    service.mark_active(meta["id"])
    background_tasks.add_task(
        service.process_document,
        current_user.id,
        meta["id"],
        meta["filename"],
        file_type,
        data,
        embedder,
    )
    logger.info("Document accepted: user=%s doc=%s type=%s", current_user.id, meta["id"], file_type)
    return meta


@router.get("", response_model=list[DocumentRead])
async def list_documents(current_user: User = Depends(get_current_user)) -> list[dict]:
    return service.list_documents(current_user.id)


@router.get("/{doc_id}", response_model=DocumentRead)
async def get_document(
    doc_id: str, current_user: User = Depends(get_current_user)
) -> dict:
    return service.get_document(current_user.id, doc_id)


@router.delete("/{doc_id}", status_code=204)
async def delete_document(
    doc_id: str, current_user: User = Depends(get_current_user)
) -> None:
    if service.is_active(doc_id):
        raise ConflictError("Document is still being processed")
    store.delete_document(current_user.id, doc_id)
    # Phase 32: forget the facts that came from this document
    await asyncio.to_thread(
        kg_store.remove_source, current_user.id, kg_store.SOURCE_DOCUMENT, doc_id
    )