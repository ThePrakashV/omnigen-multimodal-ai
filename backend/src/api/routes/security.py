import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Path, Query, UploadFile

from src.api.deps import get_current_user, require_role
from src.assistant import service as assistant_service
from src.core.config import get_settings
from src.core.exceptions import BadRequestError, ForbiddenError, NotFoundError
from src.knowledge import service as kg_service
from src.knowledge import store as kg_store
from src.model_registry.service import ModelRegistry, get_registry
from src.models.user import User
from src.schemas.security import (
    ApprovalList,
    ApprovalRead,
    AuditList,
    AuditRead,
    ConsentState,
    ConsentUpdate,
    EventList,
    PrivacyDeleteResult,
    PrivacyExport,
    SecurityEventRead,
    SecurityStatus,
    VoiceDeleteResult,
    VoiceStatus,
    VoiceVerifyResult,
)
from src.security import store, voice_store, voiceprint
from src.security.ratelimit import SlidingWindowLimiter
from src.security.tool_guard import get_approval_store
from src.simulation import store as simulation_store
from src.simulation.executor import get_simulation_executor
from src.tasks import store as task_store
from src.tasks.engine import get_task_executor
from src.workflows import store as workflow_store
from src.workflows.executor import get_executor
from src.workspaces import store as workspace_store

logger = logging.getLogger("omnigen.security.api")

# Every endpoint needs a logged-in user. Each user only ever sees their own data; the
# /admin/ endpoints need the admin role (the same RBAC as the rest of OmniGen).
router = APIRouter(
    prefix="/security", tags=["Security"], dependencies=[Depends(get_current_user)]
)

ApprovalId = Annotated[str, Path(min_length=1, max_length=64)]
PurposeName = Annotated[str, Path(min_length=1, max_length=40)]
Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0, le=100_000)]

MAX_ENROLL_FILES = 5
# Verification shows a similarity score, so it is limited (a score could be used to probe)
_verify_limiter = SlidingWindowLimiter(10, 60.0)


async def _audit(user_id: int, action: str, target: str = "", detail: str = "") -> None:
    """Write an audit row. A database problem must never break the action itself."""
    try:
        await asyncio.to_thread(store.record_audit, user_id, action, target, detail)
    except Exception:
        logger.warning("Could not write audit row: %s", action, exc_info=True)


# ---------- status ----------

@router.get("/status", response_model=SecurityStatus)
async def security_status(
    current_user: User = Depends(get_current_user),
) -> SecurityStatus:
    """The active security mode and limits, and how many approvals wait for this user."""
    settings = get_settings()
    return SecurityStatus(
        mode=settings.security_mode,
        max_total_chars=settings.security_max_total_chars,
        chat_rate_max=settings.security_chat_rate_max,
        chat_rate_window_seconds=settings.security_chat_rate_window_seconds,
        approval_timeout_seconds=settings.security_approval_timeout_seconds,
        approval_max_pending=settings.security_approval_max_pending,
        pending_approvals=len(get_approval_store().list_pending(current_user.id)),
    )


# ---------- approvals ----------

@router.get("/approvals", response_model=ApprovalList)
async def list_approvals(
    current_user: User = Depends(get_current_user),
) -> ApprovalList:
    """Sensitive tool calls that wait for this user's decision."""
    approvals = get_approval_store()
    return ApprovalList(
        items=[
            ApprovalRead(**approvals.public(item))
            for item in approvals.list_pending(current_user.id)
        ]
    )


def _decide(user_id: int, approval_id: str, approve: bool) -> ApprovalRead:
    approvals = get_approval_store()
    approval = approvals.decide(user_id, approval_id, approve)
    if approval is None:
        # Unknown, already decided, expired, or somebody else's: always the same answer
        raise NotFoundError("Approval not found")
    return ApprovalRead(**approvals.public(approval))


@router.post("/approvals/{approval_id}/approve", response_model=ApprovalRead)
async def approve_tool_call(
    approval_id: ApprovalId, current_user: User = Depends(get_current_user)
) -> ApprovalRead:
    result = _decide(current_user.id, approval_id, True)
    await _audit(current_user.id, "tool_approved", result.tool)
    return result


@router.post("/approvals/{approval_id}/deny", response_model=ApprovalRead)
async def deny_tool_call(
    approval_id: ApprovalId, current_user: User = Depends(get_current_user)
) -> ApprovalRead:
    result = _decide(current_user.id, approval_id, False)
    await _audit(current_user.id, "tool_denied", result.tool)
    return result


# ---------- my events and my audit trail ----------

@router.get("/events", response_model=EventList)
async def my_events(
    limit: Limit = 50,
    offset: Offset = 0,
    current_user: User = Depends(get_current_user),
) -> EventList:
    """Security findings about my own requests, newest first."""
    rows = await asyncio.to_thread(store.list_events, current_user.id, limit, offset)
    total = await asyncio.to_thread(store.count_events, current_user.id)
    return EventList(items=[SecurityEventRead(**row) for row in rows], total=total)


@router.get("/audit", response_model=AuditList)
async def my_audit(
    limit: Limit = 50,
    offset: Offset = 0,
    current_user: User = Depends(get_current_user),
) -> AuditList:
    """What I did (approvals, consent changes, data deletion), newest first."""
    rows = await asyncio.to_thread(store.list_audit, current_user.id, limit, offset)
    return AuditList(items=[AuditRead(**row) for row in rows])


# ---------- consent ----------

@router.get("/consents", response_model=ConsentState)
async def my_consents(current_user: User = Depends(get_current_user)) -> ConsentState:
    purposes = await asyncio.to_thread(store.get_consents, current_user.id)
    return ConsentState(purposes=purposes)


@router.put("/consents/{purpose}", response_model=ConsentState)
async def set_my_consent(
    purpose: PurposeName,
    body: ConsentUpdate,
    current_user: User = Depends(get_current_user),
) -> ConsentState:
    """Give or withdraw consent for one purpose. Every change is written to the audit trail."""
    if purpose not in store.CONSENT_PURPOSES:
        raise BadRequestError(
            "Unknown consent purpose", details={"allowed": list(store.CONSENT_PURPOSES)}
        )
    await asyncio.to_thread(store.set_consent, current_user.id, purpose, body.granted)
    purposes = await asyncio.to_thread(store.get_consents, current_user.id)
    return ConsentState(purposes=purposes)


# ---------- privacy: export and delete ----------

@router.get("/privacy/export", response_model=PrivacyExport)
async def export_my_data(
    current_user: User = Depends(get_current_user),
    registry: ModelRegistry = Depends(get_registry),
) -> PrivacyExport:
    """My security data, knowledge graph, tasks, task runs, simulations, registered models,
    workflows and workspaces."""
    workflows = await asyncio.to_thread(workflow_store.export_all, current_user.id)
    data = await asyncio.to_thread(store.export_user_data, current_user.id)
    return PrivacyExport(
        events=[SecurityEventRead(**row) for row in data["events"]],
        audit=[AuditRead(**row) for row in data["audit"]],
        consents=data["consents"],
        facts=await asyncio.to_thread(kg_store.export_all, current_user.id),
        tasks=await asyncio.to_thread(assistant_service.export_all, current_user.id),
        models=await asyncio.to_thread(registry.export_all, current_user.id),
        workflows=workflows["workflows"],
        workflow_runs=workflows["runs"],
        task_runs=await asyncio.to_thread(task_store.export_all, current_user.id),
        simulations=await asyncio.to_thread(simulation_store.export_all, current_user.id),
        workspaces=await asyncio.to_thread(workspace_store.export_all, current_user.id),
    )


@router.delete("/privacy/data", response_model=PrivacyDeleteResult)
async def delete_my_data(
    current_user: User = Depends(get_current_user),
    registry: ModelRegistry = Depends(get_registry),
) -> PrivacyDeleteResult:
    """Delete my security events, consents, voiceprint, knowledge graph, tasks,
    registered models, workflows, task runs,
    simulations and workspaces (owned ones are deleted for every member).

    Memories, documents, DL Studio exports and training history stay. The audit trail stays.
    """
    # Stop a running extraction first, so it cannot write facts back
    kg_service.cancel_job(current_user.id)
    facts = await asyncio.to_thread(kg_store.delete_all, current_user.id)
    tasks = await asyncio.to_thread(assistant_service.delete_all, current_user.id)
    models = await asyncio.to_thread(registry.delete_all, current_user.id)
    # Phase 33: stop a running task first, then delete the task history
    for task_id in await asyncio.to_thread(task_store.running_ids, current_user.id):
        await get_task_executor().cancel(task_id)
    task_runs = await asyncio.to_thread(task_store.delete_all, current_user.id)
    # Phase 35: the same for a running simulation
    for run_id in await asyncio.to_thread(simulation_store.running_ids, current_user.id):
        await get_simulation_executor().cancel(run_id)
    simulations = await asyncio.to_thread(simulation_store.delete_all, current_user.id)
    # Stop a running workflow first, so it does not keep working on deleted data
    for run_id in await asyncio.to_thread(workflow_store.running_ids, current_user.id):
        try:
            await get_executor().cancel(current_user.id, run_id)
        except NotFoundError:
            pass  # it finished in the meantime
    workflows = await asyncio.to_thread(workflow_store.delete_all, current_user.id)
    # Phase 36: owned workspaces, memberships and my items in other workspaces
    workspaces = await asyncio.to_thread(workspace_store.delete_all, current_user.id)
    counts = await asyncio.to_thread(store.delete_user_data, current_user.id)
    if facts:
        await _audit(current_user.id, "privacy_delete", "knowledge_graph", f"facts={facts}")
    if tasks:
        await _audit(current_user.id, "privacy_delete", "assistant_tasks", f"tasks={tasks}")
    if models:
        await _audit(current_user.id, "privacy_delete", "model_registry", f"models={models}")
    if workflows:
        await _audit(current_user.id, "privacy_delete", "workflows", f"workflows={workflows}")
    if task_runs:
        await _audit(current_user.id, "privacy_delete", "task_runs", f"task_runs={task_runs}")
    if simulations:
        await _audit(current_user.id, "privacy_delete", "simulations", f"runs={simulations}")
    if workspaces:
        await _audit(current_user.id, "privacy_delete", "workspaces", f"owned={workspaces}")
    return PrivacyDeleteResult(
        **counts, facts=facts, tasks=tasks, models=models, workflows=workflows,
        task_runs=task_runs, simulations=simulations, workspaces=workspaces,
    )


# ---------- admin ----------

@router.get("/admin/events", response_model=EventList)
async def admin_events(
    user_id: Annotated[int | None, Query(ge=1)] = None,
    limit: Limit = 50,
    offset: Offset = 0,
    admin: User = Depends(require_role("admin")),
) -> EventList:
    """Security findings of all users (or one user), newest first. Admin only."""
    rows = await asyncio.to_thread(store.list_events, user_id, limit, offset)
    total = await asyncio.to_thread(store.count_events, user_id)
    return EventList(items=[SecurityEventRead(**row) for row in rows], total=total)


@router.get("/admin/audit", response_model=AuditList)
async def admin_audit(
    user_id: Annotated[int | None, Query(ge=1)] = None,
    limit: Limit = 50,
    offset: Offset = 0,
    admin: User = Depends(require_role("admin")),
) -> AuditList:
    """The audit trail of all users (or one user), newest first. Admin only."""
    rows = await asyncio.to_thread(store.list_audit, user_id, limit, offset)
    return AuditList(items=[AuditRead(**row) for row in rows])


# ---------- voice biometrics (experimental, consent first) ----------

def _bad_recording(exc: voiceprint.VoiceprintError, index: int | None = None) -> BadRequestError:
    details: dict = {"code": exc.code}
    if index is not None:
        details["file"] = index + 1
    return BadRequestError(exc.message, details=details)


def _embed_wav(data: bytes) -> list[float]:
    pcm = voiceprint.wav_to_pcm16(data)
    return voiceprint.embed(voiceprint.pcm16_to_float(pcm))


async def _read_upload(upload: UploadFile) -> bytes:
    return await upload.read(voiceprint.MAX_WAV_BYTES + 1)  # one byte more than allowed


async def _require_voice_consent(user_id: int) -> None:
    if not await asyncio.to_thread(store.has_consent, user_id, store.VOICE_PURPOSE):
        raise ForbiddenError("Give your consent for voice biometrics first")


def _voice_status(user_id: int) -> VoiceStatus:
    profile = voice_store.get_profile(user_id)
    return VoiceStatus(
        consent=store.has_consent(user_id, store.VOICE_PURPOSE),
        enrolled=profile is not None,
        sample_count=profile["sample_count"] if profile else 0,
        backend=profile["backend"] if profile else None,
        min_samples=voiceprint.MIN_ENROLL_SAMPLES,
        max_samples=MAX_ENROLL_FILES,
        threshold=voiceprint.DEFAULT_THRESHOLD,
        experimental=True,
    )


@router.get("/voice/status", response_model=VoiceStatus)
async def voice_status(current_user: User = Depends(get_current_user)) -> VoiceStatus:
    return await asyncio.to_thread(_voice_status, current_user.id)


@router.post("/voice/enroll", response_model=VoiceStatus)
async def voice_enroll(
    files: Annotated[list[UploadFile], File(description="3 to 5 WAV recordings")],
    current_user: User = Depends(get_current_user),
) -> VoiceStatus:
    """Create or replace my voiceprint from 3 to 5 short WAV recordings (16 kHz, mono)."""
    await _require_voice_consent(current_user.id)
    if not voiceprint.MIN_ENROLL_SAMPLES <= len(files) <= MAX_ENROLL_FILES:
        raise BadRequestError(
            f"Send {voiceprint.MIN_ENROLL_SAMPLES} to {MAX_ENROLL_FILES} recordings",
            details={"code": "wrong_number_of_files"},
        )
    embeddings: list[list[float]] = []
    for index, upload in enumerate(files):
        data = await _read_upload(upload)
        try:
            embeddings.append(await asyncio.to_thread(_embed_wav, data))
        except voiceprint.VoiceprintError as exc:
            raise _bad_recording(exc, index) from None
    try:
        profile = voiceprint.build_profile(embeddings)
    except voiceprint.VoiceprintError as exc:
        raise _bad_recording(exc) from None
    await asyncio.to_thread(
        voice_store.save_profile,
        current_user.id,
        profile,
        len(embeddings),
        voiceprint.BACKEND_NAME,
    )
    await _audit(current_user.id, "voice_enrolled", "voice_profile", f"samples={len(embeddings)}")
    return await asyncio.to_thread(_voice_status, current_user.id)


@router.post("/voice/verify", response_model=VoiceVerifyResult)
async def voice_verify(
    file: Annotated[UploadFile, File(description="One WAV recording")],
    current_user: User = Depends(get_current_user),
) -> VoiceVerifyResult:
    """Compare one recording with my voiceprint. Information only: it protects nothing."""
    decision = _verify_limiter.allow(str(current_user.id))
    if not decision.allowed:
        raise BadRequestError(
            f"Too many attempts. Try again in {decision.retry_after_seconds} seconds.",
            details={
                "reason": "rate_limited",
                "retry_after_seconds": decision.retry_after_seconds,
            },
        )
    await _require_voice_consent(current_user.id)
    profile = await asyncio.to_thread(voice_store.get_profile, current_user.id)
    if profile is None:
        raise NotFoundError("No voice profile yet. Enroll first.")
    data = await _read_upload(file)
    try:
        embedding = await asyncio.to_thread(_embed_wav, data)
        result = voiceprint.verify(profile["embedding"], embedding)
    except voiceprint.VoiceprintError as exc:
        raise _bad_recording(exc) from None
    await _audit(
        current_user.id, "voice_verify", "voice_profile", "match" if result.match else "no_match"
    )
    return VoiceVerifyResult(
        score=result.score,
        match=result.match,
        threshold=voiceprint.DEFAULT_THRESHOLD,
        experimental=True,
    )


@router.delete("/voice/profile", response_model=VoiceDeleteResult)
async def voice_delete(current_user: User = Depends(get_current_user)) -> VoiceDeleteResult:
    """Delete my voiceprint (my consent stays as it is)."""
    deleted = await asyncio.to_thread(voice_store.delete_profile, current_user.id)
    if deleted:
        await _audit(current_user.id, "voice_profile_deleted", "voice_profile")
    return VoiceDeleteResult(deleted=deleted)