"""Hands-free voice socket (Phase 19): /api/v1/voice/ws.

The browser sends raw 16 kHz mono 16-bit PCM as binary frames. The server cuts it
into sentences (Silero VAD), looks for "Hey OmniGen" (Whisper + fuzzy match) and
sends small JSON events back. A recognised command is sent to the browser as text;
the browser then uses the normal chat socket and the Speak button, so the chat
code (ws.py) is not touched. Transcript text is never logged.
"""

import asyncio
import json
import logging
import time

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect

from src.core.config import get_settings
from src.core.exceptions import ConflictError, OmniGenError, UnauthorizedError
from src.core.security import decode_access_token
from src.realtime.manager import CLOSE_AUTH_FAILED, CLOSE_TOKEN_EXPIRED, CLOSE_TOO_LARGE
from src.security.ws_auth import verify_active_user
from src.speech.transcriber import Transcriber, get_transcriber
from src.voice.audio import SAMPLE_RATE, duration_seconds, pcm16_to_wav
from src.voice.session import (
    PURPOSE_WAKE,
    FeedResult,
    TranscribeRequest,
    VoiceSession,
)
from src.voice.vad import FRAME_BYTES, SileroVadScorer, VadScorer

logger = logging.getLogger("omnigen.voice")

router = APIRouter(prefix="/voice", tags=["Voice"])

CLOSE_ALREADY_ACTIVE = 4409  # one voice session per user
MAX_FRAME_BYTES = 64 * 1024  # about 2 seconds of audio
MAX_TEXT_BYTES = 1024
LANGUAGE = "en"  # llama3.2:3b and the wake phrase are English only for now
WAKE_PROMPT = "Hey OmniGen."  # helps Whisper spell the unusual word OmniGen

_active_users: set[str] = set()


def create_vad() -> VadScorer:
    """One scorer per session (it keeps state). Tests replace this function."""
    return SileroVadScorer()


def _authenticate(token: str | None) -> dict | None:
    if not token:
        return None
    try:
        payload = decode_access_token(token)
    except UnauthorizedError:
        return None
    if not payload.get("sub"):
        return None
    return payload


async def _send(websocket: WebSocket, payload: dict) -> bool:
    try:
        await websocket.send_json(payload)
        return True
    except Exception:
        return False  # client is gone


async def _handle_request(
    session: VoiceSession, transcriber: Transcriber, request: TranscribeRequest, user_id: str
) -> list[dict]:
    """Transcribe one sentence and return the events for the browser."""
    prompt = WAKE_PROMPT if request.purpose == PURPOSE_WAKE else None
    started = time.perf_counter()
    try:
        result = await asyncio.to_thread(
            transcriber.transcribe, pcm16_to_wav(request.pcm), LANGUAGE, prompt
        )
    except ConflictError:
        session.on_transcript(request.purpose, "")  # back to idle
        return [{"type": "busy"}]
    except OmniGenError as exc:
        session.on_transcript(request.purpose, "")
        return [{"type": "error", "code": exc.code, "message": exc.message}]
    except Exception:
        logger.exception("Voice transcription failed: user=%s", user_id)
        session.on_transcript(request.purpose, "")
        return [{"type": "error", "code": "internal_error", "message": "Transcription failed"}]

    text = " ".join(segment.text for segment in result.segments).strip()
    logger.info(
        "Voice sentence: user=%s purpose=%s audio_seconds=%.1f ms=%d",
        user_id,
        request.purpose,
        duration_seconds(request.pcm),
        (time.perf_counter() - started) * 1000,
    )
    return session.on_transcript(request.purpose, text)


async def _process(
    websocket: WebSocket,
    session: VoiceSession,
    transcriber: Transcriber,
    data: bytes,
    user_id: str,
) -> bool:
    """Feed audio, send events, transcribe sentences. False when the client is gone."""
    result: FeedResult = session.feed(data)
    while True:
        for event in result.events:
            if not await _send(websocket, event):
                return False
        if result.request is None:
            return True
        for event in await _handle_request(session, transcriber, result.request, user_id):
            if not await _send(websocket, event):
                return False
        result = session.feed(b"")  # audio that arrived while Whisper was busy


@router.websocket("/ws")
async def voice_endpoint(
    websocket: WebSocket,
    token: str | None = Query(default=None),
    transcriber: Transcriber = Depends(get_transcriber),
) -> None:
    payload = _authenticate(token)
    if payload is None:
        logger.warning("Voice socket rejected: missing or invalid token")
        await websocket.close(code=CLOSE_AUTH_FAILED)
        return

    user_id = str(payload["sub"])
    # Phase 26: in block mode a valid token is not enough, the user must still be active
    if not await verify_active_user(user_id):
        logger.warning("Voice socket rejected: user is not active")
        await websocket.close(code=CLOSE_AUTH_FAILED)
        return
    if user_id in _active_users:
        await websocket.close(code=CLOSE_ALREADY_ACTIVE)
        return
    _active_users.add(user_id)

    token_exp = float(payload.get("exp", 0))
    interval = get_settings().ws_heartbeat_interval_seconds
    try:
        await websocket.accept()
        session = VoiceSession(create_vad())
        await _send(
            websocket,
            {"type": "ready", "sample_rate": SAMPLE_RATE, "frame_bytes": FRAME_BYTES},
        )

        while True:
            if token_exp and time.time() >= token_exp:
                await websocket.close(code=CLOSE_TOKEN_EXPIRED)
                break
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=interval)
            except asyncio.TimeoutError:
                continue  # no audio for a while: only re-check the token
            if message["type"] == "websocket.disconnect":
                break

            data = message.get("bytes")
            if data is not None:
                if len(data) > MAX_FRAME_BYTES:
                    await websocket.close(code=CLOSE_TOO_LARGE)
                    break
                if not await _process(websocket, session, transcriber, data, user_id):
                    break
                continue

            text = message.get("text")
            if text is None:
                continue
            if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
                await websocket.close(code=CLOSE_TOO_LARGE)
                break
            try:
                command = json.loads(text)
            except json.JSONDecodeError:
                await _send(websocket, {"type": "error", "code": "invalid_json",
                                        "message": "Message is not valid JSON"})
                continue
            kind = command.get("type") if isinstance(command, dict) else None
            if kind == "ping":
                await _send(websocket, {"type": "pong"})
            elif kind == "reset":
                session.reset()
                await _send(websocket, {"type": "reset_done"})
            else:
                await _send(websocket, {"type": "error", "code": "unknown_type",
                                        "message": f"Unknown message type: {kind}"})
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Voice socket error: user=%s", user_id)
    finally:
        _active_users.discard(user_id)