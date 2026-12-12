import asyncio
import json
import logging
import time
import uuid
from contextlib import aclosing

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from src.cache import cag
from src.core.config import get_settings
from src.core.exceptions import BadRequestError, OmniGenError, UnauthorizedError
from src.core.security import decode_access_token
from src.knowledge import context as kg_context
from src.llm.registry import get_provider
from src.memory import long_term, short_term
from src.rag import service as rag_service
from src.rag.embedder import get_embedder
from src.realtime.manager import (
    CLOSE_AUTH_FAILED,
    CLOSE_HEARTBEAT_TIMEOUT,
    CLOSE_TOKEN_EXPIRED,
    CLOSE_TOO_LARGE,
    manager,
)
from src.schemas.chat import ChatMessage, ChatRequest
from src.security.guard import screen_chat
from src.security.ws_auth import verify_active_user

logger = logging.getLogger("omnigen.ws")

router = APIRouter(tags=["WebSocket"])

# Same limits as ChatRequest / ChatMessage
MAX_CONTEXT_MESSAGES = 50
MAX_STORED_ANSWER_CHARS = 8000


def _authenticate(token: str | None) -> dict | None:
    """Return the JWT payload, or None if the token is missing/invalid/expired."""
    if not token:
        return None
    try:
        payload = decode_access_token(token)
    except UnauthorizedError:
        return None
    if not payload.get("sub"):
        return None
    return payload


def _error(code: str, message: str) -> dict:
    return {"type": "error", "code": code, "message": message}


def _chat_error(request_id: str, code: str, message: str) -> dict:
    return {"type": "chat_error", "id": request_id, "code": code, "message": message}


def _request_id(data: dict) -> str:
    raw = data.get("id")
    if isinstance(raw, str) and 0 < len(raw) <= 64:
        return raw
    return uuid.uuid4().hex


async def _run_chat(
    websocket: WebSocket,
    request_id: str,
    request: ChatRequest,
    user_id: str,
    use_rag: bool,
    doc_ids: list[str] | None,
    conversation_id: str | None,
    use_memory: bool,
) -> None:
    """Stream one LLM answer to one socket. Never raises (except cancellation)."""
    try:
        provider = get_provider(request.provider)

        # Phase 7A: short-term memory. The server puts the stored history in front.
        messages = request.messages
        if conversation_id:
            history = await short_term.load_messages(user_id, conversation_id)
            messages = (history + request.messages)[-MAX_CONTEXT_MESSAGES:]

        # Phase 7B: MAG. Recalled long-term memories go in a system message (normal chat only).
        # Phase 32D: approved graph facts are recalled in normal chat AND document mode.
        memory_hits: list[dict] = []
        fact_hits: list[dict] = []
        facts_block = ""
        if use_memory and request.messages[-1].role == "user":
            question = request.messages[-1].content
            fact_hits = await kg_context.recall_facts(user_id, question)
            facts_block = kg_context.build_facts_prompt(fact_hits)
            if not use_rag:
                memory_hits = await long_term.recall_for_chat(
                    user_id, question, get_embedder()
                )
                blocks = [facts_block] if facts_block else []
                if memory_hits:
                    blocks.append(long_term.build_memory_prompt(memory_hits))
                if blocks:
                    system = ChatMessage(role="system", content="\n\n".join(blocks))
                    messages = [system] + messages

        # Phase 7A: CAG. Normal chat only, because document answers depend on the documents.
        # That system message is part of `messages`, so changed memories or facts give a new
        # cache key.
        cache_key: str | None = None
        cached: str | None = None
        if not use_rag:
            cache_key = cag.make_key(user_id, provider.name, request.model, messages)
            cached = await cag.lookup(cache_key)

        start = {"type": "chat_start", "id": request_id, "provider": provider.name}
        if cached is not None:
            start["cached"] = True
        await manager.send(websocket, start)

        if memory_hits:
            await manager.send(
                websocket,
                {"type": "memory_used", "id": request_id, "memories": memory_hits},
            )
        if fact_hits:
            await manager.send(
                websocket,
                {"type": "facts_used", "id": request_id, "facts": fact_hits},
            )

        answer_parts: list[str] = []
        if cached is not None:
            for token in cag.split_tokens(cached):
                sent = await manager.send(
                    websocket,
                    {"type": "chat_token", "id": request_id, "token": token},
                )
                if not sent:
                    return  # client is gone
                answer_parts.append(token)
        else:
            if use_rag:
                try:
                    numeric_user = int(user_id)
                except ValueError:
                    raise BadRequestError("Document Q&A needs a registered user")
                messages, hits = await rag_service.prepare_rag(
                    numeric_user, messages, get_embedder(), doc_ids, facts_block
                )
                await manager.send(
                    websocket,
                    {
                        "type": "rag_sources",
                        "id": request_id,
                        "sources": rag_service.sources_payload(hits),
                    },
                )

            async with aclosing(provider.stream(messages, request.model)) as stream:
                async for token in stream:
                    sent = await manager.send(
                        websocket,
                        {"type": "chat_token", "id": request_id, "token": token},
                    )
                    if not sent:
                        return  # client is gone, stop wasting CPU
                    answer_parts.append(token)

        # Reached only when the answer finished completely (not cancelled, no error)
        answer = "".join(answer_parts)
        if cached is None and cache_key is not None:
            await cag.store(cache_key, answer)
        if conversation_id and answer.strip():
            new_messages = [m for m in request.messages if m.role != "system"]
            new_messages.append(
                ChatMessage(
                    role="assistant", content=answer[:MAX_STORED_ANSWER_CHARS]
                )
            )
            await short_term.append_messages(user_id, conversation_id, new_messages)

        await manager.send(websocket, {"type": "chat_end", "id": request_id})
    except OmniGenError as exc:
        await manager.send(websocket, _chat_error(request_id, exc.code, exc.message))
    except asyncio.CancelledError:
        await manager.send(websocket, {"type": "chat_cancelled", "id": request_id})
        raise
    except Exception:
        logger.exception("Chat streaming failed: id=%s", request_id)
        await manager.send(
            websocket, _chat_error(request_id, "internal_error", "Chat failed")
        )


@router.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket, token: str | None = Query(default=None)
) -> None:
    settings = get_settings()

    # 1. Auth BEFORE accept: bad token never gets a connection
    payload = _authenticate(token)
    if payload is None:
        logger.warning("WebSocket rejected: missing or invalid token")
        await websocket.close(code=CLOSE_AUTH_FAILED)
        return

    user_id = str(payload["sub"])
    # Phase 26: in block mode a valid token is not enough, the user must still be active
    if not await verify_active_user(user_id):
        logger.warning("WebSocket rejected: user is not active")
        await websocket.close(code=CLOSE_AUTH_FAILED)
        return
    role = payload.get("role", "user")
    token_exp = float(payload.get("exp", 0))
    interval = settings.ws_heartbeat_interval_seconds

    await manager.connect(websocket, user_id, settings.ws_max_connections_per_user)

    chat_task: asyncio.Task | None = None

    try:
        await manager.send(
            websocket,
            {
                "type": "connected",
                "user": user_id,
                "role": role,
                "heartbeat_interval_seconds": interval,
            },
        )

        awaiting_pong = False
        while True:
            # 2. Token expired while connected -> close, client reconnects with new token
            if token_exp and time.time() >= token_exp:
                await manager.close(websocket, CLOSE_TOKEN_EXPIRED, "Token expired")
                break

            # 3. Wait for a message, but only for one heartbeat interval
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=interval)
            except asyncio.TimeoutError:
                if awaiting_pong:
                    logger.info("Heartbeat timeout: user=%s", user_id)
                    await manager.close(
                        websocket, CLOSE_HEARTBEAT_TIMEOUT, "Heartbeat timeout"
                    )
                    break
                awaiting_pong = True
                await manager.send(websocket, {"type": "ping"})
                continue

            # Any message from the client proves it is alive
            awaiting_pong = False

            if message["type"] == "websocket.disconnect":
                break

            text = message.get("text")
            if text is None:
                await manager.send(
                    websocket,
                    _error("unsupported_frame", "Only text (JSON) messages are supported"),
                )
                continue

            if len(text.encode("utf-8")) > settings.ws_max_message_bytes:
                await manager.close(websocket, CLOSE_TOO_LARGE, "Message too large")
                break

            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                await manager.send(websocket, _error("invalid_json", "Message is not valid JSON"))
                continue

            if not isinstance(data, dict) or "type" not in data:
                await manager.send(
                    websocket,
                    _error("invalid_message", 'Message must be a JSON object with a "type" field'),
                )
                continue

            msg_type = data["type"]
            if msg_type == "pong":
                continue
            if msg_type == "ping":
                await manager.send(websocket, {"type": "pong"})
            elif msg_type == "echo":
                # Diagnostic only (kept from Phase 3); remove in a later cleanup
                await manager.send(websocket, {"type": "echo", "data": data.get("data")})
            elif msg_type == "chat":
                request_id = _request_id(data)
                if chat_task is not None and not chat_task.done():
                    await manager.send(
                        websocket,
                        _chat_error(
                            request_id,
                            "chat_busy",
                            "A chat is already streaming. Wait or send chat_cancel.",
                        ),
                    )
                    continue
                try:
                    request = ChatRequest.model_validate(data)
                except ValidationError as exc:
                    first = exc.errors()[0]
                    where = ".".join(str(part) for part in first["loc"])
                    await manager.send(
                        websocket,
                        _chat_error(
                            request_id,
                            "invalid_request",
                            f"Invalid chat request ({where}): {first['msg']}",
                        ),
                    )
                    continue

                # Phase 6: optional document Q&A ("rag": true, optional "doc_ids")
                use_rag = data.get("rag") is True
                doc_ids: list[str] | None = None
                raw_doc_ids = data.get("doc_ids")
                if use_rag and raw_doc_ids is not None:
                    if (
                        not isinstance(raw_doc_ids, list)
                        or len(raw_doc_ids) > 20
                        or not all(isinstance(item, str) for item in raw_doc_ids)
                    ):
                        await manager.send(
                            websocket,
                            _chat_error(
                                request_id,
                                "invalid_request",
                                "doc_ids must be a list of at most 20 strings",
                            ),
                        )
                        continue
                    doc_ids = raw_doc_ids

                # Phase 7A: optional server-side memory ("conversation_id")
                conversation_id: str | None = None
                raw_conversation_id = data.get("conversation_id")
                if raw_conversation_id is not None:
                    if not isinstance(
                        raw_conversation_id, str
                    ) or not short_term.is_valid_conversation_id(raw_conversation_id):
                        await manager.send(
                            websocket,
                            _chat_error(
                                request_id,
                                "invalid_request",
                                "conversation_id must be 1 to 64 characters: "
                                "letters, digits, - or _",
                            ),
                        )
                        continue
                    conversation_id = raw_conversation_id

                # Phase 7B: optional long-term memory ("memory": true)
                use_memory = data.get("memory") is True

                # Phase 26: rate limit, size limit, client "system" role and prompt-injection
                # rules. This runs BEFORE the task starts, so the cache and the model never
                # see a refused request. Block mode may also remove client "system" messages.
                try:
                    screened = screen_chat(request.messages, user_id)
                except OmniGenError as exc:
                    await manager.send(
                        websocket, _chat_error(request_id, exc.code, exc.message)
                    )
                    continue
                request = request.model_copy(update={"messages": screened})

                chat_task = asyncio.create_task(
                    _run_chat(
                        websocket,
                        request_id,
                        request,
                        user_id,
                        use_rag,
                        doc_ids,
                        conversation_id,
                        use_memory,
                    )
                )
            elif msg_type == "chat_cancel":
                if chat_task is not None and not chat_task.done():
                    chat_task.cancel()
            else:
                await manager.send(
                    websocket,
                    _error("unknown_type", f"Unknown message type: {msg_type}"),
                )

    except WebSocketDisconnect:
        pass
    except Exception:
        # One broken connection must never crash the app
        logger.exception("WebSocket error: user=%s", user_id)
    finally:
        # Stop any running chat BEFORE removing the socket, so nothing sends to a dead socket
        if chat_task is not None and not chat_task.done():
            chat_task.cancel()
        if chat_task is not None:
            await asyncio.gather(chat_task, return_exceptions=True)
        manager.disconnect(websocket, user_id)