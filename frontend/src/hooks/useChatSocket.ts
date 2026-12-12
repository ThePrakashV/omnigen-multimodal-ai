"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  deleteConversation,
  fetchConversation,
  fetchMe,
} from "@/lib/api";
import { WS_URL } from "@/lib/config";
import {
  getOrCreateConversationId,
  newConversationId,
  storeConversationId,
} from "@/lib/conversationStore";
import type {
  ChatMessage,
  ConnectionStatus,
  DocStatusFrame,
  ServerFrame,
} from "@/lib/types";

// Backend limit: 8000 characters per message.
const MAX_CONTENT = 8000;

const BASE_DELAY_MS = 1000;
const MAX_DELAY_MS = 15000;

// Close codes from the backend (Phase 3).
const CLOSE_AUTH_FAILED = 1008;
const CLOSE_REPLACED = 4001;
const CLOSE_TOKEN_EXPIRED = 4002;

interface Options {
  token: string | null;
  // Called when the token is no longer valid: the app must log out.
  onAuthExpired: () => void;
  // Called for every document processing frame (Phase 6).
  onDocStatus?: (frame: DocStatusFrame) => void;
}

function newId(): string {
  // crypto.randomUUID only exists in secure contexts, so keep a fallback.
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
}

function parseFrame(raw: string): ServerFrame | null {
  try {
    const data: unknown = JSON.parse(raw);
    if (
      data &&
      typeof data === "object" &&
      typeof (data as { type?: unknown }).type === "string"
    ) {
      return data as ServerFrame;
    }
  } catch {
    // not JSON, ignore the frame
  }
  return null;
}

export function useChatSocket({ token, onAuthExpired, onDocStatus }: Options) {
  const [status, setStatus] = useState<ConnectionStatus>("connecting");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [attemptKey, setAttemptKey] = useState(0);

  const wsRef = useRef<WebSocket | null>(null);
  // messagesRef is the source of truth for what is shown on screen.
  const messagesRef = useRef<ChatMessage[]>([]);
  const activeIdRef = useRef<string | null>(null);
  // Phase 7: the server keeps the history under this id (short-term memory in Redis).
  const conversationIdRef = useRef<string | null>(null);
  const onAuthExpiredRef = useRef(onAuthExpired);
  const onDocStatusRef = useRef(onDocStatus);

  useEffect(() => {
    onAuthExpiredRef.current = onAuthExpired;
    onDocStatusRef.current = onDocStatus;
  }, [onAuthExpired, onDocStatus]);

  const updateMessages = useCallback(
    (fn: (prev: ChatMessage[]) => ChatMessage[]) => {
      const next = fn(messagesRef.current);
      messagesRef.current = next;
      setMessages(next);
    },
    [],
  );

  // Phase 7: after login or a page refresh, load the stored history of this conversation.
  useEffect(() => {
    if (!token) return;
    const id = getOrCreateConversationId();
    conversationIdRef.current = id;
    let cancelled = false;

    fetchConversation(token, id)
      .then((data) => {
        // Do not overwrite a chat the user has already started
        if (cancelled || messagesRef.current.length > 0) return;
        const restored: ChatMessage[] = data.messages.map((m) => ({
          id: newId(),
          role: m.role,
          content: m.content,
        }));
        if (restored.length > 0) updateMessages(() => restored);
      })
      .catch(() => {
        // Memory is optional: if Redis is down the chat simply starts empty.
      });

    return () => {
      cancelled = true;
    };
  }, [token, updateMessages]);

  // Chat finished, cancelled, failed or interrupted. Partial text is kept,
  // an empty assistant bubble is removed.
  const endChat = useCallback(
    (id: string | null, errorMessage?: string) => {
      const target = id ?? activeIdRef.current;
      activeIdRef.current = null;
      setStreaming(false);
      if (errorMessage) setError(errorMessage);
      if (target) {
        updateMessages((prev) =>
          prev.filter((m) => !(m.id === target && m.content === "")),
        );
      }
    },
    [updateMessages],
  );

  const handleFrame = useCallback(
    (ws: WebSocket, frame: ServerFrame) => {
      switch (frame.type) {
        case "ping":
          // Must answer, also while a chat is streaming, otherwise close code 4000.
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "pong" }));
          }
          break;
        case "chat_start":
          if (frame.cached) {
            updateMessages((prev) =>
              prev.map((m) => (m.id === frame.id ? { ...m, cached: true } : m)),
            );
          }
          break;
        case "memory_used":
          updateMessages((prev) =>
            prev.map((m) =>
              m.id === frame.id ? { ...m, memories: frame.memories } : m,
            ),
          );
          break;
        case "facts_used":
          updateMessages((prev) =>
            prev.map((m) =>
              m.id === frame.id ? { ...m, facts: frame.facts } : m,
            ),
          );
          break;
        case "chat_token":
          updateMessages((prev) =>
            prev.map((m) =>
              m.id === frame.id ? { ...m, content: m.content + frame.token } : m,
            ),
          );
          break;
        case "rag_sources":
          updateMessages((prev) =>
            prev.map((m) =>
              m.id === frame.id ? { ...m, sources: frame.sources } : m,
            ),
          );
          break;
        case "doc_status":
          onDocStatusRef.current?.(frame);
          break;
        case "chat_end":
        case "chat_cancelled":
          endChat(frame.id);
          break;
        case "chat_error":
          endChat(frame.id ?? null, `${frame.code}: ${frame.message}`);
          break;
        case "error":
          setError(`${frame.code}: ${frame.message}`);
          break;
        default:
          break;
      }
    },
    [endChat, updateMessages],
  );

  useEffect(() => {
    if (!token) return;
    const currentToken = token;

    let disposed = false;
    let attempt = 0;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let socket: WebSocket | null = null;

    function scheduleReconnect() {
      const delay = Math.min(BASE_DELAY_MS * 2 ** attempt, MAX_DELAY_MS);
      attempt += 1;
      setStatus("reconnecting");
      timer = setTimeout(connect, delay);
    }

    // Connection closed before the server ever said "connected".
    // Browsers report 1006 for a rejected handshake, so ask the REST API
    // whether the token is still valid before retrying.
    async function checkAuthThenRetry() {
      try {
        await fetchMe(currentToken);
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) {
          onAuthExpiredRef.current();
          return;
        }
      }
      if (!disposed) scheduleReconnect();
    }

    function connect() {
      if (disposed) return;
      timer = null;
      let gotConnected = false;

      const ws = new WebSocket(
        `${WS_URL}?token=${encodeURIComponent(currentToken)}`,
      );
      socket = ws;
      wsRef.current = ws;

      ws.onmessage = (event) => {
        if (disposed || typeof event.data !== "string") return;
        const frame = parseFrame(event.data);
        if (!frame) return;
        if (frame.type === "connected") {
          gotConnected = true;
          attempt = 0;
          setStatus("open");
          setError(null);
          return;
        }
        handleFrame(ws, frame);
      };

      ws.onclose = (event) => {
        if (wsRef.current === ws) wsRef.current = null;
        if (disposed) return;

        if (activeIdRef.current) {
          endChat(
            null,
            "Connection cut aagiduchu, answer paadhila nindhuduchu. Partial text mattum irukku.",
          );
        }

        if (
          event.code === CLOSE_TOKEN_EXPIRED ||
          event.code === CLOSE_AUTH_FAILED
        ) {
          onAuthExpiredRef.current();
          return;
        }
        if (event.code === CLOSE_REPLACED) {
          // Do not auto-reconnect: two tabs would keep replacing each other.
          setStatus("replaced");
          return;
        }
        if (!gotConnected) {
          void checkAuthThenRetry();
          return;
        }
        scheduleReconnect();
      };
    }

    connect();

    return () => {
      disposed = true;
      if (timer) clearTimeout(timer);
      socket?.close(1000, "client cleanup");
      wsRef.current = null;
      activeIdRef.current = null;
    };
  }, [token, attemptKey, handleFrame, endChat]);

  const send = useCallback(
    (
      content: string,
      provider?: string,
      rag?: boolean,
      memory?: boolean,
    ): boolean => {
      const ws = wsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) {
        setError("Connection illa. Konjam wait pannu, auto-reconnect aagum.");
        return false;
      }
      if (activeIdRef.current) return false;
      const text = content.trim();
      if (!text) return false;

      if (!conversationIdRef.current) {
        conversationIdRef.current = getOrCreateConversationId();
      }

      const id = newId();
      const userMsg: ChatMessage = {
        id: `${id}-user`,
        role: "user",
        content: text,
      };
      const assistantMsg: ChatMessage = { id, role: "assistant", content: "" };

      // The server owns the history now (conversation_id), so send only the new message.
      ws.send(
        JSON.stringify({
          type: "chat",
          id,
          conversation_id: conversationIdRef.current,
          messages: [{ role: "user", content: text.slice(0, MAX_CONTENT) }],
          ...(provider ? { provider } : {}),
          ...(rag ? { rag: true } : {}),
          ...(memory ? { memory: true } : {}),
        }),
      );

      activeIdRef.current = id;
      setError(null);
      setStreaming(true);
      updateMessages((prev) => [...prev, userMsg, assistantMsg]);
      return true;
    },
    [updateMessages],
  );

  const cancel = useCallback(() => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "chat_cancel" }));
    }
  }, []);

  // Clear = start a new conversation and delete the old one on the server.
  const clear = useCallback(() => {
    if (activeIdRef.current) return;
    const oldId = conversationIdRef.current;
    const nextId = newConversationId();
    storeConversationId(nextId);
    conversationIdRef.current = nextId;
    updateMessages(() => []);
    setError(null);
    if (token && oldId) {
      void deleteConversation(token, oldId).catch(() => {
        // best effort: the old history expires by itself after 24 hours
      });
    }
  }, [token, updateMessages]);

  // Manual reconnect (used after close code 4001).
  const reconnect = useCallback(() => {
    setError(null);
    setStatus("connecting");
    setAttemptKey((k) => k + 1);
  }, []);

  return { status, messages, streaming, error, send, cancel, clear, reconnect };
}