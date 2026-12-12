"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, fetchMe } from "@/lib/api";
import type { AgentFrame } from "@/lib/agentTypes";
import { WS_URL } from "@/lib/config";
import type { ConnectionStatus } from "@/lib/types";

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
  // Called for every agent_status frame.
  onEvent: (frame: AgentFrame) => void;
  // Phase 30: another frame type with a run_id, for example "workflow_status".
  frameType?: string;
}

function parseFrame(raw: string): Record<string, unknown> | null {
  try {
    const data: unknown = JSON.parse(raw);
    if (
      data &&
      typeof data === "object" &&
      typeof (data as { type?: unknown }).type === "string"
    ) {
      return data as Record<string, unknown>;
    }
  } catch {
    // not JSON, ignore the frame
  }
  return null;
}

export function useAgentEvents({
  token,
  onAuthExpired,
  onEvent,
  frameType = "agent_status",
}: Options) {
  const [status, setStatus] = useState<ConnectionStatus>("connecting");
  const [attemptKey, setAttemptKey] = useState(0);

  const onAuthExpiredRef = useRef(onAuthExpired);
  const onEventRef = useRef(onEvent);

  useEffect(() => {
    onAuthExpiredRef.current = onAuthExpired;
    onEventRef.current = onEvent;
  }, [onAuthExpired, onEvent]);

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

    // Closed before the server ever said "connected": a rejected handshake shows up as
    // code 1006 in browsers, so ask the REST API whether the token is still valid.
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

      ws.onmessage = (event) => {
        if (disposed || typeof event.data !== "string") return;
        const frame = parseFrame(event.data);
        if (!frame) return;
        const type = frame.type as string;

        if (type === "connected") {
          gotConnected = true;
          attempt = 0;
          setStatus("open");
          return;
        }
        if (type === "ping") {
          // Must answer, otherwise the server closes the socket with code 4000.
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "pong" }));
          }
          return;
        }
        if (type === frameType && typeof frame.run_id === "string") {
          onEventRef.current(frame as unknown as AgentFrame);
        }
      };

      ws.onclose = (event) => {
        if (disposed) return;

        if (
          event.code === CLOSE_TOKEN_EXPIRED ||
          event.code === CLOSE_AUTH_FAILED
        ) {
          onAuthExpiredRef.current();
          return;
        }
        if (event.code === CLOSE_REPLACED) {
          // No auto-reconnect: two tabs would keep replacing each other.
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
    };
  }, [token, attemptKey, frameType]);

  // Manual reconnect (used after close code 4001).
  const reconnect = useCallback(() => {
    setStatus("connecting");
    setAttemptKey((k) => k + 1);
  }, []);

  return { status, reconnect };
}