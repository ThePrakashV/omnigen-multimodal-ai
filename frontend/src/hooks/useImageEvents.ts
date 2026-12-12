"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, fetchMe } from "@/lib/api";
import { WS_URL } from "@/lib/config";
import type { ConnectionStatus, ImageFrame } from "@/lib/types";

const BASE_DELAY_MS = 1000;
const MAX_DELAY_MS = 15000;

// Close codes from the backend (Phase 3).
const CLOSE_AUTH_FAILED = 1008;
const CLOSE_REPLACED = 4001;
const CLOSE_TOKEN_EXPIRED = 4002;

const IMAGE_FRAME_TYPES = new Set([
  "image_status",
  "image_progress",
  "image_done",
  "image_error",
  "image_cancelled",
]);

interface Options {
  token: string | null;
  // Called when the token is no longer valid: the app must log out.
  onAuthExpired: () => void;
  // Called for every image job frame.
  onEvent: (frame: ImageFrame) => void;
  // Called after the socket came back (not on the first connect), so the page can reload jobs.
  onReconnected?: () => void;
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

export function useImageEvents({
  token,
  onAuthExpired,
  onEvent,
  onReconnected,
}: Options) {
  const [status, setStatus] = useState<ConnectionStatus>("connecting");
  const [attemptKey, setAttemptKey] = useState(0);

  const onAuthExpiredRef = useRef(onAuthExpired);
  const onEventRef = useRef(onEvent);
  const onReconnectedRef = useRef(onReconnected);

  useEffect(() => {
    onAuthExpiredRef.current = onAuthExpired;
    onEventRef.current = onEvent;
    onReconnectedRef.current = onReconnected;
  }, [onAuthExpired, onEvent, onReconnected]);

  useEffect(() => {
    if (!token) return;
    const currentToken = token;

    let disposed = false;
    let attempt = 0;
    let everConnected = false;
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
          if (everConnected) onReconnectedRef.current?.();
          everConnected = true;
          return;
        }
        if (type === "ping") {
          // Must answer, otherwise the server closes the socket with code 4000.
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "pong" }));
          }
          return;
        }
        if (IMAGE_FRAME_TYPES.has(type) && typeof frame.job_id === "string") {
          onEventRef.current(frame as unknown as ImageFrame);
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
  }, [token, attemptKey]);

  // Manual reconnect (used after close code 4001).
  const reconnect = useCallback(() => {
    setStatus("connecting");
    setAttemptKey((k) => k + 1);
  }, []);

  return { status, reconnect };
}