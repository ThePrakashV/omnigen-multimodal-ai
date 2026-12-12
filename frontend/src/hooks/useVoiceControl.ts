"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { API_URL } from "@/lib/config";
import type { VoiceEvent, VoicePhase, VoiceState } from "@/lib/voiceTypes";

const VOICE_WS_URL = `${API_URL.replace(/^http/, "ws")}/voice/ws`;

// Close codes from the backend (Phase 3 and Phase 19).
const CLOSE_AUTH_FAILED = 1008;
const CLOSE_TOKEN_EXPIRED = 4002;
const CLOSE_ALREADY_ACTIVE = 4409;

// Do not queue more than this on a slow socket: old audio is useless.
const MAX_BUFFERED_BYTES = 512 * 1024;

// Runs in the audio thread. Turns the microphone (any sample rate) into
// 16 kHz mono 16-bit PCM pieces of 100 ms, which is what the backend wants.
const WORKLET_CODE = `
class Pcm16kProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.tail = new Float32Array(0);
    this.pos = 0;
    this.out = [];
  }
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    const merged = new Float32Array(this.tail.length + channel.length);
    merged.set(this.tail);
    merged.set(channel, this.tail.length);
    let index = this.pos;
    while (index + 1 < merged.length) {
      const base = Math.floor(index);
      const frac = index - base;
      this.out.push(merged[base] * (1 - frac) + merged[base + 1] * frac);
      index += this.ratio;
    }
    const keep = Math.min(Math.floor(index), merged.length);
    this.tail = merged.slice(keep);
    this.pos = index - keep;
    if (this.out.length >= 1600) {
      const pcm = new Int16Array(this.out.length);
      for (let i = 0; i < pcm.length; i++) {
        const s = Math.max(-1, Math.min(1, this.out[i]));
        pcm[i] = s < 0 ? s * 32768 : s * 32767;
      }
      this.out = [];
      this.port.postMessage(pcm.buffer, [pcm.buffer]);
    }
    return true;
  }
}
registerProcessor("pcm16k-processor", Pcm16kProcessor);
`;

interface Options {
  token: string | null;
  // Called when the token is no longer valid: the app must log out.
  onAuthExpired: () => void;
  // A command was heard after "Hey OmniGen".
  onCommand: (text: string) => void;
  // The user started to speak (use it for barge-in: stop the sound).
  onSpeechStart?: () => void;
}

function parseEvent(raw: string): VoiceEvent | null {
  try {
    const data: unknown = JSON.parse(raw);
    if (
      data &&
      typeof data === "object" &&
      typeof (data as { type?: unknown }).type === "string"
    ) {
      return data as VoiceEvent;
    }
  } catch {
    // not JSON, ignore the frame
  }
  return null;
}

export function useVoiceControl({
  token,
  onAuthExpired,
  onCommand,
  onSpeechStart,
}: Options) {
  const [state, setState] = useState<VoiceState>("off");
  const [phase, setPhase] = useState<VoicePhase>("idle");
  const [error, setError] = useState<string | null>(null);
  const [lastHeard, setLastHeard] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const nodeRef = useRef<AudioWorkletNode | null>(null);
  // Every start() or stop() bumps this, so a late result of an old start is ignored
  const runRef = useRef(0);
  const onAuthExpiredRef = useRef(onAuthExpired);
  const onCommandRef = useRef(onCommand);
  const onSpeechStartRef = useRef(onSpeechStart);

  useEffect(() => {
    onAuthExpiredRef.current = onAuthExpired;
    onCommandRef.current = onCommand;
    onSpeechStartRef.current = onSpeechStart;
  }, [onAuthExpired, onCommand, onSpeechStart]);

  // Close the socket, the audio graph and the microphone.
  const release = useCallback(() => {
    const ws = wsRef.current;
    wsRef.current = null;
    if (ws) {
      ws.onopen = null;
      ws.onmessage = null;
      ws.onclose = null;
      ws.onerror = null;
      ws.close(1000, "client stop");
    }
    const node = nodeRef.current;
    nodeRef.current = null;
    if (node) {
      node.port.onmessage = null;
      node.disconnect();
    }
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    const ctx = ctxRef.current;
    ctxRef.current = null;
    if (ctx && ctx.state !== "closed") {
      void ctx.close().catch(() => {
        // already closing
      });
    }
  }, []);

  const stop = useCallback(() => {
    runRef.current += 1;
    release();
    setState("off");
    setPhase("idle");
  }, [release]);

  const start = useCallback(async () => {
    if (!token || (state !== "off" && state !== "error")) return;
    runRef.current += 1;
    const run = runRef.current;
    setError(null);
    setPhase("idle");
    setState("starting");

    const fail = (message: string) => {
      if (run !== runRef.current) return;
      release();
      setError(message);
      setState("error");
      setPhase("idle");
    };

    if (!navigator.mediaDevices?.getUserMedia) {
      fail("Mic use panna mudiyala. http://localhost:3000 la thaan mic work aagum.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      if (run !== runRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;

      const ctx = new AudioContext();
      ctxRef.current = ctx;
      if (ctx.state === "suspended") await ctx.resume();

      const moduleUrl = URL.createObjectURL(
        new Blob([WORKLET_CODE], { type: "application/javascript" }),
      );
      try {
        await ctx.audioWorklet.addModule(moduleUrl);
      } finally {
        URL.revokeObjectURL(moduleUrl);
      }
      if (run !== runRef.current) return;

      const source = ctx.createMediaStreamSource(stream);
      const node = new AudioWorkletNode(ctx, "pcm16k-processor");
      source.connect(node);
      node.connect(ctx.destination); // the node makes no sound; this keeps it running
      nodeRef.current = node;

      const ws = new WebSocket(`${VOICE_WS_URL}?token=${encodeURIComponent(token)}`);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;
      let ready = false;

      node.port.onmessage = (event: MessageEvent<ArrayBuffer>) => {
        if (!ready || ws.readyState !== WebSocket.OPEN) return;
        if (ws.bufferedAmount > MAX_BUFFERED_BYTES) return;
        ws.send(event.data);
      };

      ws.onmessage = (event) => {
        if (run !== runRef.current || typeof event.data !== "string") return;
        const frame = parseEvent(event.data);
        if (!frame) return;
        switch (frame.type) {
          case "ready":
            ready = true;
            setState("listening");
            break;
          case "speech_start":
            setPhase("hearing");
            onSpeechStartRef.current?.();
            break;
          case "speech_end":
            setPhase("processing");
            break;
          case "armed":
            setPhase("armed");
            break;
          case "command":
            setPhase("idle");
            setLastHeard(frame.text);
            onCommandRef.current(frame.text);
            break;
          case "no_wake":
          case "armed_timeout":
          case "command_empty":
            setPhase("idle");
            break;
          case "busy":
            setPhase("idle");
            setError("Speech engine busy. Antha sentence miss aachu, thirumba sollunga.");
            break;
          case "error":
            setPhase("idle");
            setError(`${frame.code}: ${frame.message}`);
            break;
          default:
            break;
        }
      };

      ws.onclose = (event) => {
        if (run !== runRef.current) return;
        if (event.code === CLOSE_TOKEN_EXPIRED || event.code === CLOSE_AUTH_FAILED) {
          release();
          setState("off");
          setPhase("idle");
          onAuthExpiredRef.current();
          return;
        }
        if (event.code === CLOSE_ALREADY_ACTIVE) {
          fail("Innoru voice session (vera tab) already active. Adhai Stop pannu.");
          return;
        }
        fail("Voice connection cut aagiduchu. Backend run aagudha paaru, apram Start pannu.");
      };
    } catch (err) {
      const denied = err instanceof DOMException && err.name === "NotAllowedError";
      fail(
        denied
          ? "Mic permission kodukkala. Browser address bar-la mic allow pannu."
          : err instanceof Error
            ? err.message
            : "Voice start aagala",
      );
    }
  }, [token, state, release]);

  // Leaving the page switches the microphone off
  useEffect(() => {
    return () => {
      runRef.current += 1;
      release();
    };
  }, [release]);

  return { state, phase, error, lastHeard, start, stop };
}