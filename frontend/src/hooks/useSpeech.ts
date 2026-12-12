"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "@/lib/api";
import { fetchSpeech } from "@/lib/ttsApi";
import type { SpeakBody } from "@/lib/ttsTypes";

export type SpeechState = "idle" | "loading" | "playing";

interface Options {
  token: string | null;
  // Called when the token is no longer valid: the app must log out.
  onAuthExpired: () => void;
}

// One audio at a time: a new speak() stops the previous one first.
export function useSpeech({ token, onAuthExpired }: Options) {
  const [state, setState] = useState<SpeechState>("idle");
  const [error, setError] = useState<string | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const urlRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  // Every speak() or stop() bumps this, so a late answer of an old request is ignored
  const runRef = useRef(0);
  const onAuthExpiredRef = useRef(onAuthExpired);

  useEffect(() => {
    onAuthExpiredRef.current = onAuthExpired;
  }, [onAuthExpired]);

  const release = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    const audio = audioRef.current;
    if (audio) {
      audio.onended = null;
      audio.onerror = null;
      audio.pause();
      audioRef.current = null;
    }
    if (urlRef.current) {
      URL.revokeObjectURL(urlRef.current);
      urlRef.current = null;
    }
  }, []);

  const stop = useCallback(() => {
    runRef.current += 1;
    release();
    setState("idle");
  }, [release]);

  const speak = useCallback(
    async (body: SpeakBody): Promise<void> => {
      if (!token) return;
      runRef.current += 1;
      const run = runRef.current;
      release();
      setError(null);
      setState("loading");

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const blob = await fetchSpeech(token, body, controller.signal);
        if (run !== runRef.current) return;

        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        urlRef.current = url;
        audioRef.current = audio;

        audio.onended = () => {
          if (run !== runRef.current) return;
          release();
          setState("idle");
        };
        audio.onerror = () => {
          if (run !== runRef.current) return;
          release();
          setState("idle");
          setError("Audio play aagala. Browser audio-va support pannudha check pannu.");
        };

        await audio.play();
        if (run === runRef.current) setState("playing");
      } catch (err) {
        // A newer speak() or stop() already took over
        if (run !== runRef.current) return;
        release();
        setState("idle");
        if (err instanceof ApiError && err.status === 401) {
          onAuthExpiredRef.current();
          return;
        }
        setError(err instanceof Error ? err.message : "Speak aagala");
      }
    },
    [token, release],
  );

  // Leaving the page stops the sound and cancels a running request
  useEffect(() => {
    return () => {
      runRef.current += 1;
      release();
    };
  }, [release]);

  return { state, error, speak, stop };
}