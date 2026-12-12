"use client";

import { useEffect, useState } from "react";
import { useSpeech } from "@/hooks/useSpeech";
import { ApiError } from "@/lib/api";
import { fetchTtsStatus, fetchTtsVoices } from "@/lib/ttsApi";
import {
  loadTtsSettings,
  saveTtsSettings,
  type TtsSettings,
} from "@/lib/ttsSettings";
import type { TtsStatus, TtsVoiceList } from "@/lib/ttsTypes";

const MAX_CHARS = 2000;
const SAMPLE_TEXT =
  "Hello! This is the OmniGen voice test. I can read your chat answers aloud.";

interface Props {
  token: string;
  onAuthExpired: () => void;
}

export default function VoicePanel({ token, onAuthExpired }: Props) {
  const [status, setStatus] = useState<TtsStatus | null>(null);
  const [voices, setVoices] = useState<TtsVoiceList | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  // This panel is only drawn after login on the client, so reading the browser
  // storage in the initial state is safe (no server/browser mismatch).
  const [settings, setSettings] = useState<TtsSettings>(() => loadTtsSettings());
  const [text, setText] = useState(SAMPLE_TEXT);

  const speech = useSpeech({ token, onAuthExpired });

  useEffect(() => {
    let cancelled = false;

    Promise.all([fetchTtsStatus(token), fetchTtsVoices(token)])
      .then(([st, vs]) => {
        if (cancelled) return;
        setStatus(st);
        setVoices(vs);
        setLoadError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) {
          onAuthExpired();
          return;
        }
        setLoadError(
          err instanceof Error ? err.message : "Voice info load aagala",
        );
      });

    return () => {
      cancelled = true;
    };
  }, [token, onAuthExpired]);

  function update(patch: Partial<TtsSettings>) {
    const next = { ...settings, ...patch };
    setSettings(next);
    saveTtsSettings(next);
  }

  // A remembered voice that no longer exists on the server falls back to the default
  const selectedVoice = voices?.voices.some((v) => v.name === settings.voice)
    ? settings.voice
    : "";
  const busy = speech.state !== "idle";
  const noVoice = status !== null && !status.default_voice_exists;
  const canSpeak = text.trim().length > 0 && !noVoice && status !== null;

  function onSpeak() {
    void speech.speak({
      text,
      voice: selectedVoice || undefined,
      speed: settings.speed,
      volume: settings.volume,
    });
  }

  return (
    <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
      {loadError && (
        <p role="alert" className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          {loadError}
        </p>
      )}

      {noVoice && (
        <p className="rounded-lg bg-amber-950 px-3 py-2 text-sm text-amber-300">
          Default voice file models\piper-la illa. Voice download pannu.
        </p>
      )}

      {status && (
        <p className="text-xs text-slate-400">
          Voices found: {status.voices_found} · Default: {status.default_voice} ·
          Loaded: {status.loaded_voice ?? "none (first Speak-la load aagum)"}
        </p>
      )}

      <div className="grid gap-4 md:grid-cols-3">
        <label className="flex flex-col gap-1 text-sm text-slate-300">
          Voice
          <select
            value={selectedVoice}
            onChange={(e) => update({ voice: e.target.value })}
            disabled={busy || !voices}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-sm"
          >
            <option value="">
              Default{voices ? ` (${voices.default_voice})` : ""}
            </option>
            {voices?.voices.map((v) => (
              <option key={v.name} value={v.name}>
                {v.name} ({v.language}
                {v.sample_rate ? `, ${v.sample_rate} Hz` : ""})
              </option>
            ))}
          </select>
        </label>

        <label className="flex flex-col gap-1 text-sm text-slate-300">
          Speed: {settings.speed.toFixed(1)}x
          <input
            type="range"
            min={0.5}
            max={2}
            step={0.1}
            value={settings.speed}
            onChange={(e) => update({ speed: Number(e.target.value) })}
            disabled={busy}
          />
        </label>

        <label className="flex flex-col gap-1 text-sm text-slate-300">
          Volume: {settings.volume.toFixed(1)}x
          <input
            type="range"
            min={0.1}
            max={2}
            step={0.1}
            value={settings.volume}
            onChange={(e) => update({ volume: Number(e.target.value) })}
            disabled={busy}
          />
        </label>
      </div>

      <div className="space-y-1">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={5}
          maxLength={MAX_CHARS}
          aria-label="Text to speak"
          placeholder="Speak panna vendiya text..."
          className="w-full resize-y rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm outline-none focus:border-indigo-500"
        />
        <p className="text-right text-xs text-slate-500">
          {text.length} / {MAX_CHARS}
        </p>
      </div>

      {speech.error && (
        <p role="alert" className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          {speech.error}
        </p>
      )}

      <div className="flex items-center gap-3">
        {busy ? (
          <button
            type="button"
            onClick={speech.stop}
            className="rounded-lg bg-red-700 px-4 py-2 text-sm font-medium hover:bg-red-600"
          >
            Stop
          </button>
        ) : (
          <button
            type="button"
            onClick={onSpeak}
            disabled={!canSpeak}
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium hover:bg-indigo-500 disabled:opacity-50"
          >
            Speak
          </button>
        )}
        <span className="text-sm text-slate-400" aria-live="polite">
          {speech.state === "loading" && "Voice generate aagudhu..."}
          {speech.state === "playing" && "Pesikittu irukku..."}
        </span>
      </div>

      <p className="text-xs text-slate-500">
        Ippo English voice mattum irukku. Markdown (** ## code blocks) speak
        pannum munnaadi remove aagum. Pitch control Piper-la native-a illa.
      </p>
    </section>
  );
}