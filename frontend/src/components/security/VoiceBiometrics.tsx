"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "@/lib/api";
import {
  deleteVoiceProfile,
  enrollVoice,
  fetchVoiceStatus,
  setConsent,
  VOICE_PURPOSE_FALLBACK,
  verifyVoice,
  type VoiceStatus,
  type VoiceVerifyResult,
} from "@/lib/securityApi";

const RECORD_MS = 4000;
const TARGET_RATE = 16_000; // backend accepts only 16 kHz, mono, 16-bit WAV

function encodeWav(samples: Float32Array, rate: number): Blob {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  };
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((s, i) => {
    const clipped = Math.max(-1, Math.min(1, s));
    view.setInt16(44 + i * 2, clipped * 32767, true);
  });
  return new Blob([view], { type: "audio/wav" });
}

async function recordWav(): Promise<Blob> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const context = new AudioContext({ sampleRate: TARGET_RATE });
  try {
    const recorder = new MediaRecorder(stream);
    const parts: Blob[] = [];
    recorder.ondataavailable = (e) => parts.push(e.data);
    const stopped = new Promise<void>((resolve) => {
      recorder.onstop = () => resolve();
    });
    recorder.start();
    await new Promise((resolve) => window.setTimeout(resolve, RECORD_MS));
    recorder.stop();
    await stopped;
    // decodeAudioData resamples to the context rate (16 kHz)
    const audio = await context.decodeAudioData(await new Blob(parts).arrayBuffer());
    return encodeWav(audio.getChannelData(0), audio.sampleRate);
  } finally {
    stream.getTracks().forEach((track) => track.stop());
    await context.close();
  }
}

interface Props {
  token: string;
  onAuthExpired: () => void;
  refreshKey: number;
  onChanged: () => void;
}

export default function VoiceBiometrics({ token, onAuthExpired, refreshKey, onChanged }: Props) {
  const [status, setStatus] = useState<VoiceStatus | null>(null);
  const [samples, setSamples] = useState<Blob[]>([]);
  const [result, setResult] = useState<VoiceVerifyResult | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const alive = useRef(true);

  const fail = useCallback(
    (err: unknown) => {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      setError(err instanceof Error ? err.message : "Voice action fail aachu.");
    },
    [onAuthExpired],
  );

  useEffect(() => {
    alive.current = true;
    fetchVoiceStatus(token)
      .then((value) => {
        if (!alive.current) return;
        setStatus(value);
        if (!value.consent) {
          setSamples([]);
          setResult(null);
        }
      })
      .catch(fail);
    return () => {
      alive.current = false;
    };
  }, [token, refreshKey, fail]);

  async function run(label: string, action: () => Promise<void>) {
    setBusy(label);
    setError(null);
    try {
      await action();
    } catch (err) {
      fail(err);
    } finally {
      setBusy(null);
    }
  }

  const changeConsent = (granted: boolean) =>
    run("Saving...", async () => {
      await setConsent(token, VOICE_PURPOSE_FALLBACK, granted);
      if (!granted) {
        setSamples([]);
        setResult(null);
      }
      onChanged();
    });

  const addSample = () =>
    run("Recording 4 seconds... pesunga", async () => {
      const blob = await recordWav();
      setSamples((old) => [...old, blob]);
    });

  const enroll = () =>
    run("Enrolling...", async () => {
      setStatus(await enrollVoice(token, samples));
      setSamples([]);
      setResult(null);
      onChanged();
    });

  const verify = () =>
    run("Recording 4 seconds... pesunga", async () => {
      setResult(null);
      setResult(await verifyVoice(token, await recordWav()));
      onChanged();
    });

  const remove = () =>
    run("Deleting...", async () => {
      await deleteVoiceProfile(token);
      setResult(null);
      onChanged();
    });

  const button =
    "rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800 disabled:opacity-40";

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
      <h2 className="mb-2 text-sm font-semibold text-slate-200">
        Voice biometrics (experimental)
      </h2>
      <p className="mb-3 text-xs text-amber-300">
        Idhu simple voice comparison. Recording or similar voice-a vechu emaathalaam; accuracy
        measure pannala. Edhaiyum protect panna use pannaadhu. Audio save aagaadhu, oru number
        vector mattum.
      </p>

      {error && (
        <p role="alert" className="mb-3 rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          {error}
        </p>
      )}

      {status && (
        <div className="flex flex-col gap-3 text-sm">
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={status.consent}
              disabled={busy !== null}
              onChange={(e) => void changeConsent(e.target.checked)}
            />
            En voiceprint save panna consent tharen (untick panna profile delete aagum)
          </label>

          <p className="text-xs text-slate-400">
            Profile: {status.enrolled ? `enrolled (${status.sample_count} samples)` : "illa"}
          </p>

          {status.consent && (
            <div className="flex flex-wrap items-center gap-2">
              <button
                className={button}
                disabled={busy !== null || samples.length >= status.max_samples}
                onClick={() => void addSample()}
              >
                Record sample ({samples.length}/{status.min_samples})
              </button>
              <button
                className={button}
                disabled={busy !== null || samples.length < status.min_samples}
                onClick={() => void enroll()}
              >
                Enroll
              </button>
              <button
                className={button}
                disabled={busy !== null || samples.length === 0}
                onClick={() => setSamples([])}
              >
                Clear samples
              </button>
              <button
                className={button}
                disabled={busy !== null || !status.enrolled}
                onClick={() => void verify()}
              >
                Verify my voice
              </button>
              <button
                className={button}
                disabled={busy !== null || !status.enrolled}
                onClick={() => void remove()}
              >
                Delete profile
              </button>
            </div>
          )}

          {busy && <p className="text-xs text-indigo-300">{busy}</p>}

          {result && (
            <p className={result.match ? "text-emerald-300" : "text-amber-300"}>
              {result.match ? "Match" : "No match"}: score {result.score.toFixed(3)} (threshold{" "}
              {result.threshold})
            </p>
          )}
        </div>
      )}
    </section>
  );
}