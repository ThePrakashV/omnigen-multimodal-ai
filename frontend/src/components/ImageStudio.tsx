"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FormEvent,
} from "react";
import {
  ApiError,
  cancelImageJob,
  deleteImageJob,
  fetchImageFile,
  fetchImageJobs,
  fetchImageStatus,
  generateImage,
} from "@/lib/api";
import { useImageEvents } from "@/hooks/useImageEvents";
import type {
  ConnectionStatus,
  ImageEngineStatus,
  ImageFrame,
  ImageJob,
} from "@/lib/types";

interface Props {
  token: string;
  // Called when the backend says the login token is no longer valid.
  onAuthExpired: () => void;
}

// Same limits as the backend defaults (multiple of 64, 256 to 768).
const MAX_PROMPT = 500;
const SIZES = [256, 320, 384, 448, 512, 576, 640, 704, 768];

const STATUS_BADGE: Record<ConnectionStatus, { label: string; cls: string }> = {
  connecting: { label: "Connecting...", cls: "bg-amber-950 text-amber-300" },
  open: { label: "Live", cls: "bg-emerald-950 text-emerald-300" },
  reconnecting: { label: "Reconnecting...", cls: "bg-amber-950 text-amber-300" },
  replaced: { label: "Replaced", cls: "bg-red-950 text-red-300" },
};

function isActive(job: ImageJob): boolean {
  return job.status === "queued" || job.status === "running";
}

function formatSeconds(ms: number | null): string {
  if (ms === null) return "";
  return `${(ms / 1000).toFixed(1)} s`;
}

export default function ImageStudio({ token, onAuthExpired }: Props) {
  // Order form
  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("");
  const [width, setWidth] = useState(512);
  const [height, setHeight] = useState(512);
  const [steps, setSteps] = useState(2);
  const [cfg, setCfg] = useState(1);
  const [seedText, setSeedText] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Jobs and engine
  const [jobs, setJobs] = useState<ImageJob[]>([]);
  const [engine, setEngine] = useState<ImageEngineStatus | null>(null);
  const [engineError, setEngineError] = useState<string | null>(null);
  const [images, setImages] = useState<Record<string, string>>({});
  const [refreshKey, setRefreshKey] = useState(0);
  const [engineKey, setEngineKey] = useState(0);

  // Blob URLs we created (job id to URL), so they can be freed later.
  const urlsRef = useRef<Map<string, string>>(new Map());
  const loadingRef = useRef<Set<string>>(new Set());
  const jobsRef = useRef<ImageJob[]>([]);
  const disposedRef = useRef(false);

  const handleError = useCallback(
    (err: unknown, fallback: string) => {
      if (err instanceof ApiError && err.status === 401) {
        onAuthExpired();
        return;
      }
      setError(err instanceof Error ? err.message : fallback);
    },
    [onAuthExpired],
  );

  useEffect(() => {
    jobsRef.current = jobs;
  }, [jobs]);

  // Free every blob URL when the page closes.
  useEffect(() => {
    disposedRef.current = false;
    const urls = urlsRef.current;
    return () => {
      disposedRef.current = true;
      urls.forEach((u) => URL.revokeObjectURL(u));
      urls.clear();
    };
  }, []);

  // Load the job list. setState happens only inside promise callbacks.
  useEffect(() => {
    let cancelled = false;
    fetchImageJobs(token)
      .then((data) => {
        if (!cancelled) setJobs(data.jobs);
      })
      .catch((err: unknown) => {
        if (!cancelled) handleError(err, "Jobs load aagala");
      });
    return () => {
      cancelled = true;
    };
  }, [token, refreshKey, handleError]);

  // Load the engine status (is ComfyUI running, is the model there).
  useEffect(() => {
    let cancelled = false;
    fetchImageStatus(token)
      .then((data) => {
        if (cancelled) return;
        setEngine(data);
        setEngineError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) {
          onAuthExpired();
          return;
        }
        setEngineError(
          err instanceof Error ? err.message : "Engine status load aagala",
        );
      });
    return () => {
      cancelled = true;
    };
  }, [token, engineKey, onAuthExpired]);

  // Download the PNG of every finished job once (it needs the login token).
  useEffect(() => {
    for (const job of jobs) {
      if (job.status !== "succeeded") continue;
      if (urlsRef.current.has(job.job_id) || loadingRef.current.has(job.job_id)) {
        continue;
      }
      loadingRef.current.add(job.job_id);
      fetchImageFile(token, job.job_id)
        .then((blob) => {
          if (disposedRef.current) return;
          const url = URL.createObjectURL(blob);
          urlsRef.current.set(job.job_id, url);
          setImages((prev) => ({ ...prev, [job.job_id]: url }));
        })
        .catch(() => {
          // the card keeps showing "Image load aagala" until the next refresh
        })
        .finally(() => {
          loadingRef.current.delete(job.job_id);
        });
    }
  }, [jobs, token]);

  // A frame from the WebSocket (an event, not an effect).
  const handleFrame = useCallback((frame: ImageFrame) => {
    const known = jobsRef.current.some((j) => j.job_id === frame.job_id);
    if (!known) {
      // Job from another tab, or the frame came before our own order response.
      setRefreshKey((k) => k + 1);
      return;
    }
    setJobs((prev) =>
      prev.map((job): ImageJob => {
        if (job.job_id !== frame.job_id) return job;
        switch (frame.type) {
          case "image_status":
            return { ...job, status: frame.status };
          case "image_progress":
            return {
              ...job,
              status: "running",
              step: frame.step,
              max_steps: frame.max_steps,
            };
          case "image_done":
            return {
              ...job,
              status: "succeeded",
              elapsed_ms: frame.elapsed_ms,
              image_url: frame.image_url,
            };
          case "image_error":
            return {
              ...job,
              status: "failed",
              error_code: frame.code,
              error: frame.message,
            };
          case "image_cancelled":
            return { ...job, status: "cancelled" };
          default:
            return job;
        }
      }),
    );
  }, []);

  const handleReconnected = useCallback(() => {
    // Events may have been missed while the socket was down.
    setRefreshKey((k) => k + 1);
  }, []);

  const { status: wsStatus, reconnect } = useImageEvents({
    token,
    onAuthExpired,
    onEvent: handleFrame,
    onReconnected: handleReconnected,
  });

  // Safety net: while a job is active and the socket is not open, ask the server every 3 s.
  const hasActive = jobs.some(isActive);
  useEffect(() => {
    if (!hasActive || wsStatus === "open") return;
    const timer = setInterval(() => {
      fetchImageJobs(token)
        .then((data) => setJobs(data.jobs))
        .catch(() => {
          // try again on the next tick
        });
    }, 3000);
    return () => clearInterval(timer);
  }, [hasActive, wsStatus, token]);

  async function onSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const text = prompt.trim();
    if (!text || submitting) return;

    let seed: number | undefined;
    if (seedText.trim() !== "") {
      const parsed = Number(seedText);
      if (!Number.isInteger(parsed) || parsed < 0 || parsed > 4294967295) {
        setError("Seed 0 to 4294967295 naduvula oru full number-ah irukkanum.");
        return;
      }
      seed = parsed;
    }
    const safeSteps = Math.min(10, Math.max(1, Math.round(steps) || 2));
    const safeCfg = Math.min(20, Math.max(0, Number.isFinite(cfg) ? cfg : 1));

    setSubmitting(true);
    setError(null);
    try {
      const job = await generateImage(token, {
        prompt: text,
        negative_prompt: negative.trim(),
        width,
        height,
        steps: safeSteps,
        cfg: safeCfg,
        ...(seed !== undefined ? { seed } : {}),
      });
      // The first frame may already have created the job, so never add it twice.
      setJobs((prev) =>
        prev.some((j) => j.job_id === job.job_id) ? prev : [job, ...prev],
      );
    } catch (err) {
      handleError(err, "Image order panna mudiyala");
    } finally {
      setSubmitting(false);
    }
  }

  async function onCancel(jobId: string) {
    try {
      const job = await cancelImageJob(token, jobId);
      setJobs((prev) => prev.map((j) => (j.job_id === jobId ? job : j)));
    } catch (err) {
      handleError(err, "Cancel aagala");
    }
  }

  async function onDelete(jobId: string) {
    try {
      await deleteImageJob(token, jobId);
      const url = urlsRef.current.get(jobId);
      if (url) {
        URL.revokeObjectURL(url);
        urlsRef.current.delete(jobId);
      }
      setImages((prev) => {
        const next = { ...prev };
        delete next[jobId];
        return next;
      });
      setJobs((prev) => prev.filter((j) => j.job_id !== jobId));
    } catch (err) {
      handleError(err, "Delete aagala");
    }
  }

  function onReuse(job: ImageJob) {
    setPrompt(job.prompt);
    setNegative(job.negative_prompt);
    setWidth(job.width);
    setHeight(job.height);
    setSteps(job.steps);
    setCfg(job.cfg);
    setSeedText(String(job.seed));
    setError(null);
  }

  const badge = STATUS_BADGE[wsStatus];
  const engineReady = engine?.reachable === true && engine.checkpoint_available;

  return (
    <div className="flex flex-col gap-4">
      {/* Engine and connection status */}
      <section className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
        <div className="text-sm">
          {engineError && <span className="text-red-300">{engineError}</span>}
          {!engineError && !engine && (
            <span className="text-slate-400">Engine status check aagudhu...</span>
          )}
          {engine && (
            <span className={engineReady ? "text-emerald-300" : "text-amber-300"}>
              {engine.message}
            </span>
          )}
          {engine && (
            <span className="ml-2 text-xs text-slate-500">
              ({engine.checkpoint})
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <span className={`rounded-full px-3 py-1 text-xs ${badge.cls}`}>
            {badge.label}
          </span>
          <button
            onClick={() => setEngineKey((k) => k + 1)}
            className="rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800"
          >
            Check engine
          </button>
        </div>
      </section>

      {wsStatus === "replaced" && (
        <div className="flex items-center justify-between rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          <span>Vera tab-la OmniGen open aagi indha connection replace aagiduchu.</span>
          <button
            onClick={reconnect}
            className="rounded-lg bg-red-800 px-3 py-1 text-white hover:bg-red-700"
          >
            Reconnect
          </button>
        </div>
      )}

      {/* 1. Order form */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-200">1. Image order pannu</h2>
        <form onSubmit={onSubmit} className="flex flex-col gap-3">
          <div>
            <textarea
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              rows={3}
              maxLength={MAX_PROMPT}
              placeholder="Enna image venum? (English-la ezhudhunaa nalla result varum)"
              className="w-full resize-none rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm outline-none focus:border-indigo-500"
            />
            <p className="text-right text-xs text-slate-500">
              {prompt.length}/{MAX_PROMPT}
            </p>
          </div>

          <input
            value={negative}
            onChange={(e) => setNegative(e.target.value)}
            maxLength={MAX_PROMPT}
            placeholder="Negative prompt (optional): enna varakoodadhu"
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm outline-none focus:border-indigo-500"
          />

          <div className="flex flex-wrap items-center gap-4 text-sm text-slate-300">
            <label className="flex items-center gap-2">
              Width
              <select
                value={width}
                onChange={(e) => setWidth(Number(e.target.value))}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1"
              >
                {SIZES.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-2">
              Height
              <select
                value={height}
                onChange={(e) => setHeight(Number(e.target.value))}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1"
              >
                {SIZES.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-2">
              Steps
              <input
                type="number"
                min={1}
                max={10}
                value={steps}
                onChange={(e) => setSteps(Number(e.target.value))}
                className="w-16 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1"
              />
            </label>
          </div>

          <details className="text-sm text-slate-300">
            <summary className="cursor-pointer text-slate-400">Advanced (cfg, seed)</summary>
            <div className="mt-2 flex flex-wrap items-center gap-4">
              <label className="flex items-center gap-2">
                CFG
                <input
                  type="number"
                  min={0}
                  max={20}
                  step={0.1}
                  value={cfg}
                  onChange={(e) => setCfg(Number(e.target.value))}
                  className="w-20 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1"
                />
              </label>
              <label className="flex items-center gap-2">
                Seed
                <input
                  value={seedText}
                  onChange={(e) => setSeedText(e.target.value)}
                  inputMode="numeric"
                  placeholder="random"
                  className="w-36 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1"
                />
              </label>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              sd-turbo-ku steps 1 to 4, cfg 1.0 sari. Same seed + same settings = same image.
            </p>
          </details>

          {error && (
            <p role="alert" className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
              {error}
            </p>
          )}

          <div className="flex items-center gap-3">
            <button
              type="submit"
              disabled={submitting || !prompt.trim()}
              className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium hover:bg-indigo-500 disabled:opacity-50"
            >
              {submitting ? "Ordering..." : "Generate"}
            </button>
            <p className="text-xs text-slate-500">
              CPU-la oru image konjam nimisham edukkalaam. Max 2 orders oru nerathula.
            </p>
          </div>
        </form>
      </section>

      {/* 2. Jobs and gallery */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-200">
          2. Un images ({jobs.length})
        </h2>

        {jobs.length === 0 && (
          <p className="text-sm text-slate-500">Innum image order pannala.</p>
        )}

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          {jobs.map((job) => {
            const url = images[job.job_id];
            const percent =
              job.max_steps > 0 ? Math.round((job.step / job.max_steps) * 100) : 0;
            return (
              <article
                key={job.job_id}
                className="flex flex-col gap-2 rounded-xl border border-slate-800 bg-slate-900 p-3"
              >
                {job.status === "succeeded" && url && (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    src={url}
                    alt={job.prompt}
                    className="h-auto w-full rounded-lg"
                  />
                )}
                {job.status === "succeeded" && !url && (
                  <p className="text-sm text-slate-500">Image load aagudhu...</p>
                )}

                {isActive(job) && (
                  <div className="flex flex-col gap-1">
                    <p className="text-sm text-slate-300">
                      {job.status === "queued"
                        ? "Queue-la irukku..."
                        : job.max_steps > 0
                          ? `Generating... step ${job.step}/${job.max_steps}`
                          : "Model load aagudhu, first step varum varai wait pannu..."}
                    </p>
                    <div
                      role="progressbar"
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={percent}
                      className="h-2 w-full overflow-hidden rounded-full bg-slate-800"
                    >
                      <div
                        className={`h-full bg-indigo-500 ${
                          job.status === "running" && job.max_steps === 0
                            ? "w-full animate-pulse"
                            : ""
                        }`}
                        style={
                          job.max_steps > 0 ? { width: `${percent}%` } : undefined
                        }
                      />
                    </div>
                  </div>
                )}

                {job.status === "failed" && (
                  <p className="rounded-lg bg-red-950 px-2 py-1 text-sm text-red-300">
                    {job.error ?? "Image generation failed"}
                  </p>
                )}
                {job.status === "cancelled" && (
                  <p className="text-sm text-slate-500">Cancelled</p>
                )}

                <p className="line-clamp-2 text-sm text-slate-200">{job.prompt}</p>
                <p className="text-xs text-slate-500">
                  {job.width}x{job.height} · {job.steps} steps · cfg {job.cfg} · seed{" "}
                  {job.seed}
                  {job.elapsed_ms !== null && ` · ${formatSeconds(job.elapsed_ms)}`}
                </p>

                <div className="flex flex-wrap gap-2">
                  {isActive(job) && (
                    <button
                      onClick={() => onCancel(job.job_id)}
                      className="rounded-lg bg-red-700 px-3 py-1 text-xs font-medium hover:bg-red-600"
                    >
                      Cancel
                    </button>
                  )}
                  {job.status === "succeeded" && url && (
                    <a
                      href={url}
                      download={`omnigen-${job.job_id.slice(0, 8)}.png`}
                      className="rounded-lg border border-slate-700 px-3 py-1 text-xs hover:bg-slate-800"
                    >
                      Download
                    </a>
                  )}
                  <button
                    onClick={() => onReuse(job)}
                    className="rounded-lg border border-slate-700 px-3 py-1 text-xs hover:bg-slate-800"
                  >
                    Reuse settings
                  </button>
                  {!isActive(job) && (
                    <button
                      onClick={() => onDelete(job.job_id)}
                      className="rounded-lg border border-slate-700 px-3 py-1 text-xs hover:bg-slate-800"
                    >
                      Delete
                    </button>
                  )}
                </div>
              </article>
            );
          })}
        </div>
      </section>
    </div>
  );
}