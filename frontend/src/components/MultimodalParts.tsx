"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { ApiError } from "@/lib/api";
import type { Scene } from "@/lib/multimodalTypes";

// Small shared pieces for the Multimodal Studio (Phase 22C).

export function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
  if (bytes >= 1024) {
    return `${Math.round(bytes / 1024)} KB`;
  }
  return `${bytes} B`;
}

// The server checks the limits too; this only saves a useless upload.
export function sizeProblem(file: File, limit: number | undefined, what: string): string | null {
  if (limit !== undefined && file.size > limit) {
    return `${what} romba perusu (${formatBytes(file.size)}). Limit ${formatBytes(limit)}.`;
  }
  return null;
}

export function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

// Reads the chosen file as a data URL for the preview. A data URL needs no revoking, and
// setState is only called from the FileReader callback (never directly inside the effect).
// The name stays "useObjectUrl" so the tab components did not need to change.
export function useObjectUrl(file: File | null): string | null {
  const [loaded, setLoaded] = useState<{ file: File; url: string } | null>(null);

  useEffect(() => {
    if (!file) {
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setLoaded({ file, url: reader.result });
      }
    };
    reader.readAsDataURL(file);
    return () => {
      reader.onload = null;
      reader.abort();
    };
  }, [file]);

  // Only show a preview that belongs to the current file.
  return loaded !== null && loaded.file === file ? loaded.url : null;
}

export interface RequestState<T> {
  loading: boolean;
  error: string | null;
  result: T | null;
  run: (job: (signal: AbortSignal) => Promise<T>) => Promise<void>;
  cancel: () => void;
  reset: () => void;
}

// One request at a time per tab, with a Cancel button and the same 401 handling as other pages.
export function useRequest<T>(onAuthExpired: () => void): RequestState<T> {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<T | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const run = useCallback(
    async (job: (signal: AbortSignal) => Promise<T>) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      setLoading(true);
      setError(null);
      setResult(null);
      try {
        const data = await job(controller.signal);
        if (abortRef.current === controller) {
          setResult(data);
        }
      } catch (err) {
        if (abortRef.current !== controller) {
          return; // a newer request replaced this one
        }
        if (err instanceof DOMException && err.name === "AbortError") {
          setError("Request cancel pannitaen.");
        } else if (err instanceof ApiError && err.status === 401) {
          onAuthExpired();
        } else {
          setError(err instanceof Error ? err.message : "Request fail aachu");
        }
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
          setLoading(false);
        }
      }
    },
    [onAuthExpired],
  );

  const cancel = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setLoading(false);
    setError(null);
    setResult(null);
  }, []);

  useEffect(
    () => () => {
      abortRef.current?.abort();
    },
    [],
  );

  return { loading, error, result, run, cancel, reset };
}

export function ErrorBox({ message }: { message: string | null }) {
  if (!message) {
    return null;
  }
  return (
    <p role="alert" className="rounded-lg border border-red-800 bg-red-950 p-2 text-sm text-red-200">
      {message}
    </p>
  );
}

export function Card({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-2 rounded-lg border border-slate-700 p-3">
      {title ? <h3 className="text-sm font-semibold">{title}</h3> : null}
      {children}
    </section>
  );
}

export function Chip({ children, tone = "plain" }: { children: ReactNode; tone?: "plain" | "good" | "warn" | "bad" }) {
  const colours = {
    plain: "border-slate-600 text-slate-200",
    good: "border-emerald-700 bg-emerald-950 text-emerald-200",
    warn: "border-amber-700 bg-amber-950 text-amber-200",
    bad: "border-red-800 bg-red-950 text-red-200",
  };
  return <span className={`rounded-full border px-2 py-0.5 text-xs ${colours[tone]}`}>{children}</span>;
}

export function LimitList({ items }: { items: string[] }) {
  if (items.length === 0) {
    return null;
  }
  return (
    <ul className="list-disc pl-5 text-xs text-slate-400">
      {items.map((item) => (
        <li key={item}>{item}</li>
      ))}
    </ul>
  );
}

export function FilePicker(props: {
  id: string;
  label: string;
  accept: string;
  file: File | null;
  onFile: (file: File | null) => void;
  hint: string;
}) {
  const { id, label, accept, file, onFile, hint } = props;
  return (
    <div className="flex flex-col gap-1">
      <label htmlFor={id} className="text-sm font-medium">
        {label}
      </label>
      <input
        id={id}
        type="file"
        accept={accept}
        onChange={(event) => onFile(event.target.files?.[0] ?? null)}
        className="text-sm file:mr-3 file:rounded-lg file:border file:border-slate-700 file:bg-slate-900 file:px-3 file:py-1 file:text-slate-200 hover:file:bg-slate-800"
      />
      <p className="text-xs text-slate-400">{file ? `${file.name} (${formatBytes(file.size)})` : hint}</p>
    </div>
  );
}

export function ConfSlider({ value, onChange }: { value: number; onChange: (value: number) => void }) {
  return (
    <div className="flex flex-col gap-1">
      <label htmlFor="mm-conf" className="text-sm font-medium">
        Detection confidence: {value.toFixed(2)}
      </label>
      <input
        id="mm-conf"
        type="range"
        min={0.05}
        max={0.95}
        step={0.05}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      <p className="text-xs text-slate-400">
        Kuraivaa vacha adhigam objects (false ones-um) varum. Adhigam vacha confident ones mattum.
      </p>
    </div>
  );
}

export function ActionRow(props: {
  label: string;
  busyLabel: string;
  loading: boolean;
  onRun: () => void;
  onCancel: () => void;
}) {
  const { label, busyLabel, loading, onRun, onCancel } = props;
  return (
    <div className="flex flex-wrap items-center gap-2">
      <button
        type="button"
        onClick={onRun}
        disabled={loading}
        className="rounded-lg border border-indigo-500 bg-indigo-950 px-4 py-1.5 text-sm disabled:opacity-50"
      >
        {loading ? busyLabel : label}
      </button>
      {loading ? (
        <button
          type="button"
          onClick={onCancel}
          className="rounded-lg border border-slate-700 px-3 py-1.5 text-sm hover:bg-slate-800"
        >
          Cancel
        </button>
      ) : null}
    </div>
  );
}

// The image with the detected boxes drawn on top (positions are percentages of the real image size).
export function ImageWithBoxes({ src, scene }: { src: string; scene: Scene | null }) {
  return (
    <div className="relative mx-auto w-full max-w-md overflow-hidden rounded-lg border border-slate-700">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={src} alt="Selected preview" className="block h-auto w-full" />
      {scene
        ? scene.objects.map((obj) => (
            <div
              key={obj.index}
              className="pointer-events-none absolute border-2 border-emerald-400"
              style={{
                left: `${(obj.box.x1 / scene.width) * 100}%`,
                top: `${(obj.box.y1 / scene.height) * 100}%`,
                width: `${((obj.box.x2 - obj.box.x1) / scene.width) * 100}%`,
                height: `${((obj.box.y2 - obj.box.y1) / scene.height) * 100}%`,
              }}
            >
              <span className="absolute left-0 top-0 bg-emerald-500 px-1 text-[10px] font-semibold text-black">
                {obj.name} {percent(obj.confidence)}
              </span>
            </div>
          ))
        : null}
    </div>
  );
}

const MAX_RELATIONS_SHOWN = 12;

export function SceneView({ scene }: { scene: Scene }) {
  const shown = scene.relations.slice(0, MAX_RELATIONS_SHOWN);
  return (
    <div className="flex flex-col gap-3">
      <p className="text-sm">{scene.summary}</p>
      <div className="flex flex-wrap gap-2">
        {Object.entries(scene.counts).map(([label, count]) => (
          <Chip key={label}>
            {label}: {count}
          </Chip>
        ))}
      </div>
      {scene.objects.length > 0 ? (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <caption className="sr-only">Detected objects</caption>
            <thead className="text-slate-400">
              <tr>
                <th scope="col" className="py-1 pr-3">Object</th>
                <th scope="col" className="py-1 pr-3">Confidence</th>
                <th scope="col" className="py-1 pr-3">Region</th>
                <th scope="col" className="py-1">Size</th>
              </tr>
            </thead>
            <tbody>
              {scene.objects.map((obj) => (
                <tr key={obj.index} className="border-t border-slate-800">
                  <td className="py-1 pr-3">{obj.name}</td>
                  <td className="py-1 pr-3">{percent(obj.confidence)}</td>
                  <td className="py-1 pr-3">{obj.region}</td>
                  <td className="py-1">{obj.size}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
      {shown.length > 0 ? (
        <ul className="list-disc pl-5 text-xs text-slate-300">
          {shown.map((rel) => (
            <li key={`${rel.subject}-${rel.predicate}-${rel.object}`}>{rel.text}</li>
          ))}
          {scene.relations.length > shown.length ? (
            <li className="text-slate-400">+{scene.relations.length - shown.length} more</li>
          ) : null}
        </ul>
      ) : null}
      <LimitList items={scene.limitations} />
    </div>
  );
}