"use client";

import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { ApiError, detectObjects, processImage } from "@/lib/api";
import type { VisionOp, VisionResult } from "@/lib/types";

interface Props {
  token: string;
  // Called when the backend says the login token is no longer valid.
  onAuthExpired: () => void;
}

// Same as the backend default VISION_MAX_UPLOAD_BYTES (5 MB).
const MAX_BYTES = 5 * 1024 * 1024;
const ACCEPT = "image/jpeg,image/png,image/webp,image/bmp";
const COLORS = [
  "#ef4444",
  "#f59e0b",
  "#22c55e",
  "#06b6d4",
  "#d946ef",
  "#14b8a6",
  "#a78bfa",
  "#f97316",
];
const OPS: { value: VisionOp; label: string }[] = [
  { value: "grayscale", label: "Grayscale" },
  { value: "blur", label: "Blur" },
  { value: "edges", label: "Edges (Canny)" },
  { value: "resize", label: "Resize" },
];

function formatSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function VisionPanel({ token, onAuthExpired }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [confPercent, setConfPercent] = useState(25);
  const [detected, setDetected] = useState<VisionResult | null>(null);

  const [op, setOp] = useState<VisionOp>("grayscale");
  const [width, setWidth] = useState(640);
  const [kernel, setKernel] = useState(9);
  const [processed, setProcessed] = useState<{ url: string; op: VisionOp } | null>(
    null,
  );

  const [busy, setBusy] = useState<"detect" | "process" | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Every blob URL we create is remembered here, so we can free the memory later.
  const urlsRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    const urls = urlsRef.current;
    return () => {
      urls.forEach((u) => URL.revokeObjectURL(u));
      urls.clear();
    };
  }, []);

  function makeUrl(blob: Blob): string {
    const url = URL.createObjectURL(blob);
    urlsRef.current.add(url);
    return url;
  }

  function dropUrl(url: string | null) {
    if (!url) return;
    URL.revokeObjectURL(url);
    urlsRef.current.delete(url);
  }

  function handleError(err: unknown, fallback: string) {
    if (err instanceof ApiError && err.status === 401) {
      onAuthExpired();
      return;
    }
    setError(err instanceof Error ? err.message : fallback);
  }

  function onFileChange(e: ChangeEvent<HTMLInputElement>) {
    const picked = e.target.files?.[0];
    // Reset the input so the same file can be chosen again later.
    e.target.value = "";
    if (!picked) return;

    if (!picked.type.startsWith("image/")) {
      setError("Image file mattum select pannu (JPG, PNG, WebP, BMP).");
      return;
    }
    if (picked.size > MAX_BYTES) {
      setError(`File romba periyadhu (${formatSize(picked.size)}). Limit 5 MB.`);
      return;
    }

    dropUrl(previewUrl);
    if (processed) dropUrl(processed.url);
    setError(null);
    setDetected(null);
    setProcessed(null);
    setFile(picked);
    setPreviewUrl(makeUrl(picked));
  }

  async function onDetect() {
    if (!file || busy) return;
    setBusy("detect");
    setError(null);
    try {
      const result = await detectObjects(token, file, confPercent / 100);
      setDetected(result);
    } catch (err) {
      handleError(err, "Detection aagala");
    } finally {
      setBusy(null);
    }
  }

  async function onProcess() {
    if (!file || busy) return;
    if (op === "blur" && kernel % 2 === 0) {
      setError("Blur kernel odd number-ah irukkanum (3, 5, 7, 9 ...).");
      return;
    }
    const safeWidth = Math.min(4000, Math.max(16, Math.round(width) || 640));
    const options =
      op === "resize" ? { width: safeWidth } : op === "blur" ? { kernel } : {};

    setBusy("process");
    setError(null);
    try {
      const blob = await processImage(token, file, op, options);
      const url = makeUrl(blob);
      if (processed) dropUrl(processed.url);
      setProcessed({ url, op });
    } catch (err) {
      handleError(err, "Image process aagala");
    } finally {
      setBusy(null);
    }
  }

  // Sizes for the boxes and labels scale with the picture, so they look right on any image.
  const fontSize = detected ? Math.max(12, Math.round(detected.width / 45)) : 14;
  const stroke = detected ? Math.max(2, Math.round(detected.width / 400)) : 2;

  return (
    <div className="flex flex-col gap-4">
      {/* 1. Upload */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-200">1. Image select pannu</h2>
        <div className="flex flex-wrap items-center gap-3">
          <label className="cursor-pointer rounded-lg border border-slate-700 px-3 py-2 text-sm hover:bg-slate-800">
            Choose image
            <input
              type="file"
              accept={ACCEPT}
              onChange={onFileChange}
              disabled={busy !== null}
              className="hidden"
            />
          </label>
          <span className="text-sm text-slate-400">
            {file ? `${file.name} (${formatSize(file.size)})` : "Image innum select aagala"}
          </span>
        </div>
        <p className="mt-2 text-xs text-slate-500">JPG, PNG, WebP or BMP, max 5 MB.</p>
      </section>

      {error && (
        <p role="alert" className="rounded-lg bg-red-950 px-3 py-2 text-sm text-red-300">
          {error}
        </p>
      )}

      {/* 2. Detect */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-200">2. Objects detect pannu (YOLOv8n)</h2>

        <div className="flex flex-wrap items-center gap-4">
          <label className="flex items-center gap-2 text-sm text-slate-300">
            Confidence: {confPercent}%
            <input
              type="range"
              min={5}
              max={95}
              step={5}
              value={confPercent}
              onChange={(e) => setConfPercent(Number(e.target.value))}
              disabled={busy !== null}
            />
          </label>
          <button
            onClick={onDetect}
            disabled={!file || busy !== null}
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium hover:bg-indigo-500 disabled:opacity-50"
          >
            {busy === "detect" ? "Detecting..." : "Detect"}
          </button>
        </div>

        {busy === "detect" && (
          <p className="mt-2 text-xs text-slate-500">
            First time model load aagum, konjam seconds edukkalaam. Wait pannu.
          </p>
        )}

        {!detected && previewUrl && (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={previewUrl}
            alt="Selected preview"
            className="mt-3 max-h-96 rounded-lg"
          />
        )}

        {detected && previewUrl && (
          <div className="mt-3 flex flex-col gap-3">
            <svg
              viewBox={`0 0 ${detected.width} ${detected.height}`}
              role="img"
              aria-label="Detected objects"
              className="h-auto w-full rounded-lg"
            >
              <image
                href={previewUrl}
                x={0}
                y={0}
                width={detected.width}
                height={detected.height}
              />
              {detected.detections.map((d, i) => {
                const color = COLORS[d.class_id % COLORS.length];
                const text = `${d.label} ${Math.round(d.confidence * 100)}%`;
                const labelH = fontSize * 1.4;
                const labelW = text.length * fontSize * 0.6 + 8;
                const labelY = d.box.y1 - labelH < 0 ? d.box.y1 : d.box.y1 - labelH;
                return (
                  <g key={`${d.class_id}-${i}`}>
                    <rect
                      x={d.box.x1}
                      y={d.box.y1}
                      width={d.box.x2 - d.box.x1}
                      height={d.box.y2 - d.box.y1}
                      fill="none"
                      stroke={color}
                      strokeWidth={stroke}
                    />
                    <rect x={d.box.x1} y={labelY} width={labelW} height={labelH} fill={color} />
                    <text
                      x={d.box.x1 + 4}
                      y={labelY + fontSize * 1.05}
                      fontSize={fontSize}
                      fill="#ffffff"
                    >
                      {text}
                    </text>
                  </g>
                );
              })}
            </svg>

            <p className="text-sm text-slate-300">
              {detected.count} object(s) · {detected.width}x{detected.height} ·{" "}
              {detected.elapsed_ms} ms · threshold {Math.round(detected.conf_threshold * 100)}%
            </p>

            {detected.count === 0 ? (
              <p className="text-sm text-slate-500">
                Edhuvum kandupidikkala. Confidence kammi pannitu marubadiyum try pannu.
              </p>
            ) : (
              <ul className="space-y-1 text-sm">
                {detected.detections.map((d, i) => (
                  <li
                    key={`row-${d.class_id}-${i}`}
                    className="flex items-center justify-between rounded-lg bg-slate-800 px-3 py-1"
                  >
                    <span className="flex items-center gap-2">
                      <span
                        className="inline-block h-3 w-3 rounded-sm"
                        style={{ backgroundColor: COLORS[d.class_id % COLORS.length] }}
                      />
                      {d.label}
                    </span>
                    <span className="text-slate-400">{Math.round(d.confidence * 100)}%</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </section>

      {/* 3. Process */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-200">3. Image process pannu (OpenCV)</h2>

        <div className="flex flex-wrap items-center gap-3">
          <select
            aria-label="Operation"
            value={op}
            onChange={(e) => setOp(e.target.value as VisionOp)}
            disabled={busy !== null}
            className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-2 text-sm"
          >
            {OPS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>

          {op === "resize" && (
            <label className="flex items-center gap-2 text-sm text-slate-300">
              Width
              <input
                type="number"
                min={16}
                max={4000}
                value={width}
                onChange={(e) => setWidth(Number(e.target.value))}
                className="w-24 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1"
              />
              px
            </label>
          )}

          {op === "blur" && (
            <label className="flex items-center gap-2 text-sm text-slate-300">
              Kernel (odd)
              <input
                type="number"
                min={3}
                max={51}
                step={2}
                value={kernel}
                onChange={(e) => setKernel(Number(e.target.value))}
                className="w-20 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1"
              />
            </label>
          )}

          <button
            onClick={onProcess}
            disabled={!file || busy !== null}
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium hover:bg-indigo-500 disabled:opacity-50"
          >
            {busy === "process" ? "Processing..." : "Run"}
          </button>
        </div>

        {processed && (
          <div className="mt-3 flex flex-col gap-2">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={processed.url}
              alt={`Result: ${processed.op}`}
              className="max-h-96 self-start rounded-lg"
            />
            <a
              href={processed.url}
              download={`omnigen-${processed.op}.png`}
              className="self-start rounded-lg border border-slate-700 px-3 py-1 text-sm hover:bg-slate-800"
            >
              Download PNG
            </a>
          </div>
        )}
      </section>
    </div>
  );
}