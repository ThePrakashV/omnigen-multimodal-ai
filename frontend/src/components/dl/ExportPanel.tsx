"use client";

import { useEffect, useState } from "react";
import { createExport, deleteExport, downloadExport, fetchExport } from "@/lib/dlExtraApi";
import type { ExportInfo, ExportKind } from "@/lib/dlExtraTypes";
import { MetricGrid, fmt } from "@/components/mllab/Charts";
import { errorText, formatBytes } from "@/components/mllab/errors";

interface Props {
  token: string;
  jobId: string;
  onAuthExpired: () => void;
}

const EXTENSION: Record<ExportKind, string> = { weights: "pt", onnx: "onnx", meta: "json" };
const LABEL: Record<ExportKind, string> = {
  weights: "Weights (.pt)",
  onnx: "ONNX (.onnx)",
  meta: "Description (.json)",
};

function saveBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

// The parent gives this component a key = job id, so a new job starts with a clean state.
export default function ExportPanel({ token, jobId, onAuthExpired }: Props) {
  const [info, setInfo] = useState<ExportInfo | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // An export of this job may already exist on disk (it survives the job and a restart).
  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const existing = await fetchExport(token, jobId);
        if (!cancelled) {
          setInfo(existing);
        }
      } catch (err) {
        if (!cancelled) {
          setError(errorText(err, onAuthExpired) || null);
        }
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [token, jobId, onAuthExpired]);

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (err) {
      setError(errorText(err, onAuthExpired) || null);
    } finally {
      setBusy(false);
    }
  }

  const verification = info?.onnx.verification;

  return (
    <section aria-label="Export" className="flex flex-col gap-2 rounded-lg border border-slate-700 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold">Export the trained model</h3>
        <button
          disabled={busy}
          onClick={() => void run(async () => setInfo(await createExport(token, jobId)))}
          className="rounded-lg border border-indigo-500 bg-indigo-950 px-3 py-1 text-xs hover:bg-indigo-900 disabled:opacity-50"
        >
          {busy ? "Working..." : info ? "Export again" : "Export weights + ONNX"}
        </button>
      </div>
      <p className="text-xs text-slate-500">
        The ONNX file is run with onnxruntime and compared with PyTorch before it is called good.
      </p>

      {error ? (
        <p role="alert" className="text-xs text-red-300">
          {error}
        </p>
      ) : null}

      {info ? (
        <div className="flex flex-col gap-2">
          {info.onnx.available && verification ? (
            <p
              className={`text-xs ${verification.passed ? "text-emerald-300" : "text-red-300"}`}
              aria-live="polite"
            >
              ONNX {verification.passed ? "matches" : "DOES NOT match"} PyTorch: largest difference{" "}
              {verification.max_abs_diff === null ? "unknown" : verification.max_abs_diff.toExponential(2)}{" "}
              (limit {verification.tolerance.toExponential(0)}), {verification.rows} rows, opset{" "}
              {verification.opset ?? "?"}, exporter {info.onnx.exporter}, onnxruntime {verification.runtime}
              {verification.same_predictions !== undefined
                ? `, same predictions ${fmt(verification.same_predictions * 100, 1)} %`
                : ""}
            </p>
          ) : (
            <p className="text-xs text-amber-300">
              ONNX is not available: {info.onnx.error ?? "unknown reason"}. The weights were saved.
            </p>
          )}
          <MetricGrid
            items={[
              { label: "Weights file", value: info.files.weights === null ? "-" : formatBytes(info.files.weights) },
              { label: "ONNX file", value: info.files.onnx === null ? "-" : formatBytes(info.files.onnx) },
              { label: "Parameters", value: info.parameters === null ? "-" : info.parameters.toLocaleString() },
            ]}
          />
          <div className="flex flex-wrap gap-2">
            {(Object.keys(EXTENSION) as ExportKind[]).map((kind) => (
              <button
                key={kind}
                disabled={busy || info.files[kind] === null}
                onClick={() =>
                  void run(async () => {
                    const blob = await downloadExport(token, jobId, kind);
                    saveBlob(blob, `omnigen-${jobId.slice(0, 8)}-model.${EXTENSION[kind]}`);
                  })
                }
                className="rounded-lg border border-slate-700 px-3 py-1 text-xs hover:bg-slate-800 disabled:opacity-40"
              >
                Download {LABEL[kind]}
              </button>
            ))}
            <button
              disabled={busy}
              onClick={() =>
                void run(async () => {
                  await deleteExport(token, jobId);
                  setInfo(null);
                })
              }
              className="rounded-lg border border-slate-700 px-3 py-1 text-xs text-red-300 hover:bg-slate-800 disabled:opacity-40"
            >
              Delete export
            </button>
          </div>
        </div>
      ) : null}
    </section>
  );
}