"use client";

import { useState } from "react";
import { fetchAttention } from "@/lib/dlExtraApi";
import type { AttentionReport } from "@/lib/dlExtraTypes";
import { errorText } from "@/components/mllab/errors";
import { LineChart } from "./Charts";

interface Props {
  token: string;
  jobId: string;
  onAuthExpired: () => void;
}

// One attention table: row i shows how much step i looks at every step (each row adds up to 1).
function Heatmap({ matrix, label }: { matrix: number[][]; label: string }) {
  const size = matrix.length;
  const cell = Math.max(4, Math.floor(240 / Math.max(1, size)));
  const strongest = Math.max(1e-9, ...matrix.map((row) => Math.max(...row)));
  return (
    <svg
      viewBox={`0 0 ${size * cell} ${size * cell}`}
      role="img"
      aria-label={label}
      className="w-full max-w-xs rounded border border-slate-800 bg-slate-900"
    >
      {matrix.map((row, i) =>
        row.map((value, j) => (
          <rect
            key={`${i}-${j}`}
            x={j * cell}
            y={i * cell}
            width={cell}
            height={cell}
            fill="#818cf8"
            fillOpacity={value / strongest}
          >
            <title>{`step ${i + 1} looks at step ${j + 1}: ${value.toFixed(3)}`}</title>
          </rect>
        )),
      )}
    </svg>
  );
}

export default function AttentionPanel({ token, jobId, onAuthExpired }: Props) {
  const [samples, setSamples] = useState("2");
  const [report, setReport] = useState<AttentionReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function show() {
    setBusy(true);
    setError(null);
    try {
      setReport(await fetchAttention(token, jobId, Number(samples)));
    } catch (err) {
      setError(errorText(err, onAuthExpired) || null);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-label="Attention" className="flex flex-col gap-2 rounded-lg border border-slate-700 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold">Transformer attention</h3>
        <div className="flex items-center gap-2 text-xs">
          <label className="flex items-center gap-1">
            Samples
            <select
              value={samples}
              onChange={(e) => setSamples(e.target.value)}
              className="rounded border border-slate-700 bg-slate-900 px-1 py-0.5"
            >
              {[1, 2, 3, 4].map((n) => (
                <option key={n} value={String(n)}>
                  {n}
                </option>
              ))}
            </select>
          </label>
          <button
            disabled={busy}
            onClick={() => void show()}
            className="rounded-lg border border-slate-700 px-3 py-1 hover:bg-slate-800 disabled:opacity-50"
          >
            {busy ? "Working..." : "Show attention"}
          </button>
        </div>
      </div>
      <p className="text-xs text-slate-500">
        Row = the step that looks, column = the step it looks at. Darker means more attention. Heads are averaged.
      </p>
      {error ? (
        <p role="alert" className="text-xs text-red-300">
          {error}
        </p>
      ) : null}

      {report ? (
        <div className="flex flex-col gap-3">
          {report.samples.map((sample, s) => (
            <div key={s} className="flex flex-col gap-2 rounded border border-slate-800 p-2">
              <p className="text-xs text-slate-300">
                Sample {s + 1}: real answer <b>{String(sample.target)}</b>, the network said{" "}
                <b>{String(sample.prediction)}</b>
              </p>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <LineChart
                  title="Input sequence"
                  series={[{ label: "value", color: "#38bdf8", values: sample.values.map((row) => row[0]) }]}
                />
                <div className="flex flex-wrap gap-3">
                  {report.attention.map((block, b) => (
                    <div key={b}>
                      <p className="mb-1 text-xs text-slate-400">Encoder block {b + 1}</p>
                      <Heatmap matrix={block[s]} label={`Attention of block ${b + 1}, sample ${s + 1}`} />
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ))}
        </div>
      ) : null}
    </section>
  );
}